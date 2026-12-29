// Training text for the word n-gram models: the Slovene text collection, cleaned like the hypotheses, one sentence per line, without
// any sentence that touches a test or development reference.
// Usage: ngram_text <refs.tsv: id<TAB>clean text> <threads> <share of the documents, e.g. 0.1 or 1> <file.jsonl>...  > text
//
// Removal works on whole documents, before they are split: every word that belongs to a reference of 5+ words found word for word, or to a
// sequence of 8 words that also occurs in a reference, is marked, and each sentence with a marked word is left out.
// Cleaning is the one of overlap.cpp: lower case, ASCII punctuation deleted, all other marks to spaces.
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>
using namespace std;
typedef uint64_t u64;
static const int FULL = 5, NG = 8;
static const u64 B = 0x9E3779B97F4A7C15ULL | 1;

static u64 mix(u64 x) { x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; return x ^ (x >> 33); }
static uint32_t lower(uint32_t c) {
  if (c < 0x80) return (c >= 'A' && c <= 'Z') ? c + 32 : c;
  if (c >= 0xC0 && c <= 0xDE && c != 0xD7) return c + 32;
  if ((c >= 0x100 && c <= 0x137) || (c >= 0x14A && c <= 0x177)) return c | 1;
  if ((c >= 0x139 && c <= 0x148) || (c >= 0x179 && c <= 0x17E)) return (c & 1) ? c + 1 : c;
  if (c == 0x178) return 0xFF;
  if (c >= 0x410 && c <= 0x42F) return c + 32;
  if (c >= 0x400 && c <= 0x40F) return c + 80;
  return c;
}
static bool letter(uint32_t c) {
  if (c < 0x80) return isalnum((int)c);
  return (c >= 0xC0 && c <= 0x24F && c != 0xD7 && c != 0xF7) || (c >= 0x370 && c <= 0x52F);
}
static void put(string &s, uint32_t c) {
  if (c < 0x80) s.push_back(c);
  else if (c < 0x800) { s.push_back(0xC0 | c >> 6); s.push_back(0x80 | (c & 63)); }
  else { s.push_back(0xE0 | c >> 12); s.push_back(0x80 | (c >> 6 & 63)); s.push_back(0x80 | (c & 63)); }
}

// A full stop after these does not end a sentence: single letters, numbers and common abbreviations.
static bool shortened(const string &w) {
  static const unordered_set<string> known{"dr", "mag", "prof", "npr", "itd", "ipd", "oz", "št", "str", "sv", "ga", "gdč", "ur", "inž", "univ", "dipl", "tj", "ing", "doc", "red",
    "izr", "akad", "tel", "ul", "op", "cit", "min", "max", "roj", "vol", "ed", "al", "sod", "odst", "čl", "ok", "pribl", "gl", "prim", "slov", "angl", "nem", "lat", "zv", "let", "jan",
    "feb", "mar", "apr", "jun", "jul", "avg", "sept", "okt", "nov", "dec", "mio", "mrd"};
  return w.size() < 2 || (w.size() == 2 && (unsigned char)w[0] >= 0xC0) || isdigit((unsigned char)w[0]) || known.count(w);
}

// Words of a text, their hashes and the sentence each word belongs to.
struct Words {
  vector<u64> h; vector<string> w; vector<uint32_t> sentence;
  void run(const char *s, size_t n) {
    h.clear(); w.clear(); sentence.clear();
    string cur; bool in = false, stop = false, gap = false; uint32_t number = 0;
    auto close = [&] {
      if (!in) return;
      u64 x = 0xcbf29ce484222325ULL; for (unsigned char c : cur) x = (x ^ c) * 0x100000001b3ULL;
      h.push_back(mix(x)); w.push_back(cur); sentence.push_back(number); in = false;
    };
    for (size_t i = 0; i < n;) {
      unsigned char a = s[i]; uint32_t c; int k;
      if (a < 0x80) { c = a; k = 1; }
      else if (a >> 5 == 6 && i + 1 < n) { c = (a & 31) << 6 | (s[i + 1] & 63); k = 2; }
      else if (a >> 4 == 14 && i + 2 < n) { c = (a & 15) << 12 | (s[i + 1] & 63) << 6 | (s[i + 2] & 63); k = 3; }
      else if (a >> 3 == 30 && i + 3 < n) { c = 0x1F600; k = 4; }
      else { c = ' '; k = 1; }
      i += k;
      if ((c == 0x30C || c == 0x301) && in && !cur.empty()) {  // combining caron or acute after c, s, z
        char last = cur.back(); uint32_t m = 0;
        if (c == 0x30C) m = last == 'c' ? 0x10D : last == 's' ? 0x161 : last == 'z' ? 0x17E : 0;
        else if (last == 'c') m = 0x107;
        if (m) { cur.pop_back(); put(cur, m); }
        continue;
      }
      if (c == '\n') { close(); number++; stop = gap = false; continue; }
      uint32_t l = lower(c);
      if (letter(l)) {
        if (!in) {
          if (stop && gap && l != c) number++;  // a full stop, a space and a capital letter
          in = true; cur.clear();
        }
        stop = gap = false; put(cur, l);
      } else if (c < 0x80 && ispunct((int)c)) {
        if (c == '.' || c == '!' || c == '?') stop = in ? c != '.' || !shortened(cur) : stop;
        // deleted without a space, as in the preparation of the references
      } else { if (c == 0x2026 && in) stop = true; close(); gap = true; }
    }
    close();
  }
};

static vector<vector<u64>> refs;
static unordered_map<u64, vector<int>> starts;
static unordered_set<u64> grams;

static void mark(const vector<u64> &h, vector<char> &bad) {
  bad.assign(h.size(), 0);
  u64 p5 = 1, p8 = 1; for (int i = 1; i < FULL; i++) p5 *= B; for (int i = 1; i < NG; i++) p8 *= B;
  u64 a = 0, b = 0;
  for (size_t i = 0; i < h.size(); i++) {
    if (i >= (size_t)FULL) a -= h[i - FULL] * p5;
    if (i >= (size_t)NG) b -= h[i - NG] * p8;
    a = a * B + h[i]; b = b * B + h[i];
    if (i + 1 >= (size_t)NG && grams.count(b)) fill(bad.begin() + (i + 1 - NG), bad.begin() + i + 1, 1);
    if (i + 1 >= (size_t)FULL) {
      auto it = starts.find(a);
      if (it != starts.end()) for (int r : it->second) {
        size_t from = i + 1 - FULL;
        if (from + refs[r].size() <= h.size() && equal(refs[r].begin(), refs[r].end(), h.begin() + from)) fill(bad.begin() + from, bad.begin() + from + refs[r].size(), 1);
      }
    }
  }
}

static const char *str(const char *p, const char *e, string *out) {
  while (p < e && *p != '"') {
    if (*p == '\\' && p + 1 < e) {
      char c = p[1]; p += 2;
      if (c == 'u' && p + 4 <= e) {
        uint32_t u = strtoul(string(p, 4).c_str(), 0, 16); p += 4;
        if (out) { if (u < 0xD800 || u > 0xDFFF) put(*out, u == 0 ? ' ' : u); else out->push_back(' '); }
      } else if (out) out->push_back(c == 'n' || c == 'r' ? '\n' : c == 't' || c == 'b' || c == 'f' ? ' ' : c);
    } else { if (out) out->push_back(*p); p++; }
  }
  return p < e ? p + 1 : e;
}
static void line(const char *p, const char *e, string &text) {
  int depth = 0; string key; bool wantKey = false;
  while (p < e) {
    char c = *p;
    if (c == '{' || c == '[') { depth++; wantKey = (c == '{'); p++; }
    else if (c == '}' || c == ']') { depth--; p++; }
    else if (c == ',') { if (depth == 1) wantKey = true; p++; }
    else if (c == '"') {
      if (depth == 1 && wantKey) { key.clear(); p = str(p + 1, e, &key); wantKey = false; }
      else if (depth == 1 && key == "text") p = str(p + 1, e, &text);
      else p = str(p + 1, e, nullptr);
    } else p++;
  }
}

int main(int argc, char **argv) {
  FILE *f = fopen(argv[1], "r"); char *buf = 0; size_t cap = 0; ssize_t n; Words w;
  while ((n = getline(&buf, &cap, f)) > 0) {
    char *t = strchr(buf, '\t'); if (!t) continue;
    w.run(t + 1, buf + n - t - 1); if (w.h.size() < (size_t)FULL) continue;
    u64 a = 0; for (int i = 0; i < FULL; i++) a = a * B + w.h[i];
    starts[a].push_back(refs.size());
    for (size_t i = 0; i + NG <= w.h.size(); i++) { u64 b = 0; for (int j = 0; j < NG; j++) b = b * B + w.h[i + j]; grams.insert(b); }
    refs.push_back(w.h);
  }
  fclose(f);
  int T = atoi(argv[2]); double share = atof(argv[3]); u64 limit = share >= 1 ? ~0ULL : (u64)(share * 18446744073709551615.0);
  fprintf(stderr, "%zu references of 5+ words, %zu distinct sequences of 8 words\n", refs.size(), grams.size());
  mutex mu; atomic<u64> docs{0}, touched{0}, kept{0}, dropped{0}, lines{0}, removed{0};
  for (int x = 4; x < argc; x++) {
    int fd = open(argv[x], O_RDONLY); struct stat st; if (fd < 0 || fstat(fd, &st)) { fprintf(stderr, "cannot read %s\n", argv[x]); return 1; }
    u64 size = st.st_size; const u64 CH = 16 << 20; atomic<u64> next{0}; vector<thread> pool;
    for (int t = 0; t < T; t++) pool.emplace_back([&] {
      Words ws; vector<char> d, bad; string text, out;
      for (;;) {
        u64 from = next.fetch_add(CH); if (from >= size) break;
        u64 to = min(size, from + CH), have = 0, start = from ? from - 1 : 0; d.resize(to - start);
        while (have < d.size()) { ssize_t k = pread(fd, d.data() + have, d.size() - have, start + have); if (k <= 0) break; have += k; }
        while (start + have < size && d[have - 1] != '\n') {
          size_t add = 1 << 20; d.resize(have + add); ssize_t k = pread(fd, d.data() + have, add, start + have); if (k <= 0) break;
          char *nl = (char *)memchr(d.data() + have, '\n', k); have = nl ? nl - d.data() + 1 : have + k;
        }
        const char *p = d.data(), *e = p + have;
        if (from) { p = (const char *)memchr(p, '\n', e - p); if (!p) continue; p++; }
        out.clear();
        while (p < e) {
          u64 at = (u64)(p - d.data()) + start; if (at >= to) break;
          const char *q = (const char *)memchr(p, '\n', e - p); if (!q) q = e;
          if (mix(at * 31 + x) > limit) { p = q + 1; continue; }  // a fixed random share of the documents
          text.clear(); line(p, q, text); p = q + 1; docs++;
          ws.run(text.data(), text.size()); mark(ws.h, bad); touched += find(bad.begin(), bad.end(), 1) != bad.end();
          for (size_t i = 0; i < ws.w.size();) {
            size_t j = i; bool hit = false; while (j < ws.w.size() && ws.sentence[j] == ws.sentence[i]) hit |= bad[j++];
            if (hit) { dropped += j - i; removed++; }
            else { for (size_t k = i; k < j; k++) { if (k > i) out.push_back(' '); out += ws.w[k]; } out.push_back('\n'); kept += j - i; lines++; }
            i = j;
          }
        }
        lock_guard<mutex> g(mu); fwrite(out.data(), 1, out.size(), stdout);
      }
    });
    for (auto &t : pool) t.join();
    close(fd);
    fprintf(stderr, "%s: so far %llu documents, %llu sentences with %llu words written, %llu sentences with %llu words left out, in %llu documents\n", strrchr(argv[x], '/') ? strrchr(argv[x], '/') + 1 : argv[x],
            (unsigned long long)docs, (unsigned long long)lines, (unsigned long long)kept, (unsigned long long)removed, (unsigned long long)dropped, (unsigned long long)touched);
  }
}
