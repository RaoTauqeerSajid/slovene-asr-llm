// How much of the Slovene text collection is distinct? Counts the words of all sentences and of distinct sentences (identical after cleaning), within
// each source and over all sources. Reading, cleaning and sentence splitting are those of ngram_text.cpp; no test sentence is removed here.
// Usage: distinct_text <threads> <source name>=<file.jsonl> ...      (several files may share a source name)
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


struct Rec { u64 h; uint32_t n; uint32_t src; };
int main(int argc, char **argv) {
  int T = atoi(argv[1]); const int P = 256;
  vector<string> names; vector<pair<int, string>> files;
  for (int x = 2; x < argc; x++) {
    string a = argv[x]; size_t e = a.find('='); string s = a.substr(0, e);
    size_t k = find(names.begin(), names.end(), s) - names.begin(); if (k == names.size()) names.push_back(s);
    files.push_back({(int)k, a.substr(e + 1)});
  }
  vector<vector<Rec>> part(P); vector<mutex> lock(P); atomic<u64> docs{0};
  for (auto &f : files) {
    int fd = open(f.second.c_str(), O_RDONLY); struct stat st; if (fd < 0 || fstat(fd, &st)) { fprintf(stderr, "cannot read %s\n", f.second.c_str()); return 1; }
    u64 size = st.st_size; const u64 CH = 16 << 20; atomic<u64> next{0}; vector<thread> pool;
    for (int t = 0; t < T; t++) pool.emplace_back([&] {
      Words ws; vector<char> d; string text; vector<vector<Rec>> mine(P);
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
        while (p < e) {
          if ((u64)(p - d.data()) + start >= to) break;
          const char *q = (const char *)memchr(p, '\n', e - p); if (!q) q = e;
          text.clear(); line(p, q, text); p = q + 1; docs++;
          ws.run(text.data(), text.size());
          for (size_t i = 0; i < ws.h.size();) {
            size_t j = i; u64 h = 1469598103934665603ULL; while (j < ws.h.size() && ws.sentence[j] == ws.sentence[i]) h = mix(h * B + ws.h[j++]);
            mine[h >> 56].push_back({h, (uint32_t)(j - i), (uint32_t)f.first}); i = j;
          }
        }
        for (int k = 0; k < P; k++) if (mine[k].size() > 4096) { lock_guard<mutex> g(lock[k]); part[k].insert(part[k].end(), mine[k].begin(), mine[k].end()); mine[k].clear(); }
      }
      for (int k = 0; k < P; k++) if (mine[k].size()) { lock_guard<mutex> g(lock[k]); part[k].insert(part[k].end(), mine[k].begin(), mine[k].end()); }
    });
    for (auto &t : pool) t.join();
    close(fd);
  }
  int S = names.size(); mutex mu; atomic<int> nextp{0}; vector<thread> pool;
  vector<u64> words(S), sent(S), own(S), only(S); u64 all = 0, distinct = 0, nd = 0, shared = 0; vector<vector<u64>> both(S, vector<u64>(S));
  for (int t = 0; t < T; t++) pool.emplace_back([&] {
    vector<u64> w(S), c(S), o(S), y(S); u64 a = 0, u = 0, n = 0, sh = 0; vector<vector<u64>> bo(S, vector<u64>(S));
    for (int k; (k = nextp++) < P;) {
      auto &v = part[k]; sort(v.begin(), v.end(), [](const Rec &x, const Rec &y) { return x.h != y.h ? x.h < y.h : x.src < y.src; });
      for (size_t i = 0; i < v.size();) {
        size_t j = i; vector<int> in;
        while (j < v.size() && v[j].h == v[i].h) { int s = v[j].src; w[s] += v[j].n; c[s]++; a += v[j].n; if (in.empty() || in.back() != s) in.push_back(s); j++; }
        u += v[i].n; n++; for (int s : in) o[s] += v[i].n;
        if (in.size() == 1) y[in[0]] += v[i].n; else sh += v[i].n;
        for (int s : in) for (int r : in) bo[s][r] += v[i].n;
        i = j;
      }
      vector<Rec>().swap(v);
    }
    lock_guard<mutex> g(mu); all += a; distinct += u; nd += n; shared += sh;
    for (int s = 0; s < S; s++) { words[s] += w[s]; sent[s] += c[s]; own[s] += o[s]; only[s] += y[s]; for (int r = 0; r < S; r++) both[s][r] += bo[s][r]; }
  });
  for (auto &t : pool) t.join();
  printf("source,sentences,distinct_sentences,words,distinct_words,words_only_here\n");  // the distinct sentences are counted for the whole collection only
  for (int s = 0; s < S; s++) printf("%s,%llu,,%llu,%llu,%llu\n", names[s].c_str(), (unsigned long long)sent[s], (unsigned long long)words[s], (unsigned long long)own[s], (unsigned long long)only[s]);
  u64 occurrences = 0; for (u64 x : sent) occurrences += x;
  printf("all,%llu,%llu,%llu,%llu,\n", (unsigned long long)occurrences, (unsigned long long)nd, (unsigned long long)all, (unsigned long long)distinct);
  fprintf(stderr, "%llu documents; words in distinct sentences that occur in two or more sources: %llu\nshared distinct words between sources:\n", (unsigned long long)docs, (unsigned long long)shared);
  for (int s = 0; s < S; s++) { fprintf(stderr, "%-14s", names[s].c_str()); for (int r = 0; r < S; r++) fprintf(stderr, " %6.3f", both[s][r] / 1e9); fprintf(stderr, "\n"); }
}
