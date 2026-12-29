// Step 7: which test references occur word for word in large Slovene text corpora?
// Usage: overlap <refs.tsv: id<TAB>clean text> <threads> <out.tsv> <file.jsonl>...
// For every reference it reports, per source, whether the whole reference (5+ words) occurs as a running word sequence,
// and how many of its 8-word sequences occur. metaFida is split by its corpus_id field.
// Corpus text is cleaned like the references: lower case, ASCII punctuation deleted, other punctuation to space.
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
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

// Word hashes of a UTF-8 string.
struct Words {
  vector<u64> h;
  void run(const char *s, size_t n) {
    h.clear();
    u64 cur = 0; bool in = false; uint32_t prev = 0; u64 before = 0;
    for (size_t i = 0; i < n;) {
      unsigned char a = s[i]; uint32_t c; int k;
      if (a < 0x80) { c = a; k = 1; }
      else if (a >> 5 == 6 && i + 1 < n) { c = (a & 31) << 6 | (s[i + 1] & 63); k = 2; }
      else if (a >> 4 == 14 && i + 2 < n) { c = (a & 15) << 12 | (s[i + 1] & 63) << 6 | (s[i + 2] & 63); k = 3; }
      else if (a >> 3 == 30 && i + 3 < n) { c = 0x1F600; k = 4; }
      else { c = ' '; k = 1; }
      i += k;
      if (c == 0x30C || c == 0x301) {  // combining caron / acute after c, s, z
        uint32_t m = 0;
        if (c == 0x30C) m = prev == 'c' ? 0x10D : prev == 's' ? 0x161 : prev == 'z' ? 0x17E : 0;
        else if (prev == 'c') m = 0x107;
        if (m && in) { cur = (before ^ m) * 0x100000001b3ULL; prev = m; }
        continue;
      }
      c = lower(c);
      if (letter(c)) {
        if (!in) { in = true; cur = 0xcbf29ce484222325ULL; }
        before = cur; cur = (cur ^ c) * 0x100000001b3ULL; prev = c;
      } else if (c < 0x80 && ispunct((int)c)) {
        continue;  // deleted without a space, as in the reference preparation
      } else if (in) { h.push_back(mix(cur)); in = false; }
    }
    if (in) h.push_back(mix(cur));
  }
};

struct Ref { vector<u64> w; vector<int> grams; };
static vector<string> ids; static vector<Ref> refs;
static unordered_map<u64, vector<int>> starts; static unordered_map<u64, int> gramIndex;

struct Source { vector<char> full; vector<char> gram; u64 docs = 0, words = 0; };
static map<string, Source> sources; static mutex mu;

static void scan(const vector<u64> &h, Source &s) {
  s.docs++; s.words += h.size();
  static thread_local u64 p5 = 0, p8 = 0;
  if (!p5) { p5 = p8 = 1; for (int i = 1; i < FULL; i++) p5 *= B; for (int i = 1; i < NG; i++) p8 *= B; }
  u64 a = 0, b = 0;
  for (size_t i = 0; i < h.size(); i++) {
    if (i >= (size_t)FULL) a -= h[i - FULL] * p5;
    if (i >= (size_t)NG) b -= h[i - NG] * p8;
    a = a * B + h[i]; b = b * B + h[i];
    if (i + 1 >= (size_t)NG) { auto it = gramIndex.find(b); if (it != gramIndex.end()) s.gram[it->second] = 1; }
    if (i + 1 >= (size_t)FULL) {
      auto it = starts.find(a);
      if (it != starts.end()) for (int r : it->second) {
        if (s.full[r]) continue;
        const auto &w = refs[r].w; size_t from = i + 1 - FULL;
        if (from + w.size() <= h.size() && equal(w.begin(), w.end(), h.begin() + from)) s.full[r] = 1;
      }
    }
  }
}

// Minimal JSON: read one string starting after the opening quote; append decoded UTF-8.
static const char *str(const char *p, const char *e, string *out) {
  while (p < e && *p != '"') {
    if (*p == '\\' && p + 1 < e) {
      char c = p[1]; p += 2;
      if (c == 'u' && p + 4 <= e) {
        uint32_t u = strtoul(string(p, 4).c_str(), 0, 16); p += 4;
        if (out) {
          if (u < 0x80) out->push_back(u);
          else if (u < 0x800) { out->push_back(0xC0 | u >> 6); out->push_back(0x80 | (u & 63)); }
          else if (u < 0xD800 || u > 0xDFFF) { out->push_back(0xE0 | u >> 12); out->push_back(0x80 | (u >> 6 & 63)); out->push_back(0x80 | (u & 63)); }
          else out->push_back(' ');
        }
      } else if (out) out->push_back(c == 'n' || c == 't' || c == 'r' || c == 'b' || c == 'f' ? ' ' : c);
    } else { if (out) out->push_back(*p); p++; }
  }
  return p < e ? p + 1 : e;
}
static void line(const char *p, const char *e, string &text, string &cid) {
  int depth = 0; string key; bool wantKey = false;
  while (p < e) {
    char c = *p;
    if (c == '{' || c == '[') { depth++; wantKey = (c == '{'); p++; }
    else if (c == '}' || c == ']') { depth--; p++; }
    else if (c == ',') { if (depth == 1) wantKey = true; p++; }
    else if (c == '"') {
      if (depth == 1 && wantKey) { key.clear(); p = str(p + 1, e, &key); wantKey = false; }
      else if (depth == 1 && key == "text") p = str(p + 1, e, &text);
      else if (depth == 1 && key == "corpus_id") p = str(p + 1, e, &cid);
      else p = str(p + 1, e, nullptr);
    } else p++;
  }
}

int main(int argc, char **argv) {
  FILE *f = fopen(argv[1], "r"); char *buf = 0; size_t cap = 0; ssize_t n; Words w;
  while ((n = getline(&buf, &cap, f)) > 0) {
    char *t = strchr(buf, '\t'); if (!t) continue;
    ids.push_back(string(buf, t - buf)); w.run(t + 1, buf + n - t - 1);
    Ref r; r.w = w.h; int id = refs.size();
    if (r.w.size() >= (size_t)FULL) { u64 a = 0; for (int i = 0; i < FULL; i++) a = a * B + r.w[i]; starts[a].push_back(id); }
    for (size_t i = 0; i + NG <= r.w.size(); i++) { u64 b = 0; for (int j = 0; j < NG; j++) b = b * B + r.w[i + j]; r.grams.push_back(gramIndex.emplace(b, gramIndex.size()).first->second); }
    refs.push_back(r);
  }
  fclose(f);
  fprintf(stderr, "%zu references, %zu distinct 8-word sequences\n", refs.size(), gramIndex.size());
  int T = atoi(argv[2]);
  for (int a = 4; a < argc; a++) {
    string name = argv[a]; name = name.substr(name.rfind('/') + 1); name = name.substr(0, name.rfind('.'));
    int fd = open(argv[a], O_RDONLY); struct stat st; fstat(fd, &st); u64 size = st.st_size; const u64 CH = 64 << 20;
    atomic<u64> next{0}; vector<thread> pool;
    for (int t = 0; t < T; t++) pool.emplace_back([&] {
      Words ws; vector<char> d; string text, cid; map<string, Source> mine;
      for (;;) {
        u64 from = next.fetch_add(CH); if (from >= size) break;
        u64 to = min(size, from + CH), have = 0, start = from ? from - 1 : 0; d.resize(to - start);
        while (have < d.size()) { ssize_t k = pread(fd, d.data() + have, d.size() - have, start + have); if (k <= 0) break; have += k; }
        while (start + have < size && d[have - 1] != '\n') {  // finish the last line of this piece
          size_t add = 1 << 20; d.resize(have + add); ssize_t k = pread(fd, d.data() + have, add, start + have); if (k <= 0) break;
          char *nl = (char *)memchr(d.data() + have, '\n', k); have = nl ? nl - d.data() + 1 : have + k;
        }
        const char *p = d.data(), *e = p + have;
        if (from) { p = (const char *)memchr(p, '\n', e - p); if (!p) continue; p++; }  // a line belongs to the piece it starts in
        while (p < e) {
          if ((u64)(p - d.data()) + start >= to) break;
          const char *q = (const char *)memchr(p, '\n', e - p); if (!q) q = e;
          text.clear(); cid.clear(); line(p, q, text, cid); p = q + 1; ws.run(text.data(), text.size());
          string key = name.rfind("metafida", 0) == 0 ? "metafida/" + cid : name;
          auto &s = mine[key]; if (s.full.empty()) { s.full.assign(refs.size(), 0); s.gram.assign(gramIndex.size(), 0); }
          scan(ws.h, s);
        }
      }
      lock_guard<mutex> g(mu);
      for (auto &m : mine) { auto &s = sources[m.first]; if (s.full.empty()) { s.full.assign(refs.size(), 0); s.gram.assign(gramIndex.size(), 0); }
        s.docs += m.second.docs; s.words += m.second.words;
        for (size_t i = 0; i < s.full.size(); i++) s.full[i] |= m.second.full[i];
        for (size_t i = 0; i < s.gram.size(); i++) s.gram[i] |= m.second.gram[i]; }
    });
    for (auto &t : pool) t.join();
    close(fd); fprintf(stderr, "finished %s\n", argv[a]);
  }
  FILE *o = fopen(argv[3], "w"); fprintf(o, "id\tsource\tfull\tgrams_found\tgrams\n");
  for (auto &s : sources) {
    u64 nf = 0; 
    for (size_t r = 0; r < refs.size(); r++) {
      int g = 0; for (int x : refs[r].grams) g += s.second.gram[x];
      nf += s.second.full[r];
      if (g || s.second.full[r]) fprintf(o, "%s\t%s\t%d\t%d\t%zu\n", ids[r].c_str(), s.first.c_str(), s.second.full[r], g, refs[r].grams.size());
    }
    fprintf(stderr, "%-34s %10llu documents %12llu words | whole references found %llu\n", s.first.c_str(), (unsigned long long)s.second.docs, (unsigned long long)s.second.words, (unsigned long long)nf);
  }
  fclose(o);
}
