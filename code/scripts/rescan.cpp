// Second, independent check of the training text of the word 4-gram model: does any test or development reference remain in it?
// Usage: ... | rescan <refs.tsv: id<TAB>clean text> <output prefix> <threads>        reads the filtered text (one sentence per line) from standard input
//
// ngram_text.cpp compares hashes. Here every word gets a number if it occurs in a reference, and whole tuples of these numbers are compared, so that
// a match is always exact. Counted are, inside one sentence and across the line breaks of the text,
//   * references of 5 or more words that occur completely,
//   * sequences of 8 words from such references.
// Matches across line breaks also join different documents and the two sides of a removed sentence, so a few can arise by chance.
// For every reference of 5 or more words, <prefix>_fourgrams.tsv gives the number of its 4-word sequences and how many of them occur inside a sentence.
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <queue>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>
using namespace std;
typedef vector<uint32_t> Seq;
struct Tuple {  // hash of a tuple of numbers; equality compares the numbers themselves
  template <class T> size_t operator()(const T &s) const { uint64_t h = 1469598103934665603ULL; for (uint32_t c : s) { h ^= c; h *= 0x9E3779B97F4A7C15ULL; h ^= h >> 29; } return h; }
};
struct Text { size_t operator()(string_view s) const { return hash<string_view>()(s); } using is_transparent = void; };
template <size_t N> using Key = array<uint32_t, N>;
template <size_t N> static Key<N> key(const uint32_t *p) { Key<N> k; copy(p, p + N, k.begin()); return k; }

static unordered_map<string, uint32_t, Text, equal_to<>> number;
static vector<Seq> refs; static vector<string> ids;
static unordered_map<Key<5>, vector<uint32_t>, Tuple> starts;  // first five words -> references
static unordered_map<Key<8>, uint32_t, Tuple> eights;
static unordered_map<Key<4>, uint32_t, Tuple> fours;           // sequence -> its place in `seen`
static vector<atomic<char>> seen;
static vector<atomic<uint32_t>> inside_count, across_count;    // per reference
static atomic<uint64_t> lines{0}, words{0}, in_eight{0}, across_eight{0};

static void to_numbers(const string &s, Seq &w, vector<uint32_t> &line) {
  uint32_t row = 0; const char *p = s.data(), *e = p + s.size();
  while (p < e) {
    if (*p == '\n') { row++; p++; continue; }
    if (*p == ' ') { p++; continue; }
    const char *q = p; while (q < e && *q != ' ' && *q != '\n') q++;
    auto it = number.find(string_view(p, q - p)); w.push_back(it == number.end() ? 0 : it->second); line.push_back(row); p = q;
  }
}

// A block of whole lines and the beginning of the next block. Only matches that begin in the block itself are counted.
static void scan(const string &block, const string &next) {
  static thread_local Seq w; static thread_local vector<uint32_t> line; w.clear(); line.clear();
  to_numbers(block, w, line); size_t own = w.size(); uint64_t rows = 0; for (char c : block) rows += c == '\n'; lines += rows; words += own;
  Seq w2; vector<uint32_t> l2; to_numbers(next, w2, l2); for (size_t i = 0; i < w2.size(); i++) { w.push_back(w2[i]); line.push_back(l2[i] + rows); }
  size_t run = 0;
  for (size_t i = w.size(); i-- > 0;) {  // run: how many words from here on occur in references
    run = w[i] ? run + 1 : 0; if (run < 4 || i >= own) continue;
    if (line[i + 3] == line[i]) { auto it = fours.find(key<4>(&w[i])); if (it != fours.end()) seen[it->second].store(1, memory_order_relaxed); }
    if (run >= 5) { auto it = starts.find(key<5>(&w[i])); if (it != starts.end()) for (uint32_t r : it->second) { size_t n = refs[r].size(); if (n <= run && equal(refs[r].begin(), refs[r].end(), w.begin() + i)) (line[i + n - 1] == line[i] ? inside_count : across_count)[r]++; } }
    if (run >= 8 && eights.count(key<8>(&w[i]))) (line[i + 7] == line[i] ? in_eight : across_eight)++;
  }
}

int main(int argc, char **argv) {
  char *buf = 0; size_t cap = 0; ssize_t n; FILE *f = fopen(argv[1], "r");
  while ((n = getline(&buf, &cap, f)) > 0) {
    if (buf[n - 1] == '\n') buf[--n] = 0;
    char *t = strchr(buf, '\t'); if (!t) continue;
    Seq r; for (char *p = t + 1; *p;) { char *q = strchrnul(p, ' '); if (q > p) r.push_back(number.emplace(string(p, q - p), number.size() + 1).first->second); p = *q ? q + 1 : q; }
    if (r.size() < 5) continue;
    starts[key<5>(&r[0])].push_back(refs.size());
    for (size_t i = 0; i + 8 <= r.size(); i++) eights.emplace(key<8>(&r[i]), 0);
    for (size_t i = 0; i + 4 <= r.size(); i++) fours.emplace(key<4>(&r[i]), fours.size());
    refs.push_back(r); ids.emplace_back(buf, t - buf);
  }
  fclose(f);
  seen = vector<atomic<char>>(fours.size()); inside_count = vector<atomic<uint32_t>>(refs.size()); across_count = vector<atomic<uint32_t>>(refs.size());
  mutex m; condition_variable put, get; queue<pair<shared_ptr<string>, shared_ptr<string>>> todo; bool end = false; vector<thread> pool; int T = atoi(argv[3]);
  for (int i = 0; i < T; i++) pool.emplace_back([&] {
    for (;;) {
      unique_lock<mutex> g(m); get.wait(g, [&] { return !todo.empty() || end; }); if (todo.empty()) return;
      auto job = todo.front(); todo.pop(); put.notify_one(); g.unlock(); scan(*job.first, *job.second);
    }
  });
  auto give = [&](shared_ptr<string> a, shared_ptr<string> b) { unique_lock<mutex> g(m); put.wait(g, [&] { return todo.size() < (size_t)2 * T; }); todo.push({a, b}); get.notify_one(); };
  const size_t SIZE = 8 << 20; shared_ptr<string> before; string rest;
  for (;;) {
    auto now = make_shared<string>(move(rest)); rest.clear(); size_t have = now->size(); now->resize(have + SIZE); size_t k = fread(now->data() + have, 1, SIZE, stdin); now->resize(have + k);
    if (k) { size_t cut = now->rfind('\n'); if (cut == string::npos) { rest = move(*now); continue; } rest = now->substr(cut + 1); now->resize(cut + 1); }
    if (before) give(before, make_shared<string>(now->substr(0, 4000)));  // more than the longest reference
    if (now->empty() && !k) break;
    before = now; if (!k) { give(before, make_shared<string>()); break; }
  }
  { lock_guard<mutex> g(m); end = true; } get.notify_all(); for (auto &t : pool) t.join();
  uint64_t a = 0, b = 0, a2 = 0, b2 = 0; f = fopen((string(argv[2]) + "_references.tsv").c_str(), "w"); fprintf(f, "id\tinside_a_sentence\tacross_line_breaks\tfour_word_sequences\tof_these_in_the_text\n");
  for (size_t r = 0; r < refs.size(); r++) {
    a += inside_count[r]; a2 += inside_count[r] > 0; b += across_count[r]; b2 += across_count[r] > 0; size_t k = refs[r].size() - 3, y = 0; for (size_t i = 0; i < k; i++) y += seen[fours[key<4>(&refs[r][i])]];
    fprintf(f, "%s\t%u\t%u\t%zu\t%zu\n", ids[r].c_str(), inside_count[r].load(), across_count[r].load(), k, y);
  }
  fclose(f); f = fopen((string(argv[2]) + ".txt").c_str(), "w");
  for (FILE *o : {f, stderr}) fprintf(o, "%zu references of 5+ words, %zu distinct sequences of 8 words\n%llu sentences with %llu words read\ninside a sentence: %llu complete references (%llu different), %llu sequences of 8 words\n"
          "across line breaks: %llu complete references (%llu different), %llu sequences of 8 words\n", refs.size(), eights.size(), (unsigned long long)lines, (unsigned long long)words, (unsigned long long)a, (unsigned long long)a2,
          (unsigned long long)in_eight, (unsigned long long)b, (unsigned long long)b2, (unsigned long long)across_eight);
  fclose(f);
}
