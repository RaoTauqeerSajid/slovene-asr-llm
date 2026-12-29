// CTC prefix beam search with a word n-gram model that scores every word as soon as it is complete.
//
// The search is the one of the OpenSeq2Seq decoder (ctc_beam_search_decoder.cpp), which our other lists come from. That program can score units or
// words from a fixed word list, but not words that consist of subword units. Here the score of a prefix is
//     log P(prefix | speech) + alpha * ln P(complete words) + beta * characters        (as in rescoring, Eq. 2 of the paper)
// The last word and the end of the sentence are scored at the end. A word ends where a unit with a word mark or an event symbol follows. Event symbols
// and the unknown unit are no words and hyphens are left out, as in scoring.clean.
//
// A word costs nothing until it is complete, so a hypothesis could avoid the model by joining many words into one. The option unk=U prevents this in the
// way of pyctcdecode: the score of a word that is not in the vocabulary of the model is lowered by U, and by U / 6 per letter if it has more than six
// letters. This happens as soon as its letters so far are not the beginning of a known word. ngram_score.py uses the same rule for complete texts.
//
// Usage: word_beam <pieces.txt> <logprobs/SET.npy> <logprobs/SET.offsets.npy> <model.binary or -> <beam> <threads> <weights> <output> [options]
//   weights   alpha:beta[,alpha:beta...]    one search per pair
//   output    a file: all hypotheses (utterance, score, score of the model, characters, text), or refs:<refs.tsv>:<set> to print only the WER of the
//             first hypothesis after equal texts have been merged (make_lists.py)
//   options   exact        no early stop, as the plain lists          first=N  only the first N utterances          unk=U  penalty for unknown words
//             times=FILE   speed: three searches with all threads (seconds in FILE.batch), then every utterance alone with one thread (FILE.single);
//                          the timed part ends when equal texts have been merged and the list has been sorted again
//             serve        (instead of a file as output) one utterance at a time: reads the number of frames (int64) and the frames (float32) from standard
//                          input and writes the merged list, one hypothesis per line, and an empty line
#include <algorithm>
#include <atomic>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#include "lm/model.hh"
using namespace std;
typedef lm::base::Model Model;
static const float NONE = -FLT_MAX;
static const double LN10 = 2.302585092994046;

// Hashes of all beginnings of the words in the vocabulary (FNV-1a over the bytes, read from left to right), in a table with open addressing
static const uint64_t EMPTY = 14695981039346656037ull;
static uint64_t extend(uint64_t h, const string &s) { for (unsigned char c : s) h = (h ^ c) * 1099511628211ull; return h; }
struct Beginnings : lm::EnumerateVocab {
  vector<uint64_t> table = vector<uint64_t>(1 << 20); size_t used = 0, words = 0;
  static size_t spread(uint64_t h) { h ^= h >> 33; h *= 0xff51afd7ed558ccdull; h ^= h >> 33; return h; }
  bool insert(vector<uint64_t> &t, uint64_t h) { size_t mask = t.size() - 1, i = spread(h) & mask; while (t[i]) { if (t[i] == h) return false; i = (i + 1) & mask; } t[i] = h; return true; }
  void Add(lm::WordIndex index, const StringPiece &w) override {
    if (!index || w == "<s>" || w == "</s>" || w == "<unk>") return;
    words++; uint64_t h = EMPTY;
    for (size_t i = 0; i < w.size(); i++) {
      h = (h ^ (unsigned char)w.data()[i]) * 1099511628211ull;
      if (i + 1 < w.size() && ((unsigned char)w.data()[i + 1] & 0xC0) == 0x80) continue;  // in the middle of a letter
      if (insert(table, h) && ++used * 5 > table.size() * 3) { vector<uint64_t> larger(table.size() * 2); for (uint64_t x : table) if (x) insert(larger, x); table.swap(larger); }
    }
  }
  bool has(uint64_t h) const { size_t mask = table.size() - 1, i = spread(h) & mask; while (table[i]) { if (table[i] == h) return true; i = (i + 1) & mask; } return false; }
};
struct Piece { bool starts = false, event = false; string letters; int count = 0; };
struct Node {
  Node *parent = nullptr; int token = -1; bool exists = true, closed = false;
  float b_prev = NONE, nb_prev = NONE, b_cur = NONE, nb_cur = NONE, score = NONE;
  double add = 0, lm = 0; int chars = 0, words = 0;           // add: what the last unit contributed; lm, chars: totals so far
  double open = 0; int letters = 0; uint64_t hash = EMPTY;    // the last word, which is not complete: penalty, letters, hash
  lm::ngram::State state; string word; vector<pair<int, Node *>> children;
  ~Node() { for (auto &c : children) delete c.second; }
};
static float add_logs(float x, float y) { if (x <= NONE) return y; if (y <= NONE) return x; float m = max(x, y); return log(exp(x - m) + exp(y - m)) + m; }
static bool better(const Node *x, const Node *y) { return x->score == y->score ? x->token < y->token : x->score > y->score; }

struct Search {
  const vector<Piece> &pieces; const Model *model; const Beginnings &known; double unk, alpha, beta; size_t beam; bool stop; int blank; float gain;
  Search(const vector<Piece> &p, const Model *m, const Beginnings &k, double u, double a, double b, size_t w, bool s) : pieces(p), model(m), known(k), unk(m ? u : 0), alpha(a), beta(b), beam(w), stop(s), blank(p.size()) {
    int most = 0; for (auto &x : p) most = max(most, x.count + 1); gain = max(0.0, beta) * most;
  }
  double penalty(const Node &n) const { return unk * max(1.0, n.letters / 6.0); }
  double finish_word(Node &n) const {  // score of the word that ends here
    if (n.word.empty()) return 0;
    n.words++; double s = 0;
    if (model) { lm::ngram::State out; auto id = model->BaseVocabulary().Index(n.word); s = model->BaseScore(&n.state, id, &out) * LN10; n.state = out; if (id == model->BaseVocabulary().NotFound()) s -= penalty(n); }
    n.word.clear(); n.letters = 0; n.hash = EMPTY; n.open = 0; return s;
  }
  Node *child(Node *p, int c) const {
    for (auto &x : p->children) if (x.first == c) {
      Node *n = x.second; if (!n->exists) { n->exists = true; n->b_prev = n->nb_prev = n->b_cur = n->nb_cur = NONE; } return n;
    }
    Node *n = new Node; const Piece &u = pieces[c]; n->parent = p; n->token = c; n->state = p->state; n->word = p->word; n->lm = p->lm; n->chars = p->chars; n->words = p->words;
    n->open = p->open; n->letters = p->letters; n->hash = p->hash;
    if (u.starts || u.event || p->closed) n->lm += finish_word(*n);
    n->closed = u.event;
    if (u.count) { if (n->word.empty() && n->words) n->chars++; n->chars += u.count; n->word += u.letters; }
    if (u.count && unk) { n->letters += u.count; n->hash = extend(n->hash, u.letters); n->open = n->open || !known.has(n->hash) ? penalty(*n) : 0; }
    n->add = alpha * (n->lm - n->open - p->lm + p->open) + beta * (n->chars - p->chars); p->children.push_back({c, n}); return n;
  }
  static void collect(Node *n, vector<Node *> &out) {
    if (n->exists) { n->b_prev = n->b_cur; n->nb_prev = n->nb_cur; n->b_cur = n->nb_cur = NONE; n->score = add_logs(n->b_prev, n->nb_prev); out.push_back(n); }
    for (auto &c : n->children) collect(c.second, out);
  }
  static void remove(Node *n) {
    n->exists = false; if (!n->children.empty() || !n->parent) return;
    Node *p = n->parent; for (auto i = p->children.begin(); i != p->children.end(); ++i) if (i->second == n) { p->children.erase(i); break; }
    delete n; if (p->children.empty() && !p->exists) remove(p);
  }
  struct Result { double score, lm; int chars; string text; };
  vector<Result> run(const float *frames, size_t T) const {
    const int V = blank + 1; Node root; root.score = root.b_prev = 0; if (model) model->BeginSentenceWrite(&root.state);
    vector<Node *> now{&root}; vector<double> p(V); vector<pair<float, int>> order(V);
    for (size_t t = 0; t < T; t++) {
      const float *x = frames + t * V; double sum = 0; for (int c = 0; c < V; c++) sum += p[c] = exp((double)x[c]);
      for (int c = 0; c < V; c++) order[c] = {(float)log(p[c] / sum + FLT_MIN), c};
      sort(order.begin(), order.end(), [](auto &a, auto &b) { return a.first > b.first; });
      size_t n = min(now.size(), beam); float limit = NONE; bool full = false;
      if (stop) { sort(now.begin(), now.begin() + n, better); limit = now[n - 1]->score + (float)log(p[blank] / sum) - gain; full = n == beam; }
      for (auto &o : order) {
        float lp = o.first; int c = o.second; if (full && lp + now[0]->score < limit) break;
        for (size_t i = 0; i < n; i++) {
          Node *q = now[i]; if (full && lp + q->score < limit) break;
          if (c == blank) { q->b_cur = add_logs(q->b_cur, lp + q->score); continue; }
          if (c == q->token) q->nb_cur = add_logs(q->nb_cur, q->nb_prev <= NONE ? NONE : lp + q->nb_prev);
          float s = NONE; if (c != q->token) s = lp + q->score; else if (q->b_prev > NONE) s = lp + q->b_prev;
          Node *k = child(q, c); if (s > NONE) k->nb_cur = add_logs(k->nb_cur, (float)(s + k->add));
        }
      }
      now.clear(); collect(&root, now);
      if (now.size() >= beam) { nth_element(now.begin(), now.begin() + beam, now.end(), better); for (size_t i = beam; i < now.size(); i++) remove(now[i]); now.resize(beam); }
    }
    vector<Result> out;
    for (Node *q : now) {
      if (q->score <= NONE) continue;
      Node last; last.state = q->state; last.word = q->word; last.letters = q->letters; double s = finish_word(last);
      if (model) { lm::ngram::State end; s += model->BaseScore(&last.state, model->BaseVocabulary().EndSentence(), &end) * LN10; }
      vector<int> path; for (Node *a = q; a->parent; a = a->parent) path.push_back(a->token);
      string text; bool open = false; auto gap = [&] { open = false; };
      for (size_t i = path.size(); i-- > 0;) { const Piece &u = pieces[path[i]]; if (u.starts || u.event) gap(); if (u.count) { if (!open && !text.empty()) text += ' '; text += u.letters; open = true; } }
      out.push_back({q->score + alpha * (s + q->open), q->lm + s, q->chars, text});
    }
    sort(out.begin(), out.end(), [](auto &a, auto &b) { return a.score > b.score; });
    return out;
  }
};

// Adds the probabilities of equal texts and sorts the list again, as make_lists.py. Equal texts have the same score of the model and the same length.
static vector<Search::Result> merge(vector<Search::Result> r) {
  unordered_map<string, size_t> at; vector<Search::Result> out; vector<double> p;
  for (auto &x : r) { auto k = at.emplace(x.text, out.size()); if (k.second) { out.push_back(x); p.push_back(1); } else p[k.first->second] += exp(x.score - out[k.first->second].score); }  // the best path comes first
  for (size_t i = 0; i < out.size(); i++) out[i].score += log(p[i]);
  stable_sort(out.begin(), out.end(), [](auto &a, auto &b) { return a.score > b.score; }); return out;
}
static vector<string> split(const string &s, char d) { vector<string> v; string x; stringstream f(s); while (getline(f, x, d)) if (!(d == ' ' && x.empty())) v.push_back(x); return v; }
static int distance(const vector<string> &a, const vector<string> &b) {
  vector<int> d(b.size() + 1); iota(d.begin(), d.end(), 0);
  for (size_t i = 1; i <= a.size(); i++) { int diag = d[0]; d[0] = i; for (size_t j = 1; j <= b.size(); j++) { int up = d[j]; d[j] = min({d[j] + 1, d[j - 1] + 1, diag + (a[i - 1] != b[j - 1])}); diag = up; } }
  return d[b.size()];
}
template <class T> static vector<T> npy(const char *file) {  // version 1 header, C order, right data type
  ifstream f(file, ios::binary); if (!f) { fprintf(stderr, "cannot read %s\n", file); exit(1); } char h[10]; f.read(h, 10); int n = (unsigned char)h[8] | (unsigned char)h[9] << 8; string head(n, ' '); f.read(&head[0], n);
  if (head.find(sizeof(T) == 4 ? "<f4" : "<i8") == string::npos || head.find("False") == string::npos) { fprintf(stderr, "%s: unexpected header %s\n", file, head.c_str()); exit(1); }
  auto at = f.tellg(); f.seekg(0, ios::end); size_t bytes = f.tellg() - at; f.seekg(at); vector<T> v(bytes / sizeof(T)); f.read((char *)v.data(), bytes); return v;
}

int main(int argc, char **argv) {
  if (argc < 9) { fprintf(stderr, "see the usage in the source\n"); return 1; }
  bool exact = false; size_t only = SIZE_MAX; double unk = 0; string times; for (int i = 9; i < argc; i++) { if (!strcmp(argv[i], "exact")) exact = true; else if (!strncmp(argv[i], "unk=", 4)) unk = atof(argv[i] + 4); else if (!strncmp(argv[i], "first=", 6)) only = atoll(argv[i] + 6); else if (!strncmp(argv[i], "times=", 6)) times = argv[i] + 6; }
  vector<Piece> pieces; { ifstream f(argv[1]); string s; while (getline(f, s)) {  // one unit per line; the word mark is U+2581
    Piece p; const string mark = "\xE2\x96\x81"; if (s.compare(0, 3, mark) == 0) { p.starts = true; s = s.substr(3); }
    static const vector<string> events{"<unk>", "▩", "□", "▲", "◌", "◇", "▷"}; if (find(events.begin(), events.end(), s) != events.end()) { p.event = true; s.clear(); }
    for (char c : s) if (c != '-') { p.letters += c; p.count += (c & 0xC0) != 0x80; } pieces.push_back(p); } }
  auto frames = npy<float>(argv[2]); auto offsets = npy<int64_t>(argv[3]); size_t V = pieces.size() + 1, N = min(only, offsets.size() - 1);
  if (frames.size() != V * offsets.back()) { fprintf(stderr, "sizes do not fit\n"); return 1; }
  unique_ptr<Model> model; Beginnings known; if (strcmp(argv[4], "-")) {
    lm::ngram::Config c; c.load_method = util::POPULATE_OR_READ; if (unk) c.enumerate_vocab = &known; model.reset(lm::ngram::LoadVirtual(argv[4], c));
    if (unk) { printf("penalty %g for unknown words; vocabulary of %zu words with %zu different beginnings\n", unk, known.words, known.used); fflush(stdout); if (!known.words) { fprintf(stderr, "no vocabulary in the model file\n"); return 1; } }
  }
  if (!strcmp(argv[8], "serve")) {
    auto w = split(argv[7], ':'); Search search(pieces, model.get(), known, unk, atof(w[0].c_str()), atof(w[1].c_str()), atoi(argv[5]), !exact); int64_t T; vector<float> x; printf("ready\n"); fflush(stdout);
    while (fread(&T, 8, 1, stdin) == 1) { x.resize(T * V); if (fread(x.data(), 4, T * V, stdin) != T * V) return 1; for (auto &r : merge(search.run(x.data(), T))) printf("%.6f\t%.6f\t%d\t%s\n", r.score, r.lm, r.chars, r.text.c_str()); printf("\n"); fflush(stdout); }
    return 0;
  }
  size_t beam = atoi(argv[5]); int threads = atoi(argv[6]); string output = argv[8]; vector<vector<string>> refs; size_t words = 0;
  if (output.rfind("refs:", 0) == 0) {
    auto o = split(output, ':'); ifstream f(o[1]); string s; while (getline(f, s)) { size_t t = s.find('\t'), c = s.rfind(':', t); if (s.compare(0, c, o[2]) == 0) { refs.push_back(split(s.substr(t + 1), ' ')); } }
    if (refs.size() < N) { fprintf(stderr, "%zu references\n", refs.size()); return 1; } for (size_t i = 0; i < N; i++) words += refs[i].size();
  }
  vector<size_t> order(N); iota(order.begin(), order.end(), 0); stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return offsets[a + 1] - offsets[a] > offsets[b + 1] - offsets[b]; });
  for (auto &pair : split(argv[7], ',')) {
    auto w = split(pair, ':'); double a = atof(w[0].c_str()), b = atof(w[1].c_str()); Search search(pieces, model.get(), known, unk, a, b, beam, !exact);
    if (!times.empty()) {
      auto now = [] { return chrono::steady_clock::now(); }; auto since = [&](auto t) { return chrono::duration<double>(now() - t).count(); };
      FILE *f = fopen((times + ".batch").c_str(), "w"); for (int k = 0; k < 4; k++) {  // the first run only warms up
        atomic<size_t> next{0}; vector<thread> pool; auto t0 = now(); for (int t = 0; t < threads; t++) pool.emplace_back([&] { for (size_t i; (i = next++) < N;) { size_t u = order[i]; merge(search.run(frames.data() + offsets[u] * V, offsets[u + 1] - offsets[u])); } });
        for (auto &t : pool) t.join(); if (k) fprintf(f, "%.4f\n", since(t0)); } fclose(f);
      f = fopen((times + ".single").c_str(), "w"); for (size_t u = 0; u < N; u++) { auto t0 = now(); merge(search.run(frames.data() + offsets[u] * V, offsets[u + 1] - offsets[u])); fprintf(f, "%.6f\n", since(t0)); } fclose(f);
    }
    vector<vector<Search::Result>> all(refs.empty() ? N : 0); atomic<size_t> next{0}; atomic<long> errors{0}; vector<thread> pool; auto start = chrono::steady_clock::now();
    for (int t = 0; t < threads; t++) pool.emplace_back([&] {
      for (size_t i; (i = next++) < N;) {
        size_t u = order[i]; auto r = search.run(frames.data() + offsets[u] * V, offsets[u + 1] - offsets[u]);
        if (refs.empty()) { all[u] = move(r); continue; }
        unordered_map<string, double> total; for (auto &x : r) { auto k = total.emplace(x.text, x.score); if (!k.second) { double &y = k.first->second, m = max(y, x.score); y = m + log(exp(y - m) + exp(x.score - m)); } }
        string best; double top = -INFINITY; for (auto &x : r) if (total[x.text] > top) { top = total[x.text]; best = x.text; }  // equal totals: the better path first
        errors += distance(refs[u], split(best, ' '));
      }
    });
    for (auto &t : pool) t.join();
    double seconds = chrono::duration<double>(chrono::steady_clock::now() - start).count();
    if (!refs.empty()) printf("alpha %.3f beta %.3f errors %ld wer %.4f (%.0f s)\n", a, b, errors.load(), 100.0 * errors / words, seconds);
    else { FILE *f = fopen(output.c_str(), "w"); for (size_t u = 0; u < N; u++) for (auto &x : all[u]) fprintf(f, "%zu\t%.6f\t%.6f\t%d\t%s\n", u, x.score, x.lm, x.chars, x.text.c_str()); fclose(f); printf("%s: %zu utterances (%.0f s)\n", output.c_str(), N, seconds); }
    fflush(stdout);
  }
}
