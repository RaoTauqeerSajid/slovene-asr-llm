// Keeps the n-grams of an ARPA file whose words are all in a word list. The probabilities stay as they are, so every text made of these
// words gets the same score as with the full model, and the file is small enough to load quickly.
// Usage: arpa_filter <word list> <temporary folder> < full.arpa > small.arpa
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>
using namespace std;
struct Hash { using is_transparent = void; size_t operator()(string_view s) const { return hash<string_view>{}(s); } };
struct Same { using is_transparent = void; bool operator()(string_view a, string_view b) const { return a == b; } };
int main(int argc, char **argv) {
  unordered_set<string, Hash, Same> words{"<s>", "</s>", "<unk>"};
  FILE *v = fopen(argv[1], "r"); char *buf = 0; size_t cap = 0; ssize_t n;
  while ((n = getline(&buf, &cap, v)) > 0) { while (n && (buf[n - 1] == '\n' || buf[n - 1] == ' ')) n--; if (n) words.emplace(buf, n); }
  fclose(v); fprintf(stderr, "%zu words in the list\n", words.size());
  setvbuf(stdin, 0, _IOFBF, 64 << 20);
  vector<string> files; vector<unsigned long long> kept, all; FILE *o = 0; bool body = false;
  while ((n = getline(&buf, &cap, stdin)) > 0) {
    if (buf[0] == '\\') {
      if (o) { fclose(o); o = 0; }
      body = false;
      if (n > 8 && strstr(buf, "-grams:")) { files.push_back(string(argv[2]) + "/part" + buf[1]); o = fopen(files.back().c_str(), "w"); setvbuf(o, 0, _IOFBF, 16 << 20); kept.push_back(0); all.push_back(0); body = true; }
      continue;
    }
    if (!body || n < 3) continue;
    all.back()++;
    char *a = strchr(buf, '\t'); if (!a) continue; a++;
    char *b = strpbrk(a, "\t\n"); bool good = true;
    for (char *p = a; p < b;) { char *q = p; while (q < b && *q != ' ') q++; if (words.find(string_view(p, q - p)) == words.end()) { good = false; break; } p = q + 1; }
    if (good) { fwrite(buf, 1, n, o); kept.back()++; }
  }
  if (o) fclose(o);
  printf("\\data\\\n"); for (size_t i = 0; i < files.size(); i++) printf("ngram %zu=%llu\n", i + 1, kept[i]);
  vector<char> block(16 << 20);
  for (size_t i = 0; i < files.size(); i++) {
    printf("\n\\%zu-grams:\n", i + 1); FILE *f = fopen(files[i].c_str(), "r"); size_t k; while ((k = fread(block.data(), 1, block.size(), f)) > 0) fwrite(block.data(), 1, k, stdout);
    fclose(f); remove(files[i].c_str()); fprintf(stderr, "order %zu: %llu of %llu n-grams kept\n", i + 1, kept[i], all[i]);
  }
  printf("\n\\end\\\n");
}
