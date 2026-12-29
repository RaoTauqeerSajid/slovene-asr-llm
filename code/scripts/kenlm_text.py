"""Training text for the 4-gram, in the ASR model's own subword units.

The thesis fed the raw manifest text to the tokenizer. "<spn>" is not in its vocabulary, so it became the letters s, p, n
between unknown tokens, and the symbol the ASR really emits (▩) never occurred. Here each event tag is first replaced by
that symbol. Everything else follows NeMo's train_kenlm.py: subword ids shifted by 100 and written as single characters.

Usage: kenlm_text.py <train.nemo> <tokenizer.model> <out.txt>
"""
import json
import re
import sys

import sentencepiece

from scoring import SYMBOL_TO_EVENT

TOKEN_OFFSET = 100
EVENT_TO_SYMBOL = {v: k for k, v in SYMBOL_TO_EVENT.items()}
TAG = re.compile("|".join(map(re.escape, EVENT_TO_SYMBOL)))

manifest, tokenizer_file, out_file = sys.argv[1:]
tokenizer = sentencepiece.SentencePieceProcessor(model_file=tokenizer_file)
unknown = lines = tokens = events = 0
with open(manifest, encoding="utf-8") as src, open(out_file, "w", encoding="utf-8") as dst:
    for line in src:
        text = json.loads(line)["text"]
        text, n = TAG.subn(lambda m: EVENT_TO_SYMBOL[m.group(0)], text)
        ids = tokenizer.encode(" ".join(text.split()))
        unknown += ids.count(0)
        events += n
        lines += 1
        tokens += len(ids)
        dst.write(" ".join(chr(i + TOKEN_OFFSET) for i in ids) + "\n")
print(f"{lines} lines, {tokens} subword tokens, {events} event tags mapped, {unknown} unknown tokens left")
