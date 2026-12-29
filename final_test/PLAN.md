# Final test on speech that was never used: ROG-dialog 2.0

Written on 24 December 2026, 10:01 UTC, before any system had processed a recording of this corpus. Nothing below may be changed after the first result. The result goes into the
paper whatever it is.

## Why
All six test sets had been seen before the last rules were added (penalty for unknown words, rule for broken answers, removal of introductions).

## Data
ROG-dialog 2.0 (Verdonik et al., CLARIN.SI, 11356/2637, November 2026, CC BY-SA 4.0): 12 private conversations of 25 speakers from all regions of Slovenia, recorded in 2025, so after the
publication of the recogniser (2022). All 12 conversations are used, not only the test part of the corpus, because nothing is trained or chosen on them.

- Reference: the standardised transcription (`*-std.trs`).
- Utterance: a turn of one speaker. Stretches between two time marks inside a turn are joined up to 15 seconds. Turns with two speakers at the same time are left out, as in the ARTUR splits.
- Stretches without a word in the reference are left out (0.01 hours).
- `+`, which joins two words that are spoken as one ("ne+bom"), becomes a space. All other rules are those of Section 3.11 of the paper.
- Result: 4,001 utterances, 4.47 hours, 42,646 words. `rog.nemo` SHA-256 c3e0ff5852691d9d89a08be52fb8d5221a63c9044c8563355803c74bb0c3a3f2

## Systems (everything as in the paper; no weight, prompt, model or rule is chosen again)
Weights in `work/round4/frozen_weights.json`, SHA-256 0cad5cc5c1ecaa30281faff24666ce5733ed3a883ddb1edfee5b1302889221c5

1. recogniser, beam search; greedy decoding
2. subword 4-gram fusion; word 4-gram fusion with and without the penalty for unknown words; word 4-gram rescoring
3. rescoring of the plain lists (N = 100) with all 15 causal LLMs and SloBERTa
4. error correction, hypothesis selection, mapping and the speech-augmented LLM: the configurations that the paper chooses on the ARTUR development set (mapping after one model has been replaced, see E4b in PLAN.md)
5. word 4-gram fusion, then rescoring with SlovenianGPT (N = 100 and 10; also without the penalty), and then mapping with the model that the paper chooses for these lists

## Measures
WER over all words. 95% confidence intervals from 100,000 draws of whole conversations (12 groups), paired. Two-sided p-values as in the paper, corrected with Holm's method within this test.

## Comparisons
- every system in 2, 4 and 5, and SlovenianGPT, against the recogniser with beam search
- SlovenianGPT against word 4-gram fusion; fusion and SlovenianGPT together against each of them alone
- the six adapted LLMs against their parents; GaMS-2B against Gemma 2 27B
- word 4-gram fusion, with and without the penalty, against the nine general LLMs
- fusion with against without the penalty, alone and with SlovenianGPT
- after the fusion: mapping against rescoring (N = 100 and N = 10)

---
## Notes written after the test (the plan above was not changed)
- Stretches shorter than 0.2 seconds were left out by the program (2 utterances, 2 words). The rule was missing in the text above; the numbers of utterances and words above already contain it.
- Word 4-gram rescoring was first calculated with a reduced model file that lacks 11,664 words of the new hypotheses (29.48%). An independent check found this. It was calculated again with the complete model and the same weights. Nothing else used this file.
- Not planned: the mapping models that the paper had not chosen, SlovenianGPT with ten hypotheses on the plain lists, the kinds of errors, the WER without hesitation sounds, the WER of the best hypotheses in the lists, and the comparisons of word 4-gram rescoring with the general LLMs, the two fusions and SlovenianGPT.
- The scores of all causal LLMs were calculated separately for every hypothesis. In the main experiments, beginnings shared by several hypotheses were calculated once for four LLMs and for the lists of the fusion; this can change a WER by up to about 0.05 points (Section S1.9).
- The mapping model after the word 4-gram fusion was chosen by its result on the ARTUR development set, as planned; this run on the development set ended after the first results on ROG-dialog were known.
- Added on 25 December 2026, not planned: an exact test for the 45 comparisons (the two systems exchanged within each of the 12 conversations, all 4,096 ways, Holm's correction), intervals from a t distribution with 11 degrees of freedom, the WER without the rule for broken answers, and the comparison of mapping with rescoring of ten hypotheses. The paper calls a difference in this test significant only if the planned bootstrap test and the exact test agree.
