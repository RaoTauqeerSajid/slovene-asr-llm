# Versions

Models: see Table S1 of the supplementary material (repository and commit of every model); base model of Whisper from the package openai-whisper (base.pt, SHA-256 ed3a0b6b1c0edf879ad9b11b1af5a0e6ab5db9205f891f668f8b0e6c6326e34e).

GPU programs, all in the container nvcr.io/nvidia/nemo:26.02.01:

- NeMo 2.7.1, Transformers 4.57.6, vLLM 0.14.2.dev0 (commit d7de043d5, NVIDIA build of 19 February 2026) with FlashInfer 0.5.3, PyTorch 2.10.0a0
- training of the mapping and speech models, original prompts: https://github.com/aklemen/slollmasr, commit 3182bc70bd1cd01566e5939c7ca8783749ea38d9
- beam search with the subword 4-gram model and plain beam search: decoder of OpenSeq2Seq (https://github.com/NVIDIA/OpenSeq2Seq, branch ctc-decoders, commit 5cb391bba14a09142b82c68c5de17d52ab98b51f)
- n-gram models: KenLM (https://github.com/kpu/kenlm, commit 38cf695980384b4981b6db552cbd616d79a75855)
- own programs in C++ in `code/scripts/`: `word_beam.cpp` (search with a word 4-gram model), `ngram_text.cpp` (filter and samples of the text collection; the hash of a sample is calculated there), `overlap.cpp` (search for the test sentences)

Analysis (Python packages):

- numpy 2.2.6
- pandas 2.3.3
- pyarrow 25.0.1
- rapidfuzz 3.14.5
- tokenizers 0.23.3
- matplotlib 3.10.9
