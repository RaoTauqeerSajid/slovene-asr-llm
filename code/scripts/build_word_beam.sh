#!/bin/bash
# Builds tools/word_beam (scripts/word_beam.cpp) with the KenLM version of tools/VERSIONS. Run in csl-paper.
set -e
K=work/src/kenlm; O=work/src/obj; F="-O3 -march=x86-64-v2 -DNDEBUG -DKENLM_MAX_ORDER=6 -I$K -std=c++17 -pthread"
ls $K/util/*.cc $K/lm/*.cc $K/util/double-conversion/*.cc | grep -v -E "(_test|_main|main)\.cc$" | xargs -P 4 -I{} sh -c "o=$O/\$(echo {} | tr / _).o; [ -f \$o ] || g++ $F -w -c {} -o \$o"
g++ $F -o tools/word_beam.new scripts/word_beam.cpp $O/*.o -lrt
mv tools/word_beam.new tools/word_beam
