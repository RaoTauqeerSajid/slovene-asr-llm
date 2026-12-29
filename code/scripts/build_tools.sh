#!/bin/bash
# Builds, inside the NeMo container, the beam-search decoder the thesis used (OpenSeq2Seq) and KenLM. Output: /paper/tools
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq --no-install-recommends swig cmake build-essential git zlib1g-dev libbz2-dev liblzma-dev \
  libeigen3-dev libboost-program-options-dev libboost-system-dev libboost-thread-dev libboost-test-dev >/dev/null
mkdir -p /tmp/build && cd /tmp/build
git clone -q --depth 1 -b ctc-decoders https://github.com/NVIDIA/OpenSeq2Seq os2s
cd os2s/decoders
cp /opt/NeMo/scripts/installers/setup_os2s_decoders.py setup.py
git clone -q https://github.com/kpu/kenlm.git
git clone -q https://github.com/progschj/ThreadPool.git
tar xzf /home_ro/slollmasr/beam_search/conformer_ctc/vendor/openfst-1.6.5.tar.gz
mv openfst-1.6.5 openfst-1.6.3   # directory name that NeMo's setup file expects
{ echo "OpenSeq2Seq $(git rev-parse HEAD)"; echo "kenlm $(git -C kenlm rev-parse HEAD)"; echo "ThreadPool $(git -C ThreadPool rev-parse HEAD)"; } > /paper/tools/VERSIONS
mkdir -p kenlm/build && cd kenlm/build
cmake -DCMAKE_BUILD_TYPE=Release -DFORCE_STATIC=ON .. >/dev/null
make -j"$(nproc)" lmplz build_binary >/dev/null
mkdir -p /paper/tools/bin /paper/tools/py
cp bin/lmplz bin/build_binary /paper/tools/bin/
cd ../..
python setup.py install --num_processes 16 > /tmp/build/decoder.log 2>&1 || { tail -40 /tmp/build/decoder.log; exit 1; }
site=$(python -c 'import ctc_decoders, os; print(os.path.dirname(ctc_decoders.__file__))' 2>/dev/null || true)
cd /
site=$(python -c 'import ctc_decoders, os; print(os.path.dirname(ctc_decoders.__file__))')
cp "$site"/ctc_decoders.py "$site"/swig_decoders.py "$site"/_swig_decoders*.so /paper/tools/py/
pip install -q --no-deps --target /paper/tools/py rapidfuzz "https://github.com/kpu/kenlm/archive/master.zip"
PYTHONPATH=/paper/tools/py python -c 'import ctc_decoders, swig_decoders, kenlm, rapidfuzz; print("tools import: ok", ctc_decoders.__file__)'
ls -la /paper/tools/bin /paper/tools/py | head -30
