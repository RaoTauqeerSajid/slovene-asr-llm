# Shared settings for every job. Source folders are mounted read-only; only csl-paper is writable.
BASE=$BASE
IMAGE="$HOME/nemo:26.02.01_container.sqfs"
MOUNTS="$BASE/thesis_home:/home_ro:ro,$BASE/datasets:/dataset:ro,$BASE/thesis_home/csl-paper:/paper"
RUN=(srun --container-image="$IMAGE" --container-mounts="$MOUNTS" --container-workdir=/paper --no-container-mount-home)
export HF_HUB_CACHE=/home_ro/.cache/huggingface/hub HF_HUB_OFFLINE=1 HF_HOME=/paper/.hf WANDB_MODE=disabled
export PYTHONPATH=/paper/tools/py:/paper/scripts PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
# CPU-only nodes have no NVIDIA hook: call this first in jobs that need no GPU.
no_gpu() { export NVIDIA_VISIBLE_DEVICES=void; RUN+=(--container-env=NVIDIA_VISIBLE_DEVICES); }
