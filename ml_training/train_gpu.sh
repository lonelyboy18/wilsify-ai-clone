#!/usr/bin/env bash
# Full training run for a machine with an NVIDIA GPU (Linux, WSL2, or Git Bash on Windows). Run it from the repo root:
#   python -m venv ml_training/.venv && source ml_training/.venv/bin/activate
#   pip install torch && pip install -r ml_training/requirements.txt && pip install --no-deps tinysoundfont==0.3.7
#   bash ml_training/train_gpu.sh
# Every step can be repeated: training continues from its last checkpoint.
set -euo pipefail
CACHE=ml_training/data/cache
RUN=${RUN:-ml_training/runs/gpu}
TRACKS=${TRACKS:-20000}
EPOCHS=${EPOCHS:-40}
BATCH=${BATCH:-32}
export PYTHONPATH="${PYTHONPATH:-}:.:backend" OMP_NUM_THREADS=1

python -c "import torch; assert torch.cuda.is_available(), 'no CUDA GPU found'; print(torch.cuda.get_device_name())"
[ -f $CACHE/val/meta_0.npz ]   || python -m ml_training.data.synth_dataset --split val --count 300 --out $CACHE/val
[ -f $CACHE/train/meta_0.npz ] || python -m ml_training.data.synth_dataset --split train --count "$TRACKS" --out $CACHE/train
# then, for real guitar: ml_training/fine_tune.py
python -m ml_training.train --data $CACHE --run "$RUN" --epochs "$EPOCHS" --batch "$BATCH" --frames 688 --lr 1.5e-3
python -m ml_training.export_onnx --checkpoint "$RUN/best.pt" --out ml_training/artifacts/wilsify_audio_v1.onnx
python -m ml_training.score_synth --engine onnx_v1 --count 100
cd backend && python -m evaluation.run_evaluation --engines v2,onnx_v1 --out-dir ../ml_training/eval_runs
