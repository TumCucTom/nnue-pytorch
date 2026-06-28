#!/bin/bash
#SBATCH --job-name=ar-train
#SBATCH --gres=gpu:1                 # ONE H200 per task -- the net is tiny; parallelism beats DDP
#SBATCH --cpus-per-task=16           # feed the C++ data loader (training is data-loader bound)
#SBATCH --mem=48G
#SBATCH --time=02:00:00              # per-task cap for the short proxy budget
# EDIT: set your cluster's account/partition:
###SBATCH --account=CHANGE_ME
###SBATCH --partition=CHANGE_ME
#
# One array task == one candidate. Args: <batch_dir> <ledger_path>
# Reads the Nth proposed config (N = SLURM_ARRAY_TASK_ID), trains it, writes the
# val_loss + ckpt_path back into the ledger.
#
# Submitted by funnel.py (which sets --array). Manual example:
#   sbatch --array=0-99 train_array.sbatch batches/0 ledger/results.jsonl
#
# To pack multiple runs per H200 (the net underutilizes one GPU), submit several
# arrays bound to the same node with NVIDIA MPS enabled, or use --gres=gpu:1 with
# --ntasks-per-gpu>1 if your scheduler supports it.
set -euo pipefail

BATCH_DIR="$1"
LEDGER="$2"
HERE="$(cd "$(dirname "$0")" && pwd)"
NNUE_REPO="${NNUE_REPO:-/path/to/nnue-pytorch}"          # EDIT
DATA_TRAIN="${AR_DATA_TRAIN:-/scratch/sf/train.binpack}" # EDIT: staged on fast scratch
DATA_VAL="${AR_DATA_VAL:-/scratch/sf/val.binpack}"       # EDIT: held-out validation

# --- environment (Slurm + bare conda/modules) ---
module load cuda                                          # EDIT module name/version
source "${AR_CONDA_ACTIVATE:-$HOME/micromamba/bin/activate}" nnue   # EDIT env name/path

# --- pick this task's config ---
mapfile -t CONFIGS < <(ls "$BATCH_DIR"/*.json | sort)
CFG="${CONFIGS[$SLURM_ARRAY_TASK_ID]}"
ID="$(python -c "import json,sys;print(json.load(open(sys.argv[1]))['id'])" "$CFG")"
RUNDIR="$BATCH_DIR/run-$ID"
mkdir -p "$RUNDIR"

python "$HERE/../orchestrator/ledger_cli.py" "$LEDGER" "$ID" --set status=training

# --- render flags and train (single GPU) ---
FLAGS=$(python -c "import json,sys;print(' '.join(json.load(open(sys.argv[1]))['flags']))" "$CFG")
srun python "$NNUE_REPO/train.py" "$DATA_TRAIN" \
    --validation-datasets "$DATA_VAL" --validation-size 1000000 \
    --accelerator cuda --gpus 0 --num-workers "$SLURM_CPUS_PER_TASK" \
    --default-root-dir "$RUNDIR" \
    $FLAGS

# --- locate outputs and record back to the ledger ---
CKPT=$(ls -t "$RUNDIR"/lightning_logs/version_*/checkpoints/last.ckpt | head -1)
VAL_LOSS=$(python "$HERE/metrics.py" val-loss "$RUNDIR")
python "$HERE/../orchestrator/ledger_cli.py" "$LEDGER" "$ID" \
    --set status=trained --set "ckpt_path=$CKPT" --set-float "val_loss=$VAL_LOSS"
