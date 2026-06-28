#!/bin/bash
#SBATCH --job-name=ar-sprt
#SBATCH --cpus-per-task=128          # the real gate -- give it the whole node
#SBATCH --mem=32G
#SBATCH --time=08:00:00
###SBATCH --account=CHANGE_ME
###SBATCH --partition=CHANGE_ME
#
# The true Elo gate: a proper SPRT of one candidate vs master. Only gauntlet
# survivors reach here. Writes the verdict dict back to the ledger.
# Args: <nnue_path> <id> <ledger_path>
#
# Bounds mirror fishtest STC: elo0=0, elo1=2, alpha=beta=0.05. For LTC re-run
# with a longer TC by overriding AR_SPRT_TC.
set -euo pipefail

NET="$1"
ID="$2"
LEDGER="$3"
HERE="$(cd "$(dirname "$0")" && pwd)"

FASTCHESS="${AR_FASTCHESS:-fastchess}"                    # EDIT
SF_MASTER="${AR_SF_MASTER:-/scratch/sf/stockfish-master}" # EDIT
SF_TEST="${AR_SF_TEST:-/scratch/sf/stockfish-test}"       # EDIT
BOOK="${AR_BOOK:-/scratch/sf/noob_3moves.epd}"            # EDIT
TC="${AR_SPRT_TC:-10+0.1}"                                # STC default; LTC e.g. 60+0.6
ELO0="${AR_SPRT_ELO0:-0}"
ELO1="${AR_SPRT_ELO1:-2}"
MAXGAMES="${AR_SPRT_MAXGAMES:-120000}"

source "${AR_CONDA_ACTIVATE:-$HOME/micromamba/bin/activate}" nnue   # EDIT

LOG="$(dirname "$NET")/sprt-$ID.log"
python "$HERE/../orchestrator/ledger_cli.py" "$LEDGER" "$ID" --set status=sprt_running

"$FASTCHESS" \
    -engine cmd="$SF_TEST" name=test option.EvalFile="$NET" \
    -engine cmd="$SF_MASTER" name=master \
    -each tc="$TC" -rounds "$((MAXGAMES/2))" -games 2 -repeat \
    -openings file="$BOOK" format=epd order=random \
    -sprt elo0="$ELO0" elo1="$ELO1" alpha=0.05 beta=0.05 \
    -concurrency "$SLURM_CPUS_PER_TASK" | tee "$LOG" || true

VERDICT=$(python "$HERE/metrics.py" sprt "$LOG")
python "$HERE/../orchestrator/ledger_cli.py" "$LEDGER" "$ID" \
    --set status=sprt --set-json "sprt=$VERDICT"
