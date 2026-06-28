#!/bin/bash
#SBATCH --job-name=ar-gauntlet
#SBATCH --cpus-per-task=64           # CPU match-play; scale to the node
#SBATCH --mem=16G
#SBATCH --time=04:00:00
###SBATCH --account=CHANGE_ME
###SBATCH --partition=CHANGE_ME
#
# Cheap filter: play each serialized candidate as a fixed-games gauntlet vs the
# master net, parse W/L/D -> approximate Elo, write it back to the ledger.
# Args: <batch_dir> <ledger_path>
#
# Uses fastchess directly (one gauntlet per net) rather than run_games.py's daemon
# mode so it fits a one-shot Slurm job. run_games.py remains an option for a
# long-lived ordo-ranked watcher if you prefer.
set -euo pipefail

BATCH_DIR="$1"
LEDGER="$2"
HERE="$(cd "$(dirname "$0")" && pwd)"

FASTCHESS="${AR_FASTCHESS:-fastchess}"                    # EDIT path
SF_MASTER="${AR_SF_MASTER:-/scratch/sf/stockfish-master}" # EDIT: master binary
SF_TEST="${AR_SF_TEST:-/scratch/sf/stockfish-test}"       # EDIT: binary that loads EvalFile
BOOK="${AR_BOOK:-/scratch/sf/noob_3moves.epd}"            # EDIT opening book
GAMES="${AR_GAUNTLET_GAMES:-2000}"                        # cheap, noisy on purpose
TC="${AR_GAUNTLET_TC:-10+0.1}"

source "${AR_CONDA_ACTIVATE:-$HOME/micromamba/bin/activate}" nnue   # EDIT

for NET in "$BATCH_DIR"/nn-*.nnue; do
    ID="$(basename "$NET" .nnue | sed 's/^nn-//')"
    PGN="$BATCH_DIR/gauntlet-$ID.pgn"
    "$FASTCHESS" \
        -engine cmd="$SF_TEST" name=test option.EvalFile="$NET" \
        -engine cmd="$SF_MASTER" name=master \
        -each tc="$TC" -rounds "$((GAMES/2))" -games 2 -repeat \
        -openings file="$BOOK" format=epd order=random \
        -concurrency "$SLURM_CPUS_PER_TASK" -pgnout "$PGN" || true
    METRICS=$(python "$HERE/metrics.py" gauntlet "$PGN")
    ELO=$(python -c "import json,sys;print(json.loads(sys.argv[1]).get('elo'))" "$METRICS")
    ERR=$(python -c "import json,sys;print(json.loads(sys.argv[1]).get('err'))" "$METRICS")
    python "$HERE/../orchestrator/ledger_cli.py" "$LEDGER" "$ID" \
        --set status=gauntlet --set-float "gauntlet_elo=$ELO" --set-float "gauntlet_err=$ERR"
done
