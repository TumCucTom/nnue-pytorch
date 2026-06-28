# Stockfish NNUE Autoresearch

Autonomous architecture/data search for Stockfish NNUE nets. An **Opus 4.8 proposer**
suggests training configs; an **HPC lab** (Slurm + H200s + CPU pool) trains and evaluates
them through a **funnel** that spends expensive compute only on survivors.

Plan of record: `/Users/tom/.claude/plans/velvet-sleeping-coral.md`.

```
propose ──► train (GPU array) ──► serialize ──► gauntlet (CPU) ──► SPRT (CPU) ──► keep
  Opus        train.py             serialize.py   fastchess         fastchess
```

The cheap top of the funnel (val_loss, gauntlet Elo) is **noisy and biased**; the bottom
(SPRT) is the truth. `calibration.py` continuously checks how well the proxies predict
SPRT Elo and warns when they don't — do not trust gauntlet ranking blindly.

## Layout

```
autoresearch/
  configs/search_space.yaml     # baseline recipe + the knobs the proposer samples
  orchestrator/
    ledger.py                   # append-only results.jsonl (the shared state)
    ledger_cli.py               # shell-callable ledger updater (used by sbatch)
    propose.py                  # Opus 4.8 batch proposer (random fallback)
    funnel.py                   # stage driver: train->serialize->gauntlet->sprt
    calibration.py              # proxy -> SPRT-Elo fit + overfitting warning
  slurm/
    train_array.sbatch          # 1 GPU/task array; trains one config -> ckpt -> val_loss
    gauntlet.sbatch             # CPU gauntlet vs master -> approximate Elo
    sprt.sbatch                 # CPU SPRT gate vs master -> verdict
    metrics.py                  # parse val_loss / gauntlet PGN / SPRT log
  ledger/results.jsonl          # created at runtime
  batches/<n>/                  # created at runtime: <id>.json configs, nets, pgns, logs
```

## One-time setup on the cluster (Slurm + bare conda/modules)

1. **Env:** `module load cuda/<ver>`, create a conda/micromamba env from
   `nnue-pytorch/requirements.txt` + a CUDA-matched `torch`, plus `pyyaml numpy anthropic`.
2. **Data loader:** run `nnue-pytorch/compile_data_loader.sh` on a compute node.
3. **Eval tools:** build `stockfish-master`, a `stockfish-test` that loads an external
   `EvalFile`, and `fastchess`; fetch `noob_3moves.epd`. Stage on fast scratch.
4. **Data:** stage train/val `.binpack` on fast scratch (Phase 1 of the plan). Hold out a
   validation binpack that is never trained on.
5. **Edit the `# EDIT` lines** in `slurm/*.sbatch` (account, partition, paths, env name) or
   set the `AR_*` / `NNUE_REPO` env vars they read.

## Run the staged campaign

```bash
cd autoresearch
export NNUE_REPO=/path/to/nnue-pytorch
LED=ledger/results.jsonl

# Milestone A — reproduce master first (single full run, then SPRT vs published master).
#   Use the baseline recipe with no proxy budget; confirm Elo-neutral before continuing.

# Milestone B — prove the loop on ~10 candidates:
python orchestrator/propose.py --space configs/search_space.yaml --ledger $LED \
    --out batches/0 --n 10 --batch 0            # add --use-llm to let Opus steer
python orchestrator/funnel.py --batch-dir batches/0 --ledger $LED --stage all
python orchestrator/calibration.py --ledger $LED

# Milestone C — scale: batches of ~100, loop until a GPU-hour cap or K barren rounds.
```

Re-running `funnel.py` is **idempotent/resumable**: each stage only advances rows that
haven't reached the next status, so a requeue after a node failure picks up where it left off.

## Dry run (works anywhere, no Slurm/GPU)

```bash
python orchestrator/propose.py --space configs/search_space.yaml \
    --ledger /tmp/led.jsonl --out /tmp/b0 --n 5 --batch 0
python orchestrator/funnel.py --batch-dir /tmp/b0 --ledger /tmp/led.jsonl --stage all --dry-run
```

This prints the exact `sbatch`/`serialize.py`/`fastchess` commands each stage would run.

## Knobs (env vars)

| Var | Meaning | Default |
|---|---|---|
| `NNUE_REPO` | path to nnue-pytorch | `/Users/tom/stockfish/nnue-pytorch` |
| `ANTHROPIC_MODEL` | proposer model id | `claude-opus-4-8` |
| `AR_DATA_TRAIN` / `AR_DATA_VAL` | binpack paths | `/scratch/sf/*.binpack` |
| `AR_SF_MASTER` / `AR_SF_TEST` / `AR_FASTCHESS` / `AR_BOOK` | eval tool paths | see `slurm/*.sbatch` |
| `AR_GAUNTLET_KEEP_FRAC` | top fraction promoted to SPRT | `0.2` |
| `AR_SPRT_TC` / `AR_SPRT_ELO0` / `AR_SPRT_ELO1` | SPRT params | `10+0.1` / `0` / `2` |

## Reality check

Stockfish is the strongest engine on earth and the SF team sweeps this space on fishtest
24/7. Passing nets gain **+1 to +5 Elo** and most experiments fail. A *modest* gain is a
realistic target for a well-run campaign; a *novel* one is genuine, uncertain research. The
local SPRT gate gets you SPRT-worthy candidates — **public fishtest remains the merge gate.**
