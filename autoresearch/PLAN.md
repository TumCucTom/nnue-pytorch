# Stockfish NNUE Autoresearch Campaign

## Context

We want to apply a Karpathy-style "autoresearch" loop (autonomous overnight experimentation) to
**Stockfish NNUE net training**, using an Opus 4.8 API agent as the *proposer/researcher* and an HPC
allocation (**32 nodes × 4 H200 = 128 GPUs**, plus each node's ~100+ CPU cores) as the *lab*.

The goal is to autonomously search the NNUE architecture/data/training space for a net that **measurably
increases Stockfish Elo** over the current master net (SFNNv13-class: `L1=1024`, `L2=31`, `L3=32`,
features `HalfKAv2_hm^ + Full_Threats`, 8 layer-stack + 8 PSQT buckets).

**Hard reality this plan is built around:** Stockfish is the strongest engine on earth; passing nets gain
only **+1 to +5 Elo** and most experiments fail. Compute is *necessary but not sufficient* — the binding
constraints are (1) the **proxy→Elo gap** (validation loss does *not* reliably predict Elo), (2) **data
pipeline / CPU feed** (NNUE training is data-loader bound, not GPU-FLOP bound), and (3) the **real Elo gate
is SPRT**. The allocation's CPU pool lets us run our *own* SPRT locally, closing the funnel on-cluster;
public fishtest is only the final community/merge gate.

The design is a **funnel**, not a single fast loop: cheap-and-noisy proxy at the top, expensive-and-true
SPRT at the bottom, so GPU-hours are spent only on survivors.

## Goal & success criteria

- **Milestone A (mandatory first):** Reproduce the current master net's strength from scratch with the
  repo's recipe — confirmed Elo-neutral vs master under local SPRT. *If we cannot reproduce, all downstream
  experiments are meaningless.*
- **Milestone B (proof-of-loop):** The full automated funnel (propose → train → serialize → gauntlet →
  local SPRT → keep/discard → ledger) turns end-to-end on a small budget for ~10 candidates.
- **Milestone C (campaign):** A sustained Opus-driven search produces ≥1 candidate that passes a local
  STC+LTC SPRT with positive Elo, ready to submit to public fishtest.

## System architecture

```
Opus 4.8 API  ── PROPOSER ──►  emits a BATCH of N training configs (JSON) from the search space
   (orchestrator host;          reads the ledger of past results to steer next batch
    not on a GPU)
        │ writes configs
        ▼
Slurm array job  ── TRAIN ──►  128 GPUs, packed 2–4 runs/H200 (net is tiny → underutilizes one H200)
   train.py per task            short proxy budget (Phase 3) or full recipe (confirmation)
        │ .ckpt
        ▼
serialize.py  ── EXPORT ──►  .ckpt → nn-*.nnue  (Stockfish-loadable)
        │
        ▼
Gauntlet (CPU)  ── FILTER ──►  c-chess-cli vs master, approximate ordo Elo  (cheap, noisy)
   keep top slice
        ▼
Local SPRT (CPU)  ── GATE ──►  fastchess/cutechess SPRT, proper bounds  (true-but-expensive)
   survivors only
        ▼
Ledger  ── RECORD ──►  (config, val_loss, gauntlet_elo, sprt_result) → feeds calibration + next proposal
        ▼
Public fishtest  ── MERGE GATE ──►  human-submitted, off-cluster (final validation only)
```

## Repo surface we build on (already verified)

All paths under `/Users/tom/stockfish/nnue-pytorch/`:

- **Training entry:** `train.py` (positional `datasets` = `.binpack`; `tyro.cli(TrainingConfig)` in `config.py`).
  Key flags: `--validation-datasets`, `--validation-size`, `--max-epochs` (default 800),
  `--epoch-size` (default 100M), `--batch-size` (default 16384), `--accelerator {auto,cuda,mps,cpu}`,
  `--gpus`, `--num-workers` (C++ loader threads), `--default-root-dir`, `--max-time DD:HH:MM:SS`,
  `--network-save-period`. Validation loss is the logged proxy metric.
- **Mutation surface (the search space):**
  - `model/config.py` / `model/modules/config.py` → `--model-config.l1|l2|l3`
  - `model/modules/features/__init__.py` → `--nnue-lightning-config.features` (`HalfKAv2_hm^`, `Full_Threats`, combinable)
  - `model/config.py` loss params → `--nnue-lightning-config.loss-params.{lambda,start-lambda,end-lambda,pow-exp,in/out-offset,in/out-scaling,...}`
  - `model/optimizers/config.py` → `--nnue-lightning-config.optimizer-config.{optimizer-name,lr,*-weight-decay}`
  - `data_loader/config.py` → `--dataloader-config.{filtered,wld-filtered,early-fen-skipping,...}` (data curation knobs)
- **Serialize:** `serialize.py <src.ckpt> <out.nnue> [--out-sha --description ... --ft-compression leb128]`
- **Eval harness:** `run_games.py <root_dir> --c-chess-exe ... --stockfish-base ... --stockfish-test ... --book-file-name noob_3moves.epd` → gauntlet vs master + ordo Elo. Reuse for the **cheap gauntlet filter**.
- **Distributed:** `ddp_launcher.py` (wrap `train.py` under `torchrun`); single-GPU per task is what we want for parallel experiments, *not* DDP across 32 GPUs (net too small to scale).
- **Build:** `compile_data_loader.sh` (PGO build of `libtraining_data_loader.so`; needs CMake + clang + OpenMP). `requirements.txt` (lightning, tyro, numba, numpy<2.0, schedulefree, python-chess==0.31.4; torch installed separately).

## Plan

### Phase 0 — Environment setup (Slurm + bare conda/modules)
1. Create a micromamba/conda env on shared storage from `requirements.txt` + a CUDA-matched `torch`
   (`module load cuda/12.x` first; confirm the cluster's CUDA version and pick the matching torch wheel).
2. Compile the C++ data loader natively on a compute node: `compile_data_loader.sh` (verify CMake + clang
   + OpenMP via `module load`). Produces `libtraining_data_loader.so`.
3. Build the eval toolchain on a CPU node: a **master Stockfish binary**, a **test Stockfish binary** that
   loads an external `EvalFile`, **c-chess-cli** (gauntlet) and **fastchess** (SPRT), plus the
   `noob_3moves.epd` book. Stage these on shared scratch.
4. Smoke test: 1 short single-GPU `train.py` run on a tiny binpack subset → confirm it trains, validates,
   checkpoints, and `serialize.py` produces a loadable `.nnue` that the test binary accepts.

### Phase 1 — Data acquisition & staging (source TBD → default to official public binpacks)
1. Identify the dataset: default to the **official public Stockfish training binpacks** referenced on the
   nnue-pytorch wiki / SF data servers (hundreds of GB). *Decision point: confirm exact dataset/URLs, or
   switch to self-play generation using the CPU pool if we want fresh data.*
2. Stage onto **fast scratch** (not home/NFS) — this is the throughput-critical step; the data loader and
   CPU feed, not GPU FLOPs, cap experiment throughput.
3. Hold out a fixed **validation binpack** (never trained on) for the `val_loss` proxy.

### Phase 2 — Milestone A: reproduce the master net (single full run)
1. Run the documented master recipe (full `--max-epochs 800`, default arch/loss/optimizer) on **1 H200**.
   Budget ~6–15 GPU-hr (often CPU/IO-bound — tune `--num-workers` and packing).
2. Serialize → run a **local SPRT vs the published master `.nnue`**. Success = Elo-neutral within bounds.
3. Record baseline `val_loss` and gauntlet/SPRT calibration point in the ledger. **Gate: do not proceed
   until reproduction passes.**

### Phase 3 — Milestone B: build & prove the funnel (small budget)
Scaffold a new top-level dir `/Users/tom/stockfish/autoresearch/`:
- `slurm/train_array.sbatch` — Slurm **array job**, one task per candidate, single-GPU, packs 2–4 runs/H200
  via per-task GPU binding; short proxy budget (e.g. `--max-time` cap or reduced `--epoch-size`/`--max-epochs`).
- `slurm/gauntlet.sbatch` — CPU job wrapping `run_games.py` for the cheap filter.
- `slurm/sprt.sbatch` — CPU job running fastchess/cutechess **SPRT** with explicit elo0/elo1/alpha/beta.
- `orchestrator/propose.py` — **Opus 4.8 API batch proposer**: reads the ledger + search space, emits N
  config JSONs. Sees *compact* result summaries only (keep token cost down).
- `orchestrator/funnel.py` — state machine: submit array → poll Slurm → serialize → gauntlet → SPRT →
  write ledger → trigger next batch. Keep/discard logic + dedup vs already-tried configs.
- `orchestrator/calibration.py` — fits & continuously updates the **proxy(val_loss, gauntlet_elo) → SPRT-Elo**
  mapping from ledger history; flags when the proposer is overfitting the proxy.
- `configs/search_space.yaml` — bounded ranges for the mutation surface (L1 ∈ [768,2048], L2/L3, feature
  set on/off, lambda schedule, lr, weight decay, data-curation flags).
- `ledger/results.jsonl` (or sqlite) — append-only experiment record.

Prove it by running ~10 candidates end-to-end and confirming the ledger fills with real
(config → val_loss → gauntlet_elo → sprt_result) rows.

### Phase 4 — Milestone C: scale to the campaign
1. Opus proposes batches of ~100; array job trains them (short proxy budget); gauntlet filters to top ~10–20%;
   **survivors get a full-budget retrain**, then **local STC SPRT**, then **LTC SPRT** for STC passers.
2. Loop-until-budget / loop-until-dry: keep proposing until a GPU-hour cap or K consecutive barren rounds.
3. Start with the **reliable levers first** (net-size↑ within speed budget; data quality/curation;
   lambda/loss tuning) before exotic architecture — these have the best base rate.

### Phase 5 — Submit winners to public fishtest
Any net passing local STC+LTC SPRT with positive Elo → human-reviewed submission to public fishtest
(off-cluster, the real merge gate). Keep a human in the loop here, as we did for the earlier PRs.

## Compute budget (planning figures)

| Phase | What | GPU-hours | Wall-clock on 128× H200 |
|---|---|---|---|
| Reproduce master (A) | 1 full run + SPRT | ~15–30 | ~1 day |
| Proof-of-loop (B) | ~10 candidates, funnel | ~few hundred | ~1–2 days |
| Campaign (C) | 500–1000 proxy + 30–100 full + SPRT | ~2,000–5,000 | ~1–2 weeks |

CPU (thousands of cores) runs gauntlets + local SPRT in parallel; a single STC SPRT decision ≈ ~1–3 h wall-clock.

## Critical files

**Reused (read/invoke, not modified):** `train.py`, `serialize.py`, `run_games.py`, `ddp_launcher.py`,
`compile_data_loader.sh`, `requirements.txt`, and the config modules under `model/` and `data_loader/`.

**New (to scaffold under `/Users/tom/stockfish/autoresearch/`):** `slurm/train_array.sbatch`,
`slurm/gauntlet.sbatch`, `slurm/sprt.sbatch`, `orchestrator/propose.py`, `orchestrator/funnel.py`,
`orchestrator/calibration.py`, `configs/search_space.yaml`, `ledger/results.jsonl`.

## Risks & honest caveats

- **Proxy→Elo gap is the #1 failure mode.** Trusting `val_loss`/short matches as ground truth yields nets
  that look great and lose SPRT. The calibration layer + funnel are load-bearing, not garnish.
- **Picked-over space:** the SF team sweeps this on fishtest 24/7. A *modest* gain is achievable with a good
  loop; a *novel* one is genuine, uncertain research — no guaranteed timeline.
- **Data-loader/CPU bound:** request **single-GPU Slurm tasks** (array), pack multiple runs per H200, and
  size `--num-workers` + CPU allocation to actually feed the GPUs. Whole-node monolithic jobs waste the H200s.
- **Reproduce first** (Milestone A) is non-negotiable.
- **Token cost:** feed Opus compact result summaries, not raw training logs.

## Verification

1. **Phase 0/1:** smoke `train.py` run produces a `.nnue` the test SF binary loads (`uci` → `setoption name
   EvalFile value <nnue>` → `go depth 5` returns a bestmove).
2. **Milestone A:** local SPRT of reproduced net vs published master is Elo-neutral within bounds → recorded
   in ledger.
3. **Milestone B:** the funnel auto-populates `ledger/results.jsonl` with ≥10 complete rows
   (config → val_loss → gauntlet_elo → sprt_result) with zero manual steps between propose and record.
4. **Milestone C:** ≥1 candidate passes local STC+LTC SPRT with positive Elo; verified by re-running the
   SPRT from a clean state, then submitted to public fishtest.
