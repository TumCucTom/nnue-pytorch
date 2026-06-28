"""Funnel driver for the NNUE autoresearch campaign.

Drives one batch through the funnel:

    proposed --> [train] --> trained --> [serialize] --> serialized
             --> [gauntlet] --> gauntlet --> [sprt] --> sprt --> keep/discard

Each stage updates the ledger so the run is resumable: re-invoking only advances
rows that haven't reached the next status yet. Cluster-specific commands are
isolated in the small shell-out helpers near the top; everything else is portable.

Run with --dry-run anywhere (no Slurm) to print the exact commands per stage.

Usage:
  python funnel.py --batch-dir batches/0 --ledger ledger/results.jsonl \
      --space configs/search_space.yaml --stage all [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from typing import Any, Dict, List, Optional

from ledger import Ledger

# Paths -- override via env to match the cluster layout.
NNUE_REPO = os.environ.get("NNUE_REPO", "/Users/tom/stockfish/nnue-pytorch")
SLURM_DIR = os.environ.get("AR_SLURM_DIR", os.path.join(os.path.dirname(__file__), "..", "slurm"))
GAUNTLET_KEEP_FRAC = float(os.environ.get("AR_GAUNTLET_KEEP_FRAC", "0.2"))
GAUNTLET_MIN_ELO = float(os.environ.get("AR_GAUNTLET_MIN_ELO", "0.0"))


# --- shell-out helpers (the only cluster-specific surface) ----------------------
def run(cmd: List[str], dry: bool, capture: bool = False) -> Optional[str]:
    print("  $", " ".join(cmd))
    if dry:
        return "" if capture else None
    res = subprocess.run(cmd, check=True, text=True, capture_output=capture)
    return res.stdout if capture else None


def sbatch_wait(script: str, args: List[str], dry: bool) -> None:
    """Submit a Slurm job and block until it finishes (--wait)."""
    run(["sbatch", "--wait", script, *args], dry)


# --- stages ---------------------------------------------------------------------
def stage_train(led: Ledger, batch_dir: str, dry: bool) -> None:
    """Submit the array job; each task trains one proposed config -> .ckpt.

    The array script reads <batch_dir>/<id>.json by SLURM_ARRAY_TASK_ID and writes
    val_loss back into the ledger itself (so we stay resumable on requeue)."""
    todo = [r for r in led.all() if r.get("status") == "proposed"]
    if not todo:
        print("[train] nothing proposed; skipping")
        return
    print(f"[train] submitting array for {len(todo)} configs")
    sbatch_wait(os.path.join(SLURM_DIR, "train_array.sbatch"),
                ["--array", f"0-{len(todo) - 1}", batch_dir, led.path], dry)


def stage_serialize(led: Ledger, batch_dir: str, dry: bool) -> None:
    for r in led.all():
        if r.get("status") != "trained":
            continue
        ckpt = r.get("ckpt_path")
        if not ckpt:
            led.update(r["id"], status="failed", note="no ckpt_path after train")
            continue
        out = os.path.join(batch_dir, f"nn-{r['id']}.nnue")
        print(f"[serialize] {r['id']}")
        run(["python", os.path.join(NNUE_REPO, "serialize.py"), ckpt, out,
             "--ft-compression", "leb128", "--description", f"autoresearch {r['id']}"], dry)
        led.update(r["id"], status="serialized", nnue_path=out)


def stage_gauntlet(led: Ledger, batch_dir: str, dry: bool) -> None:
    """Cheap filter: gauntlet vs master via run_games.py, record approximate Elo."""
    todo = [r for r in led.all() if r.get("status") == "serialized"]
    if not todo:
        print("[gauntlet] nothing serialized; skipping")
        return
    print(f"[gauntlet] {len(todo)} nets vs master")
    sbatch_wait(os.path.join(SLURM_DIR, "gauntlet.sbatch"), [batch_dir, led.path], dry)
    # gauntlet.sbatch writes gauntlet_elo/gauntlet_err back into the ledger.


def stage_sprt(led: Ledger, dry: bool) -> None:
    """Gate: run local SPRT only on the gauntlet survivors."""
    survivors = [r for r in led.all()
                 if r.get("status") == "gauntlet" and r.get("gauntlet_elo") is not None]
    survivors.sort(key=lambda r: r["gauntlet_elo"], reverse=True)
    keep_n = max(1, int(len(survivors) * GAUNTLET_KEEP_FRAC))
    kept = [r for r in survivors[:keep_n] if r["gauntlet_elo"] >= GAUNTLET_MIN_ELO]
    for r in survivors[keep_n:]:
        led.update(r["id"], status="discarded", note="below gauntlet keep fraction")
    print(f"[sprt] {len(kept)} survivors -> local SPRT")
    for r in kept:
        sbatch_wait(os.path.join(SLURM_DIR, "sprt.sbatch"),
                    [r["nnue_path"], r["id"], led.path], dry)
        # sprt.sbatch writes the sprt verdict dict back into the ledger.


def summarize(led: Ledger) -> None:
    rows = led.all()
    by_status: Dict[str, int] = {}
    for r in rows:
        by_status[r.get("status", "?")] = by_status.get(r.get("status", "?"), 0) + 1
    winners = [r for r in rows if (r.get("sprt") or {}).get("result") == "accepted"]
    print("[summary] status counts:", json.dumps(by_status))
    print(f"[summary] SPRT-accepted candidates: {len(winners)}")
    for w in winners:
        print(f"   - {w['id']}  elo={w['sprt'].get('elo')}  {w.get('nnue_path')}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-dir", required=True)
    ap.add_argument("--ledger", required=True)
    ap.add_argument("--space", required=False)
    ap.add_argument("--stage", default="all",
                    choices=["all", "train", "serialize", "gauntlet", "sprt", "summary"])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    led = Ledger(args.ledger)
    s, dry = args.stage, args.dry_run
    if s in ("all", "train"):
        stage_train(led, args.batch_dir, dry)
    if s in ("all", "serialize"):
        stage_serialize(led, args.batch_dir, dry)
    if s in ("all", "gauntlet"):
        stage_gauntlet(led, args.batch_dir, dry)
    if s in ("all", "sprt"):
        stage_sprt(led, dry)
    summarize(led)


if __name__ == "__main__":
    main()
