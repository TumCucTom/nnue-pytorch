"""Parse training/match outputs into the scalar metrics the funnel records.

Subcommands (all print a single value or a JSON object to stdout):
  val-loss <rundir>   -> final validation loss from Lightning logs (CSV or TB events)
  gauntlet <pgn>      -> {"elo": x, "err": y} from a gauntlet PGN (W/L/D -> Elo)
  sprt <logfile>      -> {"result": accepted|rejected|running, "llr":, "elo":, "games":}

Best-effort parsers: chess tooling output formats drift, so each falls back
gracefully and the funnel treats a missing metric as a failed stage.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import sys
from typing import Optional, Tuple


# --- validation loss ------------------------------------------------------------
def parse_val_loss(rundir: str) -> Optional[float]:
    # 1) CSVLogger metrics.csv (if enabled)
    for csv in glob.glob(os.path.join(rundir, "**", "metrics.csv"), recursive=True):
        last = None
        with open(csv) as fh:
            header = fh.readline().strip().split(",")
            if "val_loss" not in header:
                continue
            idx = header.index("val_loss")
            for line in fh:
                cells = line.strip().split(",")
                if len(cells) > idx and cells[idx] != "":
                    last = float(cells[idx])
        if last is not None:
            return last
    # 2) TensorBoard event files
    try:
        from tensorboard.backend.event_processing import event_accumulator
    except ImportError:
        return None
    best = None
    for ev in glob.glob(os.path.join(rundir, "**", "events.out.tfevents.*"), recursive=True):
        ea = event_accumulator.EventAccumulator(ev)
        ea.Reload()
        tags = ea.Tags().get("scalars", [])
        tag = next((t for t in tags if "val_loss" in t.lower()), None)
        if tag:
            vals = [s.value for s in ea.Scalars(tag)]
            if vals:
                best = vals[-1] if best is None else min(best, vals[-1])
    return best


# --- Elo from a W/L/D record ----------------------------------------------------
def _elo(score: float) -> float:
    score = min(max(score, 1e-4), 1 - 1e-4)
    return -400.0 * math.log10(1.0 / score - 1.0)


def parse_gauntlet_pgn(pgn_path: str) -> Tuple[Optional[float], Optional[float]]:
    """Count results of the TEST engine vs master from PGN headers -> (elo, err)."""
    w = l = d = 0
    if not os.path.exists(pgn_path):
        return None, None
    with open(pgn_path, errors="ignore") as fh:
        for line in fh:
            m = re.match(r'\[Result "([^"]+)"\]', line.strip())
            if not m:
                continue
            r = m.group(1)
            if r == "1-0":
                w += 1
            elif r == "0-1":
                l += 1
            elif r == "1/2-1/2":
                d += 1
    n = w + l + d
    if n == 0:
        return None, None
    score = (w + 0.5 * d) / n
    elo = _elo(score)
    # crude 95% error band from the score's standard error
    var = (w * (1 - score) ** 2 + l * (0 - score) ** 2 + d * (0.5 - score) ** 2) / n
    se = math.sqrt(max(var, 1e-12) / n)
    err = abs(_elo(min(max(score + 1.96 * se, 1e-4), 1 - 1e-4)) - elo)
    return round(elo, 2), round(err, 2)


# --- SPRT verdict ---------------------------------------------------------------
def parse_sprt(log_path: str) -> dict:
    out = {"result": "running", "llr": None, "elo": None, "games": None}
    if not os.path.exists(log_path):
        return out
    text = open(log_path, errors="ignore").read()
    m = re.search(r"LLR:\s*([-\d.]+)", text)
    if m:
        out["llr"] = float(m.group(1))
    m = re.search(r"Elo[^:]*:\s*([-\d.]+)", text)
    if m:
        out["elo"] = float(m.group(1))
    m = re.search(r"Games:\s*(\d+)", text)
    if m:
        out["games"] = int(m.group(1))
    if re.search(r"H1 was accepted|SPRT.*accepted", text, re.I):
        out["result"] = "accepted"
    elif re.search(r"H0 was accepted|SPRT.*rejected", text, re.I):
        out["result"] = "rejected"
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("val-loss"); p.add_argument("rundir")
    p = sub.add_parser("gauntlet"); p.add_argument("pgn")
    p = sub.add_parser("sprt"); p.add_argument("log")
    args = ap.parse_args()

    if args.cmd == "val-loss":
        v = parse_val_loss(args.rundir)
        if v is None:
            sys.exit("could not parse val_loss")
        print(v)
    elif args.cmd == "gauntlet":
        elo, err = parse_gauntlet_pgn(args.pgn)
        print(json.dumps({"elo": elo, "err": err}))
    elif args.cmd == "sprt":
        print(json.dumps(parse_sprt(args.log)))


if __name__ == "__main__":
    main()
