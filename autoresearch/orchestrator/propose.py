"""Batch proposer for the NNUE autoresearch funnel.

Emits N candidate training configs sampled from configs/search_space.yaml.

Two modes:
  * random   (default, no API key needed) -- uniform/loguniform/choice sampling.
  * llm      (--use-llm) -- Opus 4.8 reads a compact summary of past results and
             proposes the next batch, steering toward promising regions. Falls back
             to random sampling for any slot the model fails to fill.

Each emitted config is:
  * written to <out_dir>/<id>.json
  * appended to the ledger with status="proposed"
  * de-duplicated against ledger.seen_ids() so we never re-train a config.

Usage:
  python propose.py --space configs/search_space.yaml --ledger ledger/results.jsonl \
      --out batches/0 --n 100 --batch 0 [--use-llm]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from typing import Any, Dict, List

from ledger import Ledger, config_id

MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-opus-4-8")


# --- search space ---------------------------------------------------------------
def load_space(path: str) -> Dict[str, Any]:
    import yaml  # lazy: only loading a YAML file needs PyYAML; sampling/rendering don't
    with open(path) as fh:
        return yaml.safe_load(fh)


def sample_one(space: Dict[str, Any], rng: random.Random) -> Dict[str, Any]:
    """Random draw from the per-knob distributions in `space`."""
    cfg: Dict[str, Any] = {}
    for flag, spec in space.items():
        t = spec["type"]
        if t == "choice":
            cfg[flag] = rng.choice(spec["values"])
        elif t == "uniform":
            cfg[flag] = round(rng.uniform(spec["low"], spec["high"]), 6)
        elif t == "loguniform":
            lo, hi = math.log(spec["low"]), math.log(spec["high"])
            cfg[flag] = float(f"{math.exp(rng.uniform(lo, hi)):.3g}")
        elif t == "int":
            cfg[flag] = rng.randint(spec["low"], spec["high"])
        else:
            raise ValueError(f"unknown knob type {t!r} for {flag}")
    return cfg


def merge_baseline(baseline: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Full config = baseline recipe overridden by the sampled knobs + proxy budget."""
    out = dict(baseline)
    out.update(cfg)
    return out


# --- rendering ------------------------------------------------------------------
def render_flags(config: Dict[str, Any]) -> List[str]:
    """{flag: value} -> ['--flag', 'value', ...] for train.py."""
    argv: List[str] = []
    for flag, value in config.items():
        argv += [f"--{flag}", str(value)]
    return argv


# --- llm steering ---------------------------------------------------------------
def compact_history(ledger: Ledger, k: int = 40) -> List[Dict[str, Any]]:
    """Smallest summary that still steers: best rows by gauntlet Elo."""
    rows = ledger.all()
    scored = [r for r in rows if r.get("gauntlet_elo") is not None]
    scored.sort(key=lambda r: r["gauntlet_elo"], reverse=True)
    out = []
    for r in scored[:k]:
        out.append({
            "config": {kk: vv for kk, vv in r["config"].items()},
            "val_loss": r.get("val_loss"),
            "gauntlet_elo": r.get("gauntlet_elo"),
            "sprt": (r.get("sprt") or {}).get("result"),
        })
    return out


def llm_propose(space, baseline, history, n, model) -> List[Dict[str, Any]]:
    """Ask Opus for n configs. Returns [] on any failure so caller can fall back."""
    try:
        import anthropic
    except ImportError:
        print("[propose] anthropic SDK not installed; using random sampling")
        return []
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("[propose] ANTHROPIC_API_KEY unset; using random sampling")
        return []

    tool = {
        "name": "emit_configs",
        "description": "Return the next batch of NNUE training configs to try.",
        "input_schema": {
            "type": "object",
            "properties": {
                "configs": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": "Each object maps a search-space flag to a value.",
                }
            },
            "required": ["configs"],
        },
    }
    prompt = (
        "You are steering an autonomous NNUE architecture search for Stockfish.\n"
        f"Search space (knob -> spec):\n{json.dumps(space, indent=2)}\n\n"
        f"Baseline (master-net) recipe:\n{json.dumps(baseline, indent=2)}\n\n"
        f"Results so far (best {len(history)} by gauntlet Elo; higher is better, "
        "val_loss lower is better):\n"
        f"{json.dumps(history, indent=2)}\n\n"
        f"Propose {n} NEW configs (only keys present in the search space). Exploit the "
        "promising regions but keep ~30% exploration. Remember val_loss correlates only "
        "weakly with Elo, so do not over-optimize it. Call emit_configs."
    )
    client = anthropic.Anthropic()
    msg = client.messages.create(
        model=model, max_tokens=8192, tools=[tool],
        tool_choice={"type": "tool", "name": "emit_configs"},
        messages=[{"role": "user", "content": prompt}],
    )
    for block in msg.content:
        if getattr(block, "type", None) == "tool_use" and block.name == "emit_configs":
            return block.input.get("configs", [])
    return []


# --- main -----------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", required=True)
    ap.add_argument("--ledger", required=True)
    ap.add_argument("--out", required=True, help="dir to write <id>.json config files")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--batch", type=int, default=0)
    ap.add_argument("--use-llm", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    spec = load_space(args.space)
    space, baseline = spec["space"], spec["baseline"]
    proxy = spec.get("proxy_budget", {})
    rng = random.Random(args.seed + args.batch)

    led = Ledger(args.ledger)
    seen = led.seen_ids()
    os.makedirs(args.out, exist_ok=True)

    # 1) get raw knob-sets (llm-steered or random)
    raw: List[Dict[str, Any]] = []
    if args.use_llm:
        raw = llm_propose(space, baseline, compact_history(led), args.n, MODEL)
    # 2) top up / fall back with random draws until we have n unique, unseen configs
    emitted = 0
    pool = list(raw)
    while emitted < args.n:
        knobs = pool.pop(0) if pool else sample_one(space, rng)
        # keep only valid keys; drop hallucinated flags
        knobs = {k: v for k, v in knobs.items() if k in space}
        if not knobs:
            continue
        config = merge_baseline(baseline, knobs)
        config.update(proxy)  # proxy budget wins for the screening pass
        rid = config_id(config)
        if rid in seen:
            continue
        seen.add(rid)
        with open(os.path.join(args.out, f"{rid}.json"), "w") as fh:
            json.dump({"id": rid, "config": config, "flags": render_flags(config)}, fh, indent=2)
        led.append({"id": rid, "config": config, "status": "proposed", "batch": args.batch})
        emitted += 1
    print(f"[propose] emitted {emitted} configs to {args.out} (batch {args.batch})")


if __name__ == "__main__":
    main()
