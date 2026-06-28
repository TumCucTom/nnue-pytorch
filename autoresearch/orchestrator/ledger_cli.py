"""Tiny CLI so shell (sbatch) scripts can update ledger rows.

Examples:
  python ledger_cli.py results.jsonl <id> --set status=trained --set ckpt_path=/x/last.ckpt
  python ledger_cli.py results.jsonl <id> --set-float val_loss=0.0123
  python ledger_cli.py results.jsonl <id> --set-json sprt='{"result":"accepted","elo":2.3}'
"""

from __future__ import annotations

import argparse
import json

from ledger import Ledger


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ledger")
    ap.add_argument("id")
    ap.add_argument("--set", action="append", default=[], metavar="k=v")
    ap.add_argument("--set-float", action="append", default=[], metavar="k=v")
    ap.add_argument("--set-json", action="append", default=[], metavar="k=json")
    args = ap.parse_args()

    fields = {}
    for kv in args.set:
        k, v = kv.split("=", 1)
        fields[k] = v
    for kv in args.set_float:
        k, v = kv.split("=", 1)
        fields[k] = float(v)
    for kv in args.set_json:
        k, v = kv.split("=", 1)
        fields[k] = json.loads(v)

    led = Ledger(args.ledger)
    row = led.update(args.id, **fields)
    print(f"[ledger_cli] {args.id}: {json.dumps({k: row.get(k) for k in fields})}")


if __name__ == "__main__":
    main()
