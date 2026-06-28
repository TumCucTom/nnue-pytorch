"""Append-only experiment ledger for the NNUE autoresearch funnel.

One JSON object per line in ``ledger/results.jsonl``. Every stage of the funnel
(train -> serialize -> gauntlet -> sprt) updates the row for a candidate in place
by appending a new revision; readers see the latest revision per ``id``.

Schema (all keys optional except ``id`` and ``config``):
    id            str    stable hash of the rendered config (also the dedup key)
    config        dict   {train.py-flag: value} sampled from the search space
    status        str    proposed | trained | serialized | gauntlet | sprt | failed
    val_loss      float  validation loss proxy logged by train.py
    gauntlet_elo  float  approximate ordo Elo vs master (cheap filter)
    gauntlet_err  float  +/- error on gauntlet_elo
    sprt          dict   {result: accepted|rejected, llr, elo, games, tc}
    nnue_path     str    path to the serialized nn-*.nnue
    note          str    free-form (e.g. failure reason)
    batch         int    proposer batch index that emitted this candidate
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Dict, Iterator, List, Optional


def config_id(config: Dict[str, Any]) -> str:
    """Stable short id for a config, used as both primary key and dedup key."""
    blob = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


class Ledger:
    def __init__(self, path: str) -> None:
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    # --- writing -----------------------------------------------------------
    def append(self, record: Dict[str, Any]) -> None:
        if "id" not in record:
            record["id"] = config_id(record["config"])
        with open(self.path, "a") as fh:
            fh.write(json.dumps(record, separators=(",", ":")) + "\n")

    def update(self, rid: str, **fields: Any) -> Dict[str, Any]:
        """Append a new revision merging ``fields`` onto the latest row for ``rid``."""
        latest = self.get(rid) or {"id": rid}
        latest.update(fields)
        self.append(latest)
        return latest

    # --- reading -----------------------------------------------------------
    def _iter_raw(self) -> Iterator[Dict[str, Any]]:
        if not os.path.exists(self.path):
            return
        with open(self.path) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    yield json.loads(line)

    def latest_by_id(self) -> Dict[str, Dict[str, Any]]:
        """Collapse the append log to the most recent revision per id."""
        out: Dict[str, Dict[str, Any]] = {}
        for row in self._iter_raw():
            out[row["id"]] = row
        return out

    def get(self, rid: str) -> Optional[Dict[str, Any]]:
        return self.latest_by_id().get(rid)

    def all(self) -> List[Dict[str, Any]]:
        return list(self.latest_by_id().values())

    def seen_ids(self) -> set:
        """Ids already proposed -- used by the proposer to avoid re-trying configs."""
        return set(self.latest_by_id().keys())

    def with_sprt(self) -> List[Dict[str, Any]]:
        """Rows that reached an SPRT verdict -- the calibration training set."""
        return [r for r in self.all() if isinstance(r.get("sprt"), dict)
                and r["sprt"].get("result") in ("accepted", "rejected")]


if __name__ == "__main__":  # tiny smoke test, runs anywhere
    import tempfile

    tmp = tempfile.mkdtemp()
    led = Ledger(os.path.join(tmp, "results.jsonl"))
    cfg = {"model-config.l1": 1280, "max-epochs": 120}
    rid = config_id(cfg)
    led.append({"config": cfg, "status": "proposed", "batch": 0})
    led.update(rid, status="trained", val_loss=0.0123)
    led.update(rid, status="gauntlet", gauntlet_elo=3.4, gauntlet_err=2.1)
    assert led.get(rid)["val_loss"] == 0.0123
    assert led.get(rid)["status"] == "gauntlet"
    assert led.seen_ids() == {rid}
    print("ledger ok:", led.get(rid))
