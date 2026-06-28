"""Proxy -> Elo calibration for the NNUE autoresearch funnel.

The whole funnel rests on the cheap proxies (validation loss, gauntlet Elo)
predicting the expensive truth (SPRT Elo). They don't predict it perfectly --
that gap is the #1 failure mode -- so we continuously fit and report the mapping
from ledger rows that have reached an SPRT verdict, and warn when the proxy is
a poor predictor (i.e. the proposer is at risk of overfitting it).

Model: sprt_elo ~ b0 + b1*val_loss + b2*gauntlet_elo  (ordinary least squares).
We report R^2 and per-feature correlation so a human can see which proxy is
actually carrying signal.

Usage:
  python calibration.py --ledger ledger/results.jsonl
"""

from __future__ import annotations

import argparse
import json
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ledger import Ledger


def _sprt_elo(row: Dict[str, Any]) -> Optional[float]:
    s = row.get("sprt") or {}
    return s.get("elo")


def build_xy(rows: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Rows with both proxies and an SPRT Elo -> design matrix X and target y."""
    X, y = [], []
    for r in rows:
        vl, ge, se = r.get("val_loss"), r.get("gauntlet_elo"), _sprt_elo(r)
        if vl is None or ge is None or se is None:
            continue
        X.append([1.0, float(vl), float(ge)])
        y.append(float(se))
    return np.array(X), np.array(y), ["intercept", "val_loss", "gauntlet_elo"]


def fit(X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, float]:
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ coef
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2)) or 1e-12
    r2 = 1.0 - ss_res / ss_tot
    return coef, r2


def report(ledger_path: str) -> Dict[str, Any]:
    led = Ledger(ledger_path)
    rows = led.with_sprt()
    X, y, names = build_xy(rows)
    out: Dict[str, Any] = {"n_sprt_rows": len(y)}
    if len(y) < 5:
        out["status"] = "insufficient_data"
        out["note"] = "Need >=5 SPRT-verdict rows before calibration is meaningful."
        return out

    coef, r2 = fit(X, y)
    out["coefficients"] = dict(zip(names, [round(c, 4) for c in coef]))
    out["r2"] = round(r2, 3)
    # raw correlations so a human sees which proxy carries signal
    vl = X[:, 1]
    ge = X[:, 2]
    out["corr_val_loss_vs_sprt"] = round(float(np.corrcoef(vl, y)[0, 1]), 3)
    out["corr_gauntlet_vs_sprt"] = round(float(np.corrcoef(ge, y)[0, 1]), 3)
    out["status"] = "ok"
    if r2 < 0.25:
        out["warning"] = (
            "Proxies poorly predict SPRT Elo (R^2 < 0.25). Treat gauntlet ranking as "
            "weak; widen the SPRT gate and do not let the proposer chase val_loss."
        )
    return out


def predict_elo(coef: np.ndarray, val_loss: float, gauntlet_elo: float) -> float:
    return float(coef[0] + coef[1] * val_loss + coef[2] * gauntlet_elo)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ledger", required=True)
    args = ap.parse_args()
    print(json.dumps(report(args.ledger), indent=2))


if __name__ == "__main__":
    main()
