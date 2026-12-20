"""Command line: python -m analytics_toolkit --config configs/credit_risk.yaml"""

from __future__ import annotations

import argparse

from .config import load_config
from .pipeline import run_analysis
from .report import write_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the analytics pipeline for one dataset")
    parser.add_argument("--config", required=True, help="YAML dataset config")
    parser.add_argument("--out", default="reports", help="Output folder")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    res = run_analysis(cfg)
    path = write_report(res, args.out)
    print(f"{res.n_rows} rows, {len(res.issues)} findings -> {path}")
    if res.model:
        print(f"AUC {res.model.auc:.3f}  Gini {res.model.gini:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
