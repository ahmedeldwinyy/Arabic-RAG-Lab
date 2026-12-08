"""Run the evaluation for every preset and write reports/eval_results.json + tables.

Usage:
    python scripts/run_evaluation.py              # every preset in configs/ablation.json
    python scripts/run_evaluation.py baseline     # one preset by index_name
    python scripts/run_evaluation.py --offline    # the no-download hashing backend too
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from arabic_rag.config import load_config  # noqa: E402
from arabic_rag.evaluate import evaluate, format_table, load_questions  # noqa: E402
from arabic_rag.pipeline import RagPipeline  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="*", help="index_name values to run (default: all)")
    parser.add_argument("--offline", action="store_true", help="also run the hashing-backend preset")
    args = parser.parse_args()

    presets = [ROOT / p for p in json.loads((ROOT / "configs/ablation.json").read_text())["presets"]]
    if args.offline:
        presets.append(ROOT / "configs/offline-hashing.json")

    out_path = ROOT / "reports" / "eval_results.json"
    existing = json.loads(out_path.read_text()) if out_path.exists() else {"results": []}
    done = {row["name"]: row for row in existing["results"]}

    for path in presets:
        cfg = load_config(str(path))
        name = str(cfg["index_name"])
        if args.names and name not in args.names:
            continue
        questions = load_questions(str(ROOT / cfg["eval"]["questions"]))
        pipeline = RagPipeline(cfg, verbose=True)
        pipeline.build()
        outcome = evaluate(pipeline, questions, k_values=tuple(cfg["eval"]["k_values"]))
        done[name] = {"name": name, "config": str(path.relative_to(ROOT)),
                      "aggregate": outcome["aggregate"], "rows": outcome["rows"],
                      "index": pipeline.stats()}
        print(format_table([done[name]]))

    ordered = [done[key] for key in
               [str(load_config(str(p))["index_name"]) for p in presets] if key in done]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"results": ordered, "table": format_table(ordered)},
                                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n" + format_table(ordered))
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
