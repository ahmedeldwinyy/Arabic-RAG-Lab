"""Command line interface: ingest, search, ask, eval, ablate."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

from .config import load_config
from .evaluate import ablate, evaluate, format_table, load_questions, validate_questions
from .pipeline import RagPipeline
from .text import snippet


def _parse_overrides(pairs: List[str]) -> Dict[str, Any]:
    overrides: Dict[str, Any] = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise SystemExit(f"--set expects key=value, got {pair!r}")
        key, value = pair.split("=", 1)
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            parsed = value
        overrides[key.strip()] = parsed
    return overrides


def _pipeline(args: argparse.Namespace) -> RagPipeline:
    cfg = load_config(getattr(args, "config", None), _parse_overrides(getattr(args, "set", [])))
    return RagPipeline(cfg, verbose=True)


def cmd_ingest(args: argparse.Namespace) -> int:
    pipeline = _pipeline(args)
    meta = pipeline.build(force=args.force)
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    pipeline = _pipeline(args)
    pipeline.build()
    results = pipeline.search(args.query, k=args.k)
    if args.json:
        print(json.dumps([r.to_dict() for r in results], ensure_ascii=False, indent=2))
        return 0
    for r in results:
        print(f"[{r.rank}] {r.chunk.doc_title}  ({r.chunk.chunk_id})")
        print(f"    score={r.score:.3f} dense={r.dense:.3f} bm25={r.lexical:.3f}")
        print(f"    {snippet(r.chunk.text, 220)}")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    pipeline = _pipeline(args)
    pipeline.build()
    answer = pipeline.ask(args.query, k=args.k)
    if args.json:
        print(json.dumps({
            "question": answer.question, "answer": answer.text, "mode": answer.mode,
            "model": answer.model, "citations": answer.citations,
            "contexts": [r.to_dict() for r in answer.contexts],
            "latency_ms": answer.latency_ms}, ensure_ascii=False, indent=2))
        return 0
    print(f"Q: {answer.question}")
    print(f"A: {answer.text}")
    print(f"\nmode={answer.mode} model={answer.model} latency={answer.latency_ms:.0f} ms")
    print("sources:")
    for r in answer.contexts:
        marker = "*" if r.chunk.chunk_id in answer.citations else " "
        print(f" {marker}[{r.rank}] {r.chunk.doc_title} :: {snippet(r.chunk.text, 140)}")
    if args.show_context:
        for r in answer.contexts:
            print(f"\n--- [{r.rank}] {r.chunk.chunk_id} ---\n{r.chunk.text}")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    pipeline = _pipeline(args)
    pipeline.build()
    questions = load_questions(str(pipeline.cfg["eval"]["questions"]))  # type: ignore[index]
    problems = validate_questions(questions, [c.doc_id for c in pipeline.chunks],
                                  pipeline.document_texts(),
                                  str(pipeline.cfg.get("normalization", "full")))
    if problems:
        print("question set problems:", *problems, sep="\n  ")
        if args.strict:
            return 1
    outcome = evaluate(pipeline, questions,
                       k_values=tuple(pipeline.cfg["eval"]["k_values"]))  # type: ignore[index]
    table = format_table([{"name": pipeline.cfg["index_name"], "aggregate": outcome["aggregate"]}])
    print(table)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(outcome, ensure_ascii=False, indent=2) + "\n",
                                  encoding="utf-8")
        print(f"\nwrote {args.out}")
    return 0


def cmd_ablate(args: argparse.Namespace) -> int:
    presets = json.loads(Path(args.presets).read_text(encoding="utf-8"))["presets"]
    cfg = load_config(getattr(args, "config", None))
    questions_path = str(cfg["eval"]["questions"])  # type: ignore[index]
    outcome = ablate([Path(p) for p in presets], questions_path,
                     artifacts_dir=str(cfg["artifacts_dir"]),
                     k_values=tuple(cfg["eval"]["k_values"]))  # type: ignore[index]
    print(outcome["table"])
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(outcome, ensure_ascii=False, indent=2) + "\n",
                                  encoding="utf-8")
        print(f"\nwrote {args.out}")
    return 0


def cmd_questions(args: argparse.Namespace) -> int:
    pipeline = _pipeline(args)
    pipeline.build()
    questions = load_questions(str(pipeline.cfg["eval"]["questions"]))  # type: ignore[index]
    problems = validate_questions(questions, [c.doc_id for c in pipeline.chunks],
                                  pipeline.document_texts(),
                                  str(pipeline.cfg.get("normalization", "full")))
    print(f"{len(questions)} questions, {len({q['gold_doc'] for q in questions})} distinct gold documents")
    if problems:
        print("problems:", *problems, sep="\n  ")
        return 1
    print("all questions validate against the corpus")
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    pipeline = _pipeline(args)
    meta = pipeline.build()
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="arabic-rag", description=__doc__)
    parser.add_argument("--config", default=None, help="path to a config JSON file")
    sub = parser.add_subparsers(dest="command", required=True)
    # --config is accepted before or after the subcommand; SUPPRESS keeps the
    # subparser from clobbering a value given at the top level.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default=argparse.SUPPRESS, help=argparse.SUPPRESS)

    ingest = sub.add_parser("ingest", parents=[common], help="build the index from the corpus")
    ingest.add_argument("--force", action="store_true")
    ingest.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ingest.set_defaults(func=cmd_ingest)

    search = sub.add_parser("search", parents=[common], help="retrieve chunks for a query")
    search.add_argument("query")
    search.add_argument("-k", type=int, default=5)
    search.add_argument("--json", action="store_true")
    search.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    search.set_defaults(func=cmd_search)

    ask = sub.add_parser("ask", parents=[common], help="answer a question from the corpus")
    ask.add_argument("query")
    ask.add_argument("-k", type=int, default=5)
    ask.add_argument("--json", action="store_true")
    ask.add_argument("--show-context", action="store_true")
    ask.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ask.set_defaults(func=cmd_ask)

    ev = sub.add_parser("eval", parents=[common], help="evaluate one config on the committed question set")
    ev.add_argument("--out", default=None)
    ev.add_argument("--strict", action="store_true")
    ev.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ev.set_defaults(func=cmd_eval)

    ab = sub.add_parser("ablate", parents=[common], help="run the ablation presets and print one table")
    ab.add_argument("--presets", default="configs/ablation.json")
    ab.add_argument("--out", default=None)
    ab.set_defaults(func=cmd_ablate)

    qs = sub.add_parser("questions", parents=[common], help="validate the committed question set")
    qs.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    qs.set_defaults(func=cmd_questions)

    info = sub.add_parser("info", parents=[common], help="show index metadata")
    info.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    info.set_defaults(func=cmd_info)
    return parser


def main(argv: List[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
