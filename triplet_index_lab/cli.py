"""Command line interface: demo, eval, search."""

import argparse
import sys
from pathlib import Path

from . import __version__
from .data import DataError, load_docs, load_queries
from .evaluate import evaluate, format_text
from .report import render
from .retrieval import MODES, TRIPLET_UNITS, Config, Retriever

DEMO = Path(__file__).parent / "demo_data"


def _positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return number


def build_parser():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--triplet-weight", type=float, default=1.0,
                        help="dual: weight of the triplet ranking in RRF (default 1.0)")
    common.add_argument("--rrf-k", type=float, default=60.0, help="RRF constant (default 60)")
    common.add_argument("--triplet-unit", choices=TRIPLET_UNITS, default="triplet",
                        help="dual: index each triplet alone (default) or one bag per doc")
    common.add_argument("--k1", type=float, default=1.5, help="BM25 k1 (default 1.5)")
    common.add_argument("--b", type=float, default=0.75, help="BM25 b (default 0.75)")

    parser = argparse.ArgumentParser(
        prog="triplet-index-lab",
        description="Compare text-only, inlined-triplet and dual-index BM25 retrieval.")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (("demo", "evaluate the bundled synthetic DEMO data"),
                            ("eval", "evaluate your own docs and queries")):
        p = sub.add_parser(name, parents=[common], help=help_text)
        if name == "eval":
            p.add_argument("--docs", required=True, help="documents JSONL")
            p.add_argument("--queries", required=True, help="queries JSONL")
        default_k = 3 if name == "demo" else 5
        p.add_argument("-k", type=_positive, default=default_k,
                       help=f"cutoff for recall@k (default {default_k})")
        p.add_argument("--html", metavar="PATH", help="also write a self-contained HTML report")
    p = sub.add_parser("search", parents=[common], help="run one query and show why docs ranked")
    p.add_argument("query")
    p.add_argument("--docs", required=True, help="documents JSONL")
    p.add_argument("--mode", choices=MODES, default="dual")
    p.add_argument("-k", type=_positive, default=5, help="results to show (default 5)")
    return parser


def _search(args, config):
    docs = load_docs(args.docs)
    texts = {d.id: d.text for d in docs}
    hits = Retriever(docs, args.mode, config).search(args.query)[:args.k]
    if not hits:
        print("no matching documents")
    for rank, hit in enumerate(hits, 1):
        detail = ""
        if args.mode == "dual":
            detail = f"  text rank {hit.text_rank or '-'}, triplet rank {hit.triplet_rank or '-'}"
        print(f"{rank}. {hit.doc_id}  score {hit.score:.4f}{detail}")
        snippet = " ".join(texts[hit.doc_id].split())
        print(f"   {snippet[:117] + '...' if len(snippet) > 120 else snippet}")
        if hit.triplet:
            print(f"   matched triplet: ({' | '.join(hit.triplet)})")


def _write_report(path, page, inputs):
    target = Path(path)
    if target.exists() and any(target.samefile(source) for source in inputs):
        raise DataError("--html would overwrite an input file")
    target.write_text(page, encoding="utf-8")


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        config = Config(args.triplet_weight, args.rrf_k, args.triplet_unit, args.k1, args.b)
        if args.command == "search":
            _search(args, config)
            return 0
        demo = args.command == "demo"
        docs_path = DEMO / "docs.jsonl" if demo else Path(args.docs)
        queries_path = DEMO / "queries.jsonl" if demo else Path(args.queries)
        docs = load_docs(docs_path)
        result = evaluate(docs, load_queries(queries_path, docs), args.k, config)
        if demo:
            print("*** DEMO DATA: synthetic, fictional, hand-written. Not evidence. ***\n")
        print(format_text(result))
        if args.html:
            _write_report(args.html, render(result, demo), (docs_path, queries_path))
            print(f"\nHTML report written to {args.html}")
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0
