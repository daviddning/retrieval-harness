"""Eyeball CLI for the two baselines.

    python -m retrieval_harness.retrieval bm25 "which flag makes kubectl apply do a dry run" -k 5
    python -m retrieval_harness.retrieval dense "which flag makes kubectl apply do a dry run" -k 5
    python -m retrieval_harness.retrieval dense --build
"""

from __future__ import annotations

import argparse

from ..corpus import load_chunks


def _print_hits(system: str, query: str, hits, by_id: dict, k: int) -> None:
    print(f"\n=== {system} | {query!r} | top {k}")
    for rank, hit in enumerate(hits, 1):
        c = by_id.get(hit.chunk_id, {})
        head = c.get("heading", "") or ""
        title = c.get("title", "")
        print(f"{rank:>2}. {hit.score:7.3f}  {hit.chunk_id}   [{title}] {head}")
        snippet = " ".join(c.get("text", "").split())[:220]
        print(f"        {snippet}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m retrieval_harness.retrieval")
    sub = parser.add_subparsers(dest="system", required=True)

    p = sub.add_parser("bm25", help="keyword baseline")
    p.add_argument("query")
    p.add_argument("-k", type=int, default=5)

    p = sub.add_parser("dense", help="embedding baseline")
    p.add_argument("query", nargs="?")
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--build", action="store_true", help="build/refresh the dense index")

    args = parser.parse_args(argv)
    chunks = load_chunks()
    by_id = {c["id"]: c for c in chunks}

    if args.system == "bm25":
        from .bm25 import BM25Index

        hits = BM25Index(chunks).search(args.query, args.k)
        _print_hits("bm25", args.query, hits, by_id, args.k)
        return 0

    from . import dense

    if args.build:
        path = dense.build_dense_index(chunks)
        print(f"wrote {path}")
        if not args.query:
            return 0
    hits = dense.DenseIndex(chunks).search(args.query, args.k)
    _print_hits("dense", args.query, hits, by_id, args.k)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
