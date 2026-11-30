"""``artigo-env report``: cards, paired comparison and figures of evaluation runs (SDD 14 §7)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TextIO

from artigo_env.core.errors import ArtigoEnvError


def add_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser(
        "report",
        help="write cards, a paired comparison and figures for evaluation runs",
        description="Each --run is LABEL=DIR, where DIR holds the summary.json and "
        "episodes.parquet written by 'artigo-env eval'. Nothing is replayed.",
    )
    parser.add_argument("--run", action="append", required=True, metavar="LABEL=DIR")
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    parser.add_argument(
        "--against",
        default=None,
        help="compare every run only against this label (default: all pairs)",
    )
    parser.add_argument("--no-figures", action="store_true", help="skip the matplotlib figures")
    parser.set_defaults(handler=run_report)


def run_report(args: argparse.Namespace, stdin: TextIO, stdout: TextIO) -> int:
    from artigo_env.analysis.report import write_report

    try:
        runs = []
        for item in args.run:
            label, sep, path = item.partition("=")
            if not sep or not label:
                raise ValueError(f"--run expects LABEL=DIR, got {item!r}")
            runs.append((label.strip(), Path(path)))
        pairs = None
        if args.against is not None:
            labels = [label for label, _ in runs]
            if args.against not in labels:
                raise ValueError(f"--against {args.against!r} is not one of {labels}")
            ref = labels.index(args.against)
            pairs = [(i, ref) for i in range(len(runs)) if i != ref]
        result = write_report(runs, args.out, pairs=pairs, figures=not args.no_figures)
        if "comparisons" in result:
            comparison = (Path(args.out) / "comparison.md").read_text(encoding="utf-8")
            stdout.write(comparison)
        stdout.write(f"report written to {args.out}\n")
    except (ArtigoEnvError, ValueError, OSError, ImportError) as error:
        stdout.write(f"error: {error}\n")
        return 2
    return 0
