from __future__ import annotations

import argparse
import os
from pathlib import Path

from .core import DEFAULT_COLLECTION, DEFAULT_LIBRARY_DIR, DEFAULT_RERANKER_MODEL
from .pipeline import (
    ask,
    calibrate_threshold,
    ingest,
    list_divisions,
    list_documents,
    prompt_debug,
    show_settings,
    ward_round,
)


def add_library_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--library", default=DEFAULT_LIBRARY_DIR)
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)


def add_model_access_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--local-models-only",
        action="store_true",
        help="Never download embedding or reranker models; require them in the local cache.",
    )


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Token-safe clinical RAG with calibrated rejection, grounded answers and "
            "division-based ward-round reports"
        )
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest", help="Rebuild the hierarchy transactionally")
    ingest_parser.add_argument("--documents", default="documents")
    add_library_args(ingest_parser)
    add_model_access_args(ingest_parser)
    ingest_parser.add_argument("--embedding-model", default="auto")
    ingest_parser.add_argument("--chunk-size", type=int, default=160, help="Child size in model tokens")
    ingest_parser.add_argument("--overlap", type=int, default=32, help="Child overlap in model tokens")
    ingest_parser.add_argument(
        "--parent-chunk-size", type=int, default=384, help="Parent size in model tokens"
    )
    ingest_parser.add_argument("--parent-overlap", type=int, default=64)
    ingest_parser.add_argument(
        "--document-router-size", type=int, default=192, help="Each router segment size in model tokens"
    )
    ingest_parser.add_argument(
        "--max-child-distance",
        type=float,
        default=None,
        help="Optional uncalibrated initial override; calibrate-threshold is preferred.",
    )
    ingest_parser.add_argument("--reranker-model", default=DEFAULT_RERANKER_MODEL)
    ingest_parser.add_argument("--ocr", choices=("off", "auto", "always"), default="off")
    ingest_parser.add_argument("--ocr-language", default="chi_sim+eng")
    ingest_parser.add_argument("--ocr-dpi", type=int, default=200)
    ingest_parser.add_argument("--ocr-min-chars", type=int, default=40)
    ingest_parser.set_defaults(func=ingest)

    calibration_parser = subparsers.add_parser(
        "calibrate-threshold",
        help="Learn a library/model-specific distance cutoff from labeled JSONL pairs",
    )
    calibration_parser.add_argument("dataset")
    add_library_args(calibration_parser)
    add_model_access_args(calibration_parser)
    calibration_parser.add_argument("--minimum-precision", type=float, default=0.90)
    calibration_parser.set_defaults(func=calibrate_threshold)

    ask_parser = subparsers.add_parser("ask", help="Retrieve, rerank and optionally answer")
    ask_parser.add_argument("question")
    add_library_args(ask_parser)
    add_model_access_args(ask_parser)
    ask_parser.add_argument("--embedding-model", default="auto")
    ask_parser.add_argument("--top-k", type=int, default=3)
    ask_parser.add_argument("--document-top-k", type=int, default=4)
    ask_parser.add_argument("--parent-top-k", type=int, default=12)
    ask_parser.add_argument("--parent-child-k", type=int, default=40)
    ask_parser.add_argument("--fallback-child-k", type=int, default=40)
    ask_parser.add_argument("--max-child-distance", type=float, default=None)
    ask_parser.add_argument("--context-mode", choices=("auto", "child", "parent"), default="auto")
    ask_parser.add_argument(
        "--reranker-model",
        default="auto",
        help="Use auto for the indexed reranker, or none only for debugging.",
    )
    ask_parser.add_argument(
        "--reranker-device", choices=("auto", "cpu", "mps", "cuda"), default="auto"
    )
    ask_parser.add_argument("--require-calibrated-threshold", action="store_true")
    ask_parser.add_argument("--show-hierarchy", action="store_true")
    ask_parser.add_argument("--retrieve-only", action="store_true")
    ask_parser.add_argument(
        "--generator",
        choices=("qwen", "gpt", "claude"),
        default="qwen",
        help="Local Qwen is the privacy-preserving default. External providers are never selected automatically.",
    )
    ask_parser.add_argument("--model", default="gpt-4.1-mini")
    ask_parser.add_argument(
        "--allow-external-generation",
        action="store_true",
        help="Explicitly authorize sending retrieved context to the selected external provider.",
    )
    ask_parser.add_argument(
        "--claude-model",
        default=os.environ.get("ANTHROPIC_MODEL"),
        help="Exact Anthropic model ID; required with --generator claude.",
    )
    ask_parser.add_argument("--claude-max-tokens", type=int, default=1000)
    ask_parser.add_argument(
        "--qwen-model-path",
        default=os.environ.get("QWEN_MODEL_PATH", str(Path.home() / "Desktop" / "qwen")),
    )
    ask_parser.add_argument("--qwen-device", choices=("cpu", "auto", "mps", "cuda"), default="cpu")
    ask_parser.add_argument("--qwen-max-new-tokens", type=int, default=350)
    ask_parser.add_argument("--qwen-max-input-tokens", type=int, default=None)
    ask_parser.add_argument("--grounding-attempts", type=int, default=2)
    ask_parser.set_defaults(func=ask)

    ward_parser = subparsers.add_parser(
        "ward-round",
        help="Generate an evidence-grounded report selected by clinical division code",
    )
    ward_parser.add_argument("--patient-id", required=True)
    ward_parser.add_argument("--encounter-id", required=True)
    ward_parser.add_argument("--division-code", required=True)
    ward_parser.add_argument("--as-of", required=True, help="ISO-8601 report cutoff time")
    ward_parser.add_argument(
        "--report-type",
        choices=(
            "morning_round",
            "evening_round",
            "postoperative_round",
            "icu_round",
            "consultation",
            "diagnostic_summary",
        ),
        default="morning_round",
    )
    ward_parser.add_argument("--local-ward-name", default="")
    ward_parser.add_argument("--language", default="English")
    add_library_args(ward_parser)
    add_model_access_args(ward_parser)
    ward_parser.add_argument("--embedding-model", default="auto")
    ward_parser.add_argument("--document-top-k", type=int, default=4)
    ward_parser.add_argument("--parent-top-k", type=int, default=12)
    ward_parser.add_argument("--parent-child-k", type=int, default=40)
    ward_parser.add_argument("--fallback-child-k", type=int, default=40)
    ward_parser.add_argument("--max-child-distance", type=float, default=None)
    ward_parser.add_argument("--facet-top-k", type=int, default=4)
    ward_parser.add_argument("--sources-per-facet", type=int, default=1)
    ward_parser.add_argument("--max-total-sources", type=int, default=16)
    ward_parser.add_argument("--reranker-model", default="auto")
    ward_parser.add_argument(
        "--reranker-device", choices=("auto", "cpu", "mps", "cuda"), default="auto"
    )
    ward_parser.add_argument("--require-calibrated-threshold", action="store_true")
    ward_parser.add_argument("--retrieve-only", action="store_true")
    ward_parser.add_argument("--emit-prompt-trace", action="store_true")
    ward_parser.add_argument("--generator", choices=("qwen", "gpt", "claude"), default="qwen")
    ward_parser.add_argument("--model", default="gpt-4.1-mini")
    ward_parser.add_argument("--allow-external-generation", action="store_true")
    ward_parser.add_argument(
        "--claude-model",
        default=os.environ.get("ANTHROPIC_MODEL"),
        help="Exact Anthropic model ID; required with --generator claude.",
    )
    ward_parser.add_argument("--claude-max-tokens", type=int, default=1800)
    ward_parser.add_argument(
        "--qwen-model-path",
        default=os.environ.get("QWEN_MODEL_PATH", str(Path.home() / "Desktop" / "qwen")),
    )
    ward_parser.add_argument(
        "--qwen-device", choices=("cpu", "auto", "mps", "cuda"), default="cpu"
    )
    ward_parser.add_argument("--qwen-max-new-tokens", type=int, default=1400)
    ward_parser.add_argument("--qwen-max-input-tokens", type=int, default=None)
    ward_parser.add_argument("--grounding-attempts", type=int, default=2)
    ward_parser.set_defaults(func=ward_round)

    debug_parser = subparsers.add_parser(
        "prompt-debug",
        help="Compile and print a division prompt without loading models or an index",
    )
    debug_parser.add_argument("--patient-id", required=True)
    debug_parser.add_argument("--encounter-id", required=True)
    debug_parser.add_argument("--division-code", required=True)
    debug_parser.add_argument("--as-of", required=True)
    debug_parser.add_argument(
        "--report-type",
        choices=(
            "morning_round",
            "evening_round",
            "postoperative_round",
            "icu_round",
            "consultation",
            "diagnostic_summary",
        ),
        default="morning_round",
    )
    debug_parser.add_argument("--local-ward-name", default="")
    debug_parser.add_argument("--language", default="English")
    debug_parser.add_argument("--evidence-json", default=None)
    debug_parser.set_defaults(func=prompt_debug)

    divisions_parser = subparsers.add_parser(
        "list-divisions", help="List canonical and implemented clinical division profiles"
    )
    divisions_parser.set_defaults(func=list_divisions)

    list_parser = subparsers.add_parser("list-docs", help="List indexed documents")
    add_library_args(list_parser)
    list_parser.set_defaults(func=list_documents)

    settings_parser = subparsers.add_parser("show-settings", help="Show the collection manifest")
    add_library_args(settings_parser)
    settings_parser.set_defaults(func=show_settings)
    return parser


def main() -> None:
    args = make_parser().parse_args()
    try:
        args.func(args)
    except KeyboardInterrupt:
        raise SystemExit("Interrupted.")
    except Exception as error:
        raise SystemExit(f"Error: {error}") from error


if __name__ == "__main__":
    main()
