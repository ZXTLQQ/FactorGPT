"""Command-line entry points for experiments, data checks and constrained LLM research."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import replace

from .config import DataConfig, load_config
from .data.io import dataframe_fingerprint, load_bars
from .experiment import run_experiment
from .factors import factor_catalog
from .utils import sanitize_json


def _print_json(value: object) -> None:
    print(json.dumps(sanitize_json(value), ensure_ascii=False, indent=2, allow_nan=False))


def _run(args: argparse.Namespace, *, demo: bool = False) -> int:
    config = load_config(args.config)
    if demo:
        config = replace(
            config,
            experiment_id=args.experiment_id or "synthetic_demo",
            data=DataConfig(n_days=args.days, n_symbols=args.symbols, seed=args.seed),
        )
    if args.model:
        config = replace(config, model=replace(config.model, kind=args.model, options={}))
    result = run_experiment(config, output_dir=args.output, overwrite=args.overwrite)
    _print_json(
        {
            "run_dir": str(result.run_dir),
            "synthetic": result.manifest["data"]["synthetic"],
            "confirmation": result.metrics["confirmation"],
        }
    )
    return 0


def _validate(args: argparse.Namespace) -> int:
    bars = load_bars(
        args.bars,
        volume_unit=args.volume_unit,
        amount_unit=args.amount_unit,
        price_adjustment=args.price_adjustment,
        vwap_adjustment=args.vwap_adjustment,
    )
    _print_json(
        {
            "status": "pass",
            "rows": len(bars),
            "symbols": bars["symbol"].nunique(),
            "start": bars["date"].min(),
            "end": bars["date"].max(),
            "sha256": dataframe_fingerprint(bars),
            "units": {"volume": "shares", "amount": "CNY"},
            "price_adjustment": bars.attrs["price_adjustment"],
            "limitations": "schema validation does not prove PIT universe/financial coverage",
        }
    )
    return 0


def _propose(args: argparse.Namespace) -> int:
    from .llm import OpenAICompatibleClient, ProvenanceLogger, ResearchContext, ResearchCopilot

    client = OpenAICompatibleClient(
        base_url=args.base_url,
        model=args.model_name,
        provider=args.provider,
        api_key_env=args.api_key_env,
        provenance=ProvenanceLogger(args.provenance),
    )
    copilot = ResearchCopilot(
        client,
        prompt_version=args.prompt_version,
        knowledge_cutoff=args.knowledge_cutoff,
    )
    context = ResearchContext(
        search_start=args.search_start,
        search_end=args.search_end,
        train_start=args.train_start,
        train_end=args.train_end,
        payload={
            "notes": "Propose a hypothesis only; no evaluation data is available to this client."
        },
    )
    proposal = copilot.propose(context, args.question)
    _print_json(proposal.to_dict())
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="factorgpt", description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    def experiment_command(name: str, help_text: str) -> argparse.ArgumentParser:
        command = subparsers.add_parser(name, help=help_text)
        command.add_argument("--config", default="config.yaml")
        command.add_argument("--output")
        command.add_argument("--model", choices=["ridge", "hist_gradient_boosting", "gru"])
        command.add_argument("--overwrite", action="store_true")
        if name == "demo":
            command.add_argument("--experiment-id")
            command.add_argument("--days", type=int, default=220)
            command.add_argument("--symbols", type=int, default=24)
            command.add_argument("--seed", type=int, default=7)
        return command

    experiment_command("run", "run the configured file or synthetic experiment")
    experiment_command("demo", "run an explicitly synthetic end-to-end demonstration")

    factors = subparsers.add_parser("factors", help="list causal built-in factors")
    factors.set_defaults(
        handler=lambda args: (_print_json(factor_catalog().to_dict("records")), 0)[1]
    )

    validate = subparsers.add_parser("validate-data", help="validate a bars CSV/Parquet contract")
    validate.add_argument("--bars", required=True)
    validate.add_argument("--volume-unit", required=True, help="shares or lots; never inferred")
    validate.add_argument("--amount-unit", required=True, help="CNY or k_CNY; never inferred")
    validate.add_argument(
        "--price-adjustment", required=True, choices=["none", "forward", "backward"]
    )
    validate.add_argument("--vwap-adjustment", default="none")
    validate.set_defaults(handler=_validate)

    propose = subparsers.add_parser("propose", help="request a citation-bearing factor hypothesis")
    propose.add_argument("question")
    propose.add_argument("--base-url", required=True)
    propose.add_argument("--model-name", required=True)
    propose.add_argument("--provider", required=True)
    propose.add_argument("--api-key-env", default="OPENAI_API_KEY")
    propose.add_argument("--knowledge-cutoff", required=True)
    propose.add_argument("--search-start", required=True)
    propose.add_argument("--search-end", required=True)
    propose.add_argument("--train-start", required=True)
    propose.add_argument("--train-end", required=True)
    propose.add_argument("--prompt-version", default="research-v2")
    propose.add_argument("--provenance", default="runs/llm_provenance.jsonl")
    propose.set_defaults(handler=_propose)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command in {"run", "demo"}:
            return _run(args, demo=args.command == "demo")
        return int(args.handler(args))
    except (ValueError, TypeError, KeyError, RuntimeError, FileNotFoundError, ImportError) as exc:
        print(f"factorgpt: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
