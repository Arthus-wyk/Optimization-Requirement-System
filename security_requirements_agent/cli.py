"""Command line entry point for the security requirements agent."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .graph import run_security_requirements_agent
from .models import get_chat_model


def _load_requirements(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        value = json.load(file)

    return value


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2)


def _format_evaluation_table(evaluations: list[dict[str, Any]]) -> str:
    rows = [("Req ID", "Reviewer 1", "Reviewer 2", "Agreement", "Final Judge")]
    rows.extend(
        (
            str(item.get("id", item.get("requirement_id", ""))),
            str(item.get("reviewer_1", {}).get("judge", item.get("judge", ""))),
            str(item.get("reviewer_2", {}).get("judge", "")),
            str(item.get("agreement", "")),
            str(item.get("judge", "")),
        )
        for item in evaluations
    )
    widths = [max(len(row[index]) for row in rows) for index in range(len(rows[0]))]
    lines = [
        "  ".join(f"{cell:<{widths[index]}}" for index, cell in enumerate(rows[0])),
        "  ".join("-" * width for width in widths),
    ]
    lines.extend(
        "  ".join(f"{cell:<{widths[index]}}" for index, cell in enumerate(row))
        for row in rows[1:]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the LangGraph security requirements agent.")
    parser.add_argument("input", type=Path, help="Path to input JSON array.")
    parser.add_argument(
        "--provider",
        choices=("ollama", "ollama_cloud", "ollama-cloud", "openai", "openrouter", "gemini"),
        help="Provider for the main analysis/refinement model.",
    )
    parser.add_argument(
        "--model",
        help="Model name for the main analysis/refinement model.",
    )
    parser.add_argument(
        "--base-url",
        help="Optional OpenAI-compatible or Ollama base URL for the main model.",
    )
    parser.add_argument(
        "--api-key",
        help="Optional API key for the main model.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Optional path for the full workflow JSON output.",
    )
    parser.add_argument(
        "--table",
        action="store_true",
        help="Print only the evaluation table instead of the full JSON result.",
    )
    parser.add_argument(
        "--evaluator-1-provider",
        choices=("ollama", "ollama_cloud", "ollama-cloud", "openai", "openrouter", "gemini"),
        help="Provider for the first independent evaluation reviewer.",
    )
    parser.add_argument(
        "--evaluator-1-model",
        help="Model name for the first independent evaluation reviewer.",
    )
    parser.add_argument(
        "--evaluator-1-base-url",
        help="Optional OpenAI-compatible or Ollama base URL for the first reviewer.",
    )
    parser.add_argument(
        "--evaluator-1-api-key",
        help="Optional API key for the first reviewer.",
    )
    parser.add_argument(
        "--evaluator-2-provider",
        choices=("ollama", "ollama_cloud", "ollama-cloud", "openai", "openrouter", "gemini"),
        help="Provider for the second independent evaluation reviewer.",
    )
    parser.add_argument(
        "--evaluator-2-model",
        help="Model name for the second independent evaluation reviewer.",
    )
    parser.add_argument(
        "--evaluator-2-base-url",
        help="Optional OpenAI-compatible or Ollama base URL for the second reviewer.",
    )
    parser.add_argument(
        "--evaluator-2-api-key",
        help="Optional API key for the second reviewer.",
    )
    args = parser.parse_args()
    requirements = _load_requirements(args.input)
    llm = (
        get_chat_model(
            provider=args.provider,
            model=args.model,
            base_url=args.base_url,
            api_key=args.api_key,
        )
        if any((args.provider, args.model, args.base_url, args.api_key))
        else None
    )

    evaluator_1_llm = (
        get_chat_model(
            provider=args.evaluator_1_provider,
            model=args.evaluator_1_model,
            base_url=args.evaluator_1_base_url,
            api_key=args.evaluator_1_api_key,
            env_prefix="EVALUATOR_1",
        )
        if any(
            (
                args.evaluator_1_provider,
                args.evaluator_1_model,
                args.evaluator_1_base_url,
                args.evaluator_1_api_key,
            )
        )
        else None
    )
    evaluator_2_llm = (
        get_chat_model(
            provider=args.evaluator_2_provider,
            model=args.evaluator_2_model,
            base_url=args.evaluator_2_base_url,
            api_key=args.evaluator_2_api_key,
            env_prefix="EVALUATOR_2",
        )
        if any(
            (
                args.evaluator_2_provider,
                args.evaluator_2_model,
                args.evaluator_2_base_url,
                args.evaluator_2_api_key,
            )
        )
        else None
    )
    evaluator_1_label = args.evaluator_1_model if evaluator_1_llm is not None else None
    evaluator_2_label = args.evaluator_2_model if evaluator_2_llm is not None else None

    result = run_security_requirements_agent(
        requirements,
        llm=llm,
        evaluator_1_llm=evaluator_1_llm,
        evaluator_2_llm=evaluator_2_llm,
        evaluator_1_label=evaluator_1_label,
        evaluator_2_label=evaluator_2_label,
    )

    if args.output:
        _write_json(args.output, result)

    if args.table:
        print(_format_evaluation_table(result.get("evaluations", [])))
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
