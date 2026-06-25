"""Command line entry point for the security requirements agent."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .graph import run_security_requirements_agent


def _load_requirements(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as file:
        value = json.load(file)
    if not isinstance(value, list):
        raise ValueError("Input file must contain a JSON array.")
    return [item for item in value if isinstance(item, dict)]


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2)


def _format_evaluation_table(evaluations: list[dict[str, Any]]) -> str:
    rows = [("Req ID", "Judge")]
    rows.extend((str(item.get("requirement_id", "")), str(item.get("judge", ""))) for item in evaluations)
    id_width = max(len(row[0]) for row in rows)
    judge_width = max(len(row[1]) for row in rows)
    lines = [f"{rows[0][0]:<{id_width}}  {rows[0][1]:<{judge_width}}"]
    lines.append(f"{'-' * id_width}  {'-' * judge_width}")
    lines.extend(f"{row[0]:<{id_width}}  {row[1]:<{judge_width}}" for row in rows[1:])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the LangGraph security requirements agent.")
    parser.add_argument("input", type=Path, help="Path to input JSON array.")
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
    args = parser.parse_args()

    result = run_security_requirements_agent(_load_requirements(args.input))

    if args.output:
        _write_json(args.output, result)

    if args.table:
        print(_format_evaluation_table(result.get("evaluations", [])))
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
