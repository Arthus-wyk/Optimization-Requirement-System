"""LangGraph security requirements optimization agent."""

from __future__ import annotations

from typing import Any

__all__ = ["build_graph", "run_security_requirements_agent"]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from .graph import build_graph, run_security_requirements_agent

        exports = {
            "build_graph": build_graph,
            "run_security_requirements_agent": run_security_requirements_agent,
        }
        return exports[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
