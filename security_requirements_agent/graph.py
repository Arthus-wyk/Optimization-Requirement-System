"""LangGraph workflow for security requirement analysis and optimization."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph

from .json_utils import ensure_json_array, ensure_json_object, extract_json
from .models import get_chat_model
from .prompts import (
    EVALUATION_SYSTEM_PROMPT,
    OPTIMIZE_REQUIREMENT_SYSTEM_PROMPT,
    SECURITY_ANALYSIS_SYSTEM_PROMPT,
    THREAT_MODELING_SYSTEM_PROMPT,
)


class SecurityRequirementsState(TypedDict, total=False):
    """Shared state passed between LangGraph nodes."""

    requirements: list[dict[str, Any]]
    findings: list[dict[str, Any]]
    threat_models: list[dict[str, Any]]
    optimized_requirements: list[dict[str, Any]]
    evaluations: list[dict[str, Any]]


SECURITY_ANALYSIS_BATCH_SIZE = 20

SECURITY_ANALYSIS_RESPONSE_SCHEMA: dict[str, Any] = {
    "title": "SecurityAnalysisResponse",
    "description": "Security findings for vulnerable software requirements.",
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "findings": {
            "type": "array",
            "description": "Only requirements with detected security vulnerabilities.",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "requirement_id": {
                        "type": "string",
                        "description": "The original requirement_id, preserved as a string.",
                    },
                    "requirement": {
                        "type": "string",
                        "description": "The original requirement text.",
                    },
                    "vulnerability_exists": {
                        "type": "boolean",
                        "enum": [True],
                    },
                    "vulnerability_type": {"type": "string"},
                    "owasp_category": {"type": "string"},
                    "stride_category": {"type": "string"},
                    "severity": {
                        "type": "string",
                        "enum": ["Low", "Medium", "High", "N/A"],
                    },
                    "explanation": {"type": "string"},
                    "missing_security_control": {"type": "string"},
                    "recommendation": {"type": "string"},
                },
                "required": [
                    "requirement_id",
                    "requirement",
                    "vulnerability_exists",
                    "vulnerability_type",
                    "owasp_category",
                    "stride_category",
                    "severity",
                    "explanation",
                    "missing_security_control",
                    "recommendation",
                ],
            },
        }
    },
    "required": ["findings"],
}

OPTIMIZE_REQUIREMENT_RESPONSE_SCHEMA: dict[str, Any] = {
    "title": "OptimizedRequirementResponse",
    "description": "One optimized security requirement.",
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "requirement_id": {
            "type": "string",
            "description": "The original requirement_id, preserved as a string.",
        },
        "original_requirement": {"type": "string"},
        "optimized_requirement": {"type": "string"},
        "addressed_vulnerability_type": {"type": "string"},
        "security_controls_added": {
            "type": "array",
            "items": {"type": "string"},
        },
        "rationale": {"type": "string"},
    },
    "required": [
        "requirement_id",
        "original_requirement",
        "optimized_requirement",
        "addressed_vulnerability_type",
        "security_controls_added",
        "rationale",
    ],
}

THREAT_MODELING_RESPONSE_SCHEMA: dict[str, Any] = {
    "title": "ThreatModelingResponse",
    "description": "Threat reasoning results for detected requirement weaknesses.",
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "threat_models": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "requirement_id": {
                        "type": "string",
                        "description": "The original requirement_id, preserved as a string.",
                    },
                    "requirement": {"type": "string"},
                    "threat_scenario": {"type": "string"},
                    "potential_impact": {"type": "string"},
                    "affected_security_property": {"type": "string"},
                    "stride_category": {"type": "string"},
                    "risk_level": {
                        "type": "string",
                        "enum": ["Low", "Medium", "High"],
                    },
                },
                "required": [
                    "requirement_id",
                    "requirement",
                    "threat_scenario",
                    "potential_impact",
                    "affected_security_property",
                    "stride_category",
                    "risk_level",
                ],
            },
        }
    },
    "required": ["threat_models"],
}

EVALUATION_RESPONSE_SCHEMA: dict[str, Any] = {
    "title": "EvaluationResponse",
    "description": "Evaluation results for optimized security requirements.",
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "evaluations": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "requirement_id": {
                        "type": "string",
                        "description": "The original requirement_id, preserved as a string.",
                    },
                    "judge": {
                        "type": "string",
                        "enum": ["Resolved", "Not Resolved"],
                    },
                    "explanation": {"type": "string"},
                    "remaining_issues": {"type": "string"},
                },
                "required": [
                    "requirement_id",
                    "judge",
                    "explanation",
                    "remaining_issues",
                ],
            },
        }
    },
    "required": ["evaluations"],
}


def _json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2)


def _invoke_json(llm: BaseChatModel, system_prompt: str, payload: Any) -> Any:
    response = llm.invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=_json_dumps(payload)),
        ]
    )
    return extract_json(str(response.content))


def _coerce_structured_response(response: Any) -> Any:
    if isinstance(response, (dict, list)):
        return response
    if hasattr(response, "model_dump"):
        return response.model_dump()
    if hasattr(response, "dict"):
        return response.dict()
    content = getattr(response, "content", response)
    return extract_json(str(content))


def _invoke_json_schema(
    llm: BaseChatModel,
    system_prompt: str,
    payload: Any,
    schema: dict[str, Any],
) -> Any:
    """Invoke the model with a strict json_schema text format when supported."""
    structured_llm = None
    structured_output_attempts = (
        {"schema": schema, "method": "json_schema", "strict": True},
        {"schema": schema, "method": "json_schema"},
        {"schema": schema},
    )

    for kwargs in structured_output_attempts:
        try:
            structured_llm = llm.with_structured_output(**kwargs)
            break
        except (NotImplementedError, TypeError, ValueError):
            continue

    if structured_llm is None:
        return _invoke_json(llm, system_prompt, payload)

    response = structured_llm.invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=_json_dumps(payload)),
        ]
    )
    return _coerce_structured_response(response)


def _batched(items: list[dict[str, Any]], batch_size: int) -> Iterator[list[dict[str, Any]]]:
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def _requirement_text_by_id(requirements: list[dict[str, Any]]) -> dict[str, str]:
    return {str(item.get("requirement_id")): str(item.get("text", "")) for item in requirements}


def _requirement_id_by_id(requirements: list[dict[str, Any]]) -> dict[str, Any]:
    return {str(item.get("requirement_id")): item.get("requirement_id") for item in requirements}


def _sanitize_findings(
    findings: list[dict[str, Any]],
    requirements: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Keep only real vulnerable findings that can be tied back to input rows."""
    requirement_text = _requirement_text_by_id(requirements)
    requirement_id = _requirement_id_by_id(requirements)
    sanitized: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for finding in findings:
        item_id = str(finding.get("requirement_id", "")).strip()
        if not item_id or item_id not in requirement_text or item_id in seen_ids:
            continue
        if finding.get("vulnerability_exists") is not True:
            continue

        original_requirement = str(finding.get("requirement") or requirement_text[item_id]).strip()
        if not original_requirement:
            continue

        clean_finding = dict(finding)
        clean_finding["requirement_id"] = requirement_id[item_id]
        clean_finding["requirement"] = original_requirement
        clean_finding["vulnerability_exists"] = True
        sanitized.append(clean_finding)
        seen_ids.add(item_id)

    return sanitized


def _sanitize_threat_models(
    threat_models: list[dict[str, Any]],
    findings: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Keep threat reasoning aligned with validated findings."""
    finding_by_id = {str(item.get("requirement_id")): item for item in findings}
    sanitized: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for threat_model in threat_models:
        item_id = str(threat_model.get("requirement_id", "")).strip()
        finding = finding_by_id.get(item_id)
        if not item_id or finding is None or item_id in seen_ids:
            continue

        clean_threat_model = dict(threat_model)
        clean_threat_model["requirement_id"] = finding.get("requirement_id")
        clean_threat_model["requirement"] = finding.get("requirement", "")
        sanitized.append(clean_threat_model)
        seen_ids.add(item_id)

    return sanitized


def security_analysis_node(llm: BaseChatModel):
    """Create the security analysis node."""

    def node(state: SecurityRequirementsState) -> SecurityRequirementsState:
        requirements = state.get("requirements", [])
        findings: list[dict[str, Any]] = []

        for batch_index, requirements_batch in enumerate(
            _batched(requirements, SECURITY_ANALYSIS_BATCH_SIZE),
            start=1,
        ):
            try:
                batch_findings = ensure_json_array(
                    _invoke_json_schema(
                        llm,
                        SECURITY_ANALYSIS_SYSTEM_PROMPT,
                        requirements_batch,
                        SECURITY_ANALYSIS_RESPONSE_SCHEMA,
                    )
                )
            except ValueError as exc:
                raise ValueError(
                    "security_analysis returned invalid JSON array "
                    f"for batch {batch_index}: {exc}"
                ) from exc

            findings.extend(batch_findings)

        return {"findings": _sanitize_findings(findings, requirements)}

    return node


def threat_modeling_node(llm: BaseChatModel):
    """Create the threat modeling node."""

    def node(state: SecurityRequirementsState) -> SecurityRequirementsState:
        findings = state.get("findings", [])
        if not findings:
            return {"threat_models": []}

        try:
            threat_models = ensure_json_array(
                _invoke_json_schema(
                    llm,
                    THREAT_MODELING_SYSTEM_PROMPT,
                    findings,
                    THREAT_MODELING_RESPONSE_SCHEMA,
                )
            )
        except ValueError as exc:
            raise ValueError(f"threat_modeling returned invalid JSON array: {exc}") from exc

        return {"threat_models": _sanitize_threat_models(threat_models, findings)}

    return node


def optimize_requirements_node(llm: BaseChatModel):
    """Create the optimization node.

    The node loops over the array returned by the analysis node and optimizes one
    vulnerable requirement per model call.
    """

    def node(state: SecurityRequirementsState) -> SecurityRequirementsState:
        requirements = state.get("requirements", [])
        requirement_text = _requirement_text_by_id(requirements)
        threat_model_by_id = {
            str(item.get("requirement_id")): item
            for item in state.get("threat_models", [])
        }
        optimized: list[dict[str, Any]] = []

        for finding in state.get("findings", []):
            requirement_id = str(finding.get("requirement_id", ""))
            original_requirement = (
                str(finding.get("requirement") or requirement_text.get(requirement_id, "")).strip()
            )
            if not requirement_id or not original_requirement:
                continue

            threat_model = threat_model_by_id.get(requirement_id, {})
            payload = {
                "requirement_id": finding.get("requirement_id"),
                "original_requirement": original_requirement,
                "vulnerability_type": finding.get("vulnerability_type", ""),
                "severity": finding.get("severity", ""),
                "explanation": finding.get("explanation", ""),
                "missing_security_control": finding.get("missing_security_control", ""),
                "recommendation": finding.get("recommendation", ""),
                "threat_scenario": threat_model.get("threat_scenario", ""),
                "potential_impact": threat_model.get("potential_impact", ""),
                "affected_security_property": threat_model.get("affected_security_property", ""),
            }
            optimized_item = ensure_json_object(
                _invoke_json_schema(
                    llm,
                    OPTIMIZE_REQUIREMENT_SYSTEM_PROMPT,
                    payload,
                    OPTIMIZE_REQUIREMENT_RESPONSE_SCHEMA,
                )
            )
            optimized_item["requirement_id"] = finding.get("requirement_id")
            optimized_item["original_requirement"] = original_requirement
            optimized.append(optimized_item)

        return {"optimized_requirements": optimized}

    return node


def evaluation_node(llm: BaseChatModel):
    """Create the evaluation node."""

    def node(state: SecurityRequirementsState) -> SecurityRequirementsState:
        optimized_by_id = {
            str(item.get("requirement_id")): item
            for item in state.get("optimized_requirements", [])
        }
        threat_model_by_id = {
            str(item.get("requirement_id")): item
            for item in state.get("threat_models", [])
        }
        evaluation_payload: list[dict[str, Any]] = []

        for finding in state.get("findings", []):
            requirement_id = str(finding.get("requirement_id", ""))
            optimized = optimized_by_id.get(requirement_id, {})
            threat_model = threat_model_by_id.get(requirement_id, {})
            evaluation_payload.append(
                {
                    "requirement_id": finding.get("requirement_id"),
                    "original_requirement": optimized.get("original_requirement")
                    or finding.get("requirement", ""),
                    "optimized_requirement": optimized.get("optimized_requirement", ""),
                    "vulnerability_type": finding.get("vulnerability_type", ""),
                    "missing_security_control": finding.get("missing_security_control", ""),
                    "recommendation": finding.get("recommendation", ""),
                    "threat_scenario": threat_model.get("threat_scenario", ""),
                    "potential_impact": threat_model.get("potential_impact", ""),
                }
            )

        try:
            evaluations = ensure_json_array(
                _invoke_json_schema(
                    llm,
                    EVALUATION_SYSTEM_PROMPT,
                    evaluation_payload,
                    EVALUATION_RESPONSE_SCHEMA,
                )
            )
        except ValueError as exc:
            raise ValueError(f"evaluation returned invalid JSON array: {exc}") from exc
        return {"evaluations": evaluations}

    return node


def build_graph(llm: BaseChatModel | None = None):
    """Build and compile the LangGraph workflow."""
    model = llm or get_chat_model()
    graph = StateGraph(SecurityRequirementsState)

    graph.add_node("security_analyzer_agent", security_analysis_node(model))
    graph.add_node("threat_modeling_agent", threat_modeling_node(model))
    graph.add_node("requirement_refinement_agent", optimize_requirements_node(model))
    graph.add_node("security_evaluator_agent", evaluation_node(model))

    graph.set_entry_point("security_analyzer_agent")
    graph.add_edge("security_analyzer_agent", "threat_modeling_agent")
    graph.add_edge("threat_modeling_agent", "requirement_refinement_agent")
    graph.add_edge("requirement_refinement_agent", "security_evaluator_agent")
    graph.add_edge("security_evaluator_agent", END)

    return graph.compile()


def run_security_requirements_agent(
    requirements: list[dict[str, Any]],
    llm: BaseChatModel | None = None,
) -> SecurityRequirementsState:
    """Run the complete graph and return findings, optimized requirements, and evaluations."""
    app = build_graph(llm=llm)
    return app.invoke({"requirements": requirements})
