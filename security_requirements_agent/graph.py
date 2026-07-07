"""LangGraph workflow for security requirement analysis and optimization."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph

from RAG.config import CONFIG
from RAG.retriever import Retriever

from .json_utils import ensure_json_array, ensure_json_object, extract_json
from .models import ChatModel, get_chat_model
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
    evaluation_summary: dict[str, Any]
    quantitative_metrics: dict[str, Any]
    baseline_comparison: dict[str, Any] | None


SECURITY_ANALYSIS_RESPONSE_SCHEMA: dict[str, Any] = {
    "title": "SecurityAnalysisResponse",
    "description": "CWE-based security analysis for one software requirement.",
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "verdict": {
            "type": "string",
            "enum": ["vulnerable", "not_vulnerable", "uncertain"],
        },
        "cwe_ids": {
            "type": "array",
            "items": {"type": "string"},
        },
        "requirement": {
            "type": "string",
        },
        "reason": {
            "type": "string",
        },
        "confidence": {
            "type": "string",
            "enum": ["high", "medium", "low"],
        },
    },
    "required": ["requirement", "verdict", "cwe_ids", "reason", "confidence"],
}

OPTIMIZE_REQUIREMENT_RESPONSE_SCHEMA: dict[str, Any] = {
    "title": "OptimizedRequirementResponse",
    "description": "One optimized security requirement.",
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "optimized_requirement": {"type": "string"},
        "addressed_vulnerability_type": {"type": "string"},
        "security_controls_added": {
            "type": "array",
            "items": {"type": "string"},
        },
        "rationale": {"type": "string"},
    },
    "required": [
        "optimized_requirement",
        "addressed_vulnerability_type",
        "security_controls_added",
        "rationale",
    ],
}

THREAT_MODELING_RESPONSE_SCHEMA: dict[str, Any] = {
    "title": "ThreatModelingResponse",
    "description": "Threat reasoning result for a detected requirement weakness.",
    "type": "object",
    "additionalProperties": False,
    "properties": {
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
        "threat_scenario",
        "potential_impact",
        "affected_security_property",
        "stride_category",
        "risk_level",
    ],
}

EVALUATION_RESPONSE_SCHEMA: dict[str, Any] = {
    "title": "EvaluationResponse",
    "description": "Evaluation result for one optimized security requirement.",
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "judge": {
            "type": "string",
            "enum": ["Resolved", "Not Resolved"],
        },
        "explanation": {"type": "string"},
        "remaining_issues": {"type": "string"},
    },
    "required": [
        "judge",
        "explanation",
        "remaining_issues",
    ],
}

EVALUATION_ITEM_KEYS = (
    "judge",
    "explanation",
    "remaining_issues",
)

CWE_ID_RE = re.compile(r"\bCWE-\d+\b", re.IGNORECASE)

SECURITY_ANALYSIS_EXPLANATION_PROMPT = """You are a security requirements analysis agent.

The RAG retriever has selected candidate CWE IDs because their retrieval scores
met the configured threshold. Treat these CWE IDs as candidates, not as a final
security finding.

Your task is to validate whether the requirement itself contains a direct,
requirement-level security weakness that matches one or more candidate CWE IDs.
Use only the retrieved CWE context.

Return a JSON object matching the schema. Use:
- verdict: "vulnerable" only when the CWE directly applies to the requirement
- verdict: "not_vulnerable" when the candidate CWE is only conceptually related,
  indirect, analogous, or based on missing assumptions
- verdict: "uncertain" when the requirement or context is insufficient
- cwe_ids: only the directly applicable candidate CWE IDs; use [] when no
  candidate directly applies
- reason: concise explanation for the decision
- confidence: high, medium, or low based on how directly the requirement maps to
  the retrieved CWE context

Do not classify a requirement as vulnerable because of broad concepts such as
safety, freshness, maintenance timing, reliability, or data integrity unless the
requirement explicitly describes a security control failure matching the CWE.
Reject explanations that rely on analogies such as "parallels", "could be",
"if associated credentials", "indirect", or "broader concept".

Do not output markdown. Do not invent CWE IDs, CWE names, attack scenarios, or
mitigation advice outside the provided context.
"""


def _json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2)


def _schema_prompt(system_prompt: str, schema: dict[str, Any]) -> str:
    return (
        f"{system_prompt}\n\n"
        "You must follow this JSON Schema exactly. Do not include any fields "
        "that are not declared in the schema. Do not rename fields. Do not "
        "wrap the JSON in markdown.\n\n"
        f"JSON Schema:\n{_json_dumps(schema)}"
    )


def _invoke_json(
    llm: ChatModel,
    system_prompt: str,
    payload: Any,
    schema: dict[str, Any] | None = None,
) -> Any:
    prompt = _schema_prompt(system_prompt, schema) if schema else system_prompt
    response = llm.invoke(
        [
            SystemMessage(content=prompt),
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
    llm: ChatModel,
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
        return _invoke_json(llm, system_prompt, payload, schema=schema)

    response = structured_llm.invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=_json_dumps(payload)),
        ]
    )
    return _coerce_structured_response(response)


def _item_id(item: dict[str, Any]) -> Any:
    if "id" in item:
        return item.get("id")
    return item.get("requirement_id")


def _item_content(item: dict[str, Any]) -> str:
    for key in ("content", "text", "original_requirement", "requirement"):
        value = item.get(key)
        if value is not None:
            return str(value)
    return ""


def _content_by_id(items: list[dict[str, Any]]) -> dict[str, str]:
    lookup: dict[str, str] = {}
    for item in items:
        item_id = _item_id(item)
        if item_id is None:
            continue
        lookup[str(item_id)] = _item_content(item)
    return lookup


def _model_label(llm: ChatModel, fallback: str) -> str:
    for attr in ("model_name", "model", "model_id"):
        value = getattr(llm, attr, None)
        if value:
            return str(value)
    return fallback


def _normalize_judge(value: Any) -> str:
    normalized = str(value or "").strip().lower().replace("_", " ")
    if normalized == "resolved":
        return "Resolved"
    if normalized in {"not resolved", "unresolved"}:
        return "Not Resolved"
    return "Not Resolved"


def _normalize_requirement_text(item: dict[str, Any]) -> str:
    return _item_content(item).strip()


def _build_security_analysis_payload(
    requirement: dict[str, Any],
    cwe_context: str = "",
) -> dict[str, Any]:
    requirement_text = _normalize_requirement_text(requirement)
    payload = dict(requirement)
    payload["requirement"] = requirement_text
    payload["cwe_context"] = cwe_context
    payload["content"] = requirement_text
    payload.setdefault("original_requirement", requirement_text)
    payload.setdefault("text", requirement_text)
    payload.setdefault("parsed_elements", requirement.get("parsed_elements", {}))
    return payload


def _format_cwe_context(search_results: list[tuple[Any, float]]) -> str:
    context_parts: list[str] = []
    for index, (chunk, score) in enumerate(search_results, start=1):
        metadata = getattr(chunk, "metadata", {})
        source = metadata.get("source_relative_path") or getattr(chunk, "source", "")
        title = getattr(chunk, "title", "") or metadata.get("title", "")
        text = str(getattr(chunk, "text", "")).strip()
        context_parts.append(
            "\n".join(
                (
                    f"[{index}] source: {source}",
                    f"title: {title}",
                    f"score: {score:.6f}",
                    text,
                )
            )
        )
    return "\n\n".join(context_parts)


def _extract_cwe_ids_from_rag_chunk(chunk: Any) -> list[str]:
    metadata = getattr(chunk, "metadata", {})
    candidates = [
        metadata.get("cwe_id", ""),
        metadata.get("id", ""),
        metadata.get("title", ""),
        metadata.get("source_relative_path", ""),
        getattr(chunk, "title", ""),
        getattr(chunk, "source", ""),
        getattr(chunk, "text", ""),
    ]
    cwe_ids: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        for match in CWE_ID_RE.findall(str(candidate)):
            cwe_id = match.upper()
            if cwe_id not in seen:
                cwe_ids.append(cwe_id)
                seen.add(cwe_id)
    return cwe_ids


def _rag_results_to_cwe_matches(
    search_results: list[tuple[Any, float]],
    score_threshold: float,
    vector_score_threshold: float,
    min_relative_score: float,
    max_matches: int,
) -> list[dict[str, Any]]:
    matches: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    top_score = max((score for _chunk, score in search_results), default=0.0)

    for rank, (chunk, score) in enumerate(search_results, start=1):
        if score < score_threshold:
            continue
        if top_score > 0 and score / top_score < min_relative_score:
            continue

        metadata = getattr(chunk, "metadata", {})
        vector_score = metadata.get("rag_vector_score")
        if vector_score is not None and float(vector_score) < vector_score_threshold:
            continue

        source = metadata.get("source_relative_path") or getattr(chunk, "source", "")
        title = getattr(chunk, "title", "") or metadata.get("title", "")
        for cwe_id in _extract_cwe_ids_from_rag_chunk(chunk):
            if cwe_id in seen_ids:
                continue
            matches.append(
                {
                    "cwe_id": cwe_id,
                    "score": score,
                    "rank": metadata.get("rag_rank", rank),
                    "relative_score": round(score / top_score, 6) if top_score else 0.0,
                    "vector_score": vector_score,
                    "source": source,
                    "title": title,
                }
            )
            seen_ids.add(cwe_id)
            if len(matches) >= max_matches:
                return matches
    return matches


def _severity_from_confidence(confidence: Any) -> str:
    normalized = str(confidence or "").strip().lower()
    if normalized == "high":
        return "High"
    if normalized == "medium":
        return "Medium"
    return "Low"


def _weak_or_indirect_security_reason(reason: str) -> bool:
    normalized = reason.strip().lower()
    weak_markers = (
        "indirect",
        "broader concept",
        "broader concepts",
        "parallel",
        "parallels",
        "analog",
        "analogy",
        "could be",
        "may be",
        "might be",
        "if associated credentials",
        "if the safety check",
        "not directly",
        "weak connection",
        "weak or indirect",
        "less reliable",
        "associated credentials",
        "outdated or expired information",
    )
    return any(marker in normalized for marker in weak_markers)


def _security_analysis_response_to_finding(
    response: dict[str, Any],
    requirement: dict[str, Any],
) -> dict[str, Any]:
    verdict = str(response.get("verdict", "")).strip().lower()
    cwe_ids = [
        str(cwe_id).strip()
        for cwe_id in response.get("cwe_ids", [])
        if str(cwe_id).strip()
    ]

    reason = str(response.get("reason", "")).strip()
    vulnerability_exists = verdict == "vulnerable" and bool(cwe_ids)
    finding = {
        "vulnerability_exists": vulnerability_exists,
        "vulnerability_type": ", ".join(cwe_ids) if vulnerability_exists else "",
        "severity": (
            _severity_from_confidence(response.get("confidence"))
            if vulnerability_exists
            else ""
        ),
        "explanation": reason,
        "cwe_ids": cwe_ids,
        "cwe_verdict": verdict,
        "cwe_reason": reason,
        "confidence": response.get("confidence", "low"),
    }
    return _normalize_security_finding(finding, requirement)


def _rag_cwe_matches_to_finding(
    cwe_matches: list[dict[str, Any]],
    requirement: dict[str, Any],
    score_threshold: float,
    analysis_response: dict[str, Any],
) -> dict[str, Any]:
    rag_cwe_ids = [str(match["cwe_id"]) for match in cwe_matches]
    rag_cwe_id_set = set(rag_cwe_ids)
    llm_cwe_ids = [
        str(cwe_id).strip().upper()
        for cwe_id in analysis_response.get("cwe_ids", [])
        if str(cwe_id).strip()
    ]
    cwe_ids = [cwe_id for cwe_id in rag_cwe_ids if cwe_id in set(llm_cwe_ids)]
    score_text = ", ".join(
        f"{match['cwe_id']}={float(match['score']):.6f}" for match in cwe_matches
    )
    explanation = str(analysis_response.get("reason", "")).strip()
    if not explanation:
        explanation = (
            "RAG matched CWE evidence above the configured score threshold "
            f"({score_threshold:.6f}): {score_text}."
        )
    confidence = str(analysis_response.get("confidence", "medium")).strip().lower()
    verdict = str(analysis_response.get("verdict", "")).strip().lower()
    weak_reason = _weak_or_indirect_security_reason(explanation)
    if verdict != "vulnerable" or not cwe_ids or weak_reason:
        reason = explanation or "The candidate CWE evidence was not validated as directly applicable."
        finding = {
            "vulnerability_exists": False,
            "vulnerability_type": "",
            "severity": "",
            "explanation": reason,
            "cwe_ids": [],
            "cwe_verdict": "not_vulnerable" if verdict != "uncertain" else "uncertain",
            "cwe_reason": reason,
            "confidence": confidence or "medium",
            "llm_cwe_ids": [cwe_id for cwe_id in llm_cwe_ids if cwe_id in rag_cwe_id_set],
            "rag_score_threshold": score_threshold,
            "rag_vector_score_threshold": CONFIG.rag_cwe_vector_score_threshold,
            "rag_min_relative_score": CONFIG.rag_cwe_min_relative_score,
            "rag_max_matches": CONFIG.rag_cwe_max_matches,
            "rag_cwe_matches": [],
            "rag_candidate_cwe_matches": cwe_matches,
            "rejection_reason": (
                "LLM explanation was weak or indirect."
                if weak_reason
                else "LLM did not validate any candidate CWE as directly applicable."
            ),
        }
        return _normalize_security_finding(finding, requirement)

    finding = {
        "vulnerability_exists": True,
        "vulnerability_type": ", ".join(cwe_ids),
        "severity": _severity_from_confidence(confidence),
        "explanation": explanation,
        "cwe_ids": cwe_ids,
        "cwe_verdict": "vulnerable",
        "cwe_reason": explanation,
        "confidence": confidence or "medium",
        "llm_cwe_ids": [cwe_id for cwe_id in llm_cwe_ids if cwe_id in rag_cwe_id_set],
        "rag_score_threshold": score_threshold,
        "rag_vector_score_threshold": CONFIG.rag_cwe_vector_score_threshold,
        "rag_min_relative_score": CONFIG.rag_cwe_min_relative_score,
        "rag_max_matches": CONFIG.rag_cwe_max_matches,
        "rag_cwe_matches": [
            match for match in cwe_matches if str(match["cwe_id"]) in set(cwe_ids)
        ],
        "rag_candidate_cwe_matches": cwe_matches,
    }
    return _normalize_security_finding(finding, requirement)


def _no_rag_cwe_match_to_finding(
    search_results: list[tuple[Any, float]],
    requirement: dict[str, Any],
) -> dict[str, Any]:
    top_candidates: list[dict[str, Any]] = []
    for rank, (chunk, score) in enumerate(search_results, start=1):
        metadata = getattr(chunk, "metadata", {})
        top_candidates.append(
            {
                "cwe_ids": _extract_cwe_ids_from_rag_chunk(chunk),
                "score": score,
                "rank": metadata.get("rag_rank", rank),
                "relative_score": 1.0 if rank == 1 and score else None,
                "vector_score": metadata.get("rag_vector_score"),
                "source": metadata.get("source_relative_path") or getattr(chunk, "source", ""),
                "title": getattr(chunk, "title", "") or metadata.get("title", ""),
            }
        )

    finding = {
        "vulnerability_exists": False,
        "vulnerability_type": "",
        "severity": "",
        "explanation": (
            "No CWE evidence passed the configured RAG filtering thresholds."
        ),
        "cwe_ids": [],
        "cwe_verdict": "not_vulnerable",
        "cwe_reason": "No CWE evidence passed the configured RAG filtering thresholds.",
        "confidence": "medium",
        "llm_cwe_ids": [],
        "rag_score_threshold": CONFIG.rag_cwe_score_threshold,
        "rag_vector_score_threshold": CONFIG.rag_cwe_vector_score_threshold,
        "rag_min_relative_score": CONFIG.rag_cwe_min_relative_score,
        "rag_max_matches": CONFIG.rag_cwe_max_matches,
        "rag_cwe_matches": [],
        "rag_top_candidates": top_candidates,
    }
    return _normalize_security_finding(finding, requirement)




def _normalize_security_finding(
    finding: dict[str, Any],
    requirement: dict[str, Any],
) -> dict[str, Any]:
    requirement_id = requirement.get("requirement_id", _item_id(requirement))
    requirement_text = _normalize_requirement_text(requirement)
    normalized = dict(finding)
    normalized["requirement_id"] = requirement_id
    normalized["requirement"] = requirement_text
    return normalized


def _prune_evaluation_item(evaluation: dict[str, Any]) -> dict[str, Any]:
    """Keep only fields allowed in a reviewer evaluation item."""
    return {key: evaluation.get(key, "") for key in EVALUATION_ITEM_KEYS}


def _sanitize_reviewer_evaluation(evaluation: dict[str, Any]) -> dict[str, Any]:
    pruned = _prune_evaluation_item(evaluation)
    return {
        "judge": _normalize_judge(pruned.get("judge")),
        "explanation": str(pruned.get("explanation", "")).strip(),
        "remaining_issues": str(pruned.get("remaining_issues", "")).strip(),
    }


def _cohens_kappa(labels_1: list[str], labels_2: list[str]) -> float | None:
    if len(labels_1) != len(labels_2):
        raise ValueError("Cohen's Kappa requires equally sized label lists.")
    if not labels_1:
        return None

    categories = ("Resolved", "Not Resolved")
    total = len(labels_1)
    observed = sum(first == second for first, second in zip(labels_1, labels_2)) / total
    expected = sum(
        (labels_1.count(category) / total) * (labels_2.count(category) / total)
        for category in categories
    )

    if expected == 1:
        return 1.0 if observed == 1 else 0.0
    return round((observed - expected) / (1 - expected), 4)


def _calculate_evaluation_summary(
    merged_evaluations: list[dict[str, Any]],
    reviewer_1_label: str,
    reviewer_2_label: str,
) -> dict[str, Any]:
    labels_1 = [item["reviewer_1"]["judge"] for item in merged_evaluations]
    labels_2 = [item["reviewer_2"]["judge"] for item in merged_evaluations]
    total = len(merged_evaluations)
    agreements = sum(first == second for first, second in zip(labels_1, labels_2))

    return {
        "reviewer_1_model": reviewer_1_label,
        "reviewer_2_model": reviewer_2_label,
        "cohens_kappa": _cohens_kappa(labels_1, labels_2),
        "agreement_rate": round(agreements / total, 4) if total else None,
        "total_evaluated": total,
        "resolved_by_both": sum(
            first == "Resolved" and second == "Resolved"
            for first, second in zip(labels_1, labels_2)
        ),
        "not_resolved_by_both": sum(
            first == "Not Resolved" and second == "Not Resolved"
            for first, second in zip(labels_1, labels_2)
        ),
        "disagreements": total - agreements,
    }


def _gold_vulnerability_label(requirement: dict[str, Any]) -> bool | None:
    for key in (
        "expected_vulnerable",
        "gold_vulnerable",
        "gold_vulnerability_exists",
        "vulnerability_exists",
    ):
        if key not in requirement:
            continue
        value = requirement[key]
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {"true", "yes", "1", "vulnerable"}:
                return True
            if normalized in {"false", "no", "0", "not vulnerable"}:
                return False
    return None


def _gold_vulnerability_type(requirement: dict[str, Any]) -> str:
    for key in ("expected_vulnerability_type", "gold_vulnerability_type", "vulnerability_type"):
        value = str(requirement.get(key, "")).strip()
        if value:
            return value
    return ""


def _calculate_quantitative_metrics(
    requirements: list[dict[str, Any]],
    findings: list[dict[str, Any]],
) -> dict[str, Any]:
    labels = {
        str(_item_id(item)): label
        for item in requirements
        if _item_id(item) is not None and (label := _gold_vulnerability_label(item)) is not None
    }
    if not labels:
        return {
            "precision": None,
            "recall": None,
            "f1_score": None,
            "vulnerability_coverage": None,
            "note": (
                "Ground-truth labels were not provided, so quantitative "
                "detection metrics were not calculated."
            ),
        }

    predicted_positive_ids = {
        str(_item_id(item))
        for item in findings
        if _item_id(item) is not None and item.get("vulnerability_exists", False)
    }
    gold_positive_ids = {item_id for item_id, label in labels.items() if label is True}
    gold_negative_ids = {item_id for item_id, label in labels.items() if label is False}

    true_positives = len(predicted_positive_ids & gold_positive_ids)
    false_positives = len(predicted_positive_ids & gold_negative_ids)
    false_negatives = len(gold_positive_ids - predicted_positive_ids)

    precision = (
        true_positives / (true_positives + false_positives)
        if true_positives + false_positives
        else None
    )
    recall = (
        true_positives / (true_positives + false_negatives)
        if true_positives + false_negatives
        else None
    )
    f1_score = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall
        else None
    )

    gold_types = {
        _gold_vulnerability_type(item)
        for item in requirements
        if str(_item_id(item)) in gold_positive_ids and _gold_vulnerability_type(item)
    }
    detected_types = {
        str(item.get("vulnerability_type", "")).strip()
        for item in findings
        if item.get("vulnerability_exists", False)
        and str(_item_id(item)) in gold_positive_ids
        and str(item.get("vulnerability_type", "")).strip()
    }
    vulnerability_coverage = (
        len(gold_types & detected_types) / len(gold_types)
        if gold_types
        else None
    )

    return {
        "precision": round(precision, 4) if precision is not None else None,
        "recall": round(recall, 4) if recall is not None else None,
        "f1_score": round(f1_score, 4) if f1_score is not None else None,
        "vulnerability_coverage": round(vulnerability_coverage, 4)
        if vulnerability_coverage is not None
        else None,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "gold_positive_count": len(gold_positive_ids),
        "gold_negative_count": len(gold_negative_ids),
        "predicted_positive_count": len(predicted_positive_ids),
    }


def security_analysis_node(llm: ChatModel):
    """Create the security analysis node."""

    retriever: Retriever | None = None

    def node(state: SecurityRequirementsState) -> SecurityRequirementsState:
        nonlocal retriever
        requirements = state.get("requirements", [])
        findings: list[dict[str, Any]] = []
        if retriever is None:
            retriever = Retriever()

        for index, requirement in enumerate(requirements, start=1):
            requirement_text = _normalize_requirement_text(requirement)
            search_results = retriever.search(requirement_text)
            cwe_matches = _rag_results_to_cwe_matches(
                search_results,
                CONFIG.rag_cwe_score_threshold,
                CONFIG.rag_cwe_vector_score_threshold,
                CONFIG.rag_cwe_min_relative_score,
                CONFIG.rag_cwe_max_matches,
            )
            if not cwe_matches:
                findings.append(_no_rag_cwe_match_to_finding(search_results, requirement))
                continue

            matched_cwe_ids = {str(match["cwe_id"]) for match in cwe_matches}
            matched_results = [
                (chunk, score)
                for chunk, score in search_results
                if any(
                    cwe_id in matched_cwe_ids
                    for cwe_id in _extract_cwe_ids_from_rag_chunk(chunk)
                )
            ]
            payload = _build_security_analysis_payload(
                requirement,
                _format_cwe_context(matched_results),
            )
            payload["cwe_ids"] = [str(match["cwe_id"]) for match in cwe_matches]
            payload["rag_cwe_matches"] = cwe_matches
            payload["rag_score_threshold"] = CONFIG.rag_cwe_score_threshold

            try:
                response = ensure_json_object(
                    _invoke_json_schema(
                        llm,
                        SECURITY_ANALYSIS_EXPLANATION_PROMPT,
                        payload,
                        SECURITY_ANALYSIS_RESPONSE_SCHEMA,
                    )
                )
            except ValueError as exc:
                raise ValueError(
                    "security_analysis explanation returned invalid JSON object "
                    f"for item {index}: {exc}"
                ) from exc

            finding = _rag_cwe_matches_to_finding(
                cwe_matches,
                requirement,
                CONFIG.rag_cwe_score_threshold,
                response,
            )
            findings.append(finding)

        return {"findings": findings}

    return node


def threat_modeling_node(llm: ChatModel):
    """Create the threat modeling node."""

    def node(state: SecurityRequirementsState) -> SecurityRequirementsState:
        findings = state.get("findings", [])
        if not findings:
            return {"threat_models": []}

        threat_models: list[dict[str, Any]] = []
        for index, finding in enumerate(findings, start=1):
            if not finding.get("vulnerability_exists", False):
                continue

            payload = {
                "requirement_id": finding.get("requirement_id"),
                "requirement": finding.get("requirement", ""),
                "vulnerability_exists": finding.get("vulnerability_exists", True),
                "vulnerability_type": finding.get("vulnerability_type", ""),
                "owasp_category": finding.get("owasp_category", ""),
                "stride_category": finding.get("stride_category", ""),
                "severity": finding.get("severity", ""),
                "explanation": finding.get("explanation", ""),
                "missing_security_control": finding.get("missing_security_control", ""),
                "recommendation": finding.get("recommendation", ""),
            }
            try:
                threat_model = ensure_json_object(
                    _invoke_json_schema(
                        llm,
                        THREAT_MODELING_SYSTEM_PROMPT,
                        payload,
                        THREAT_MODELING_RESPONSE_SCHEMA,
                    )
                )
            except ValueError as exc:
                raise ValueError(
                    f"threat_modeling returned invalid JSON object for item {index}: {exc}"
                ) from exc

            threat_models.append(
                {
                    "id": finding.get("requirement_id"),
                    "requirement_id": finding.get("requirement_id"),
                    "requirement": finding.get("requirement", ""),
                    **threat_model,
                }
            )

        return {"threat_models": threat_models}

    return node


def optimize_requirements_node(llm: ChatModel):
    """Create the optimization node."""

    def node(state: SecurityRequirementsState) -> SecurityRequirementsState:
        threat_model_by_id = {
            str(_item_id(item)): item
            for item in state.get("threat_models", [])
            if _item_id(item) is not None
        }
        optimized: list[dict[str, Any]] = []

        for finding in state.get("findings", []):
            if not finding.get("vulnerability_exists", False):
                continue

            requirement_id = str(_item_id(finding) or "")
            original_requirement = str(finding.get("requirement", "")).strip()
            if not requirement_id or not original_requirement:
                continue

            threat_model = threat_model_by_id.get(requirement_id, {})
            payload = {
                "requirement_id": finding.get("requirement_id"),
                "requirement": finding.get("requirement"),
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
            optimized_item["id"] = finding.get("requirement_id")
            optimized_item["requirement"] = finding.get("requirement")
            optimized.append(optimized_item)

        return {"optimized_requirements": optimized}

    return node


def evaluation_node(
    reviewer_1_llm: ChatModel,
    reviewer_2_llm: ChatModel,
    reviewer_1_label: str | None = None,
    reviewer_2_label: str | None = None,
):
    """Create the dual-reviewer evaluation node."""

    def node(state: SecurityRequirementsState) -> SecurityRequirementsState:
        findings = state.get("findings", [])
        optimized_by_id = {
            str(item.get("requirement_id")): item
            for item in state.get("optimized_requirements", [])
            if item.get("requirement_id") is not None
        }
        threat_model_by_id = {
            str(item.get("requirement_id")): item
            for item in state.get("threat_models", [])
            if item.get("requirement_id") is not None
        }

        merged_evaluations: list[dict[str, Any]] = []
        for finding in findings:
            if not finding.get("vulnerability_exists", False):
                continue

            requirement_id = str(_item_id(finding) or "")
            optimized = optimized_by_id.get(requirement_id, {})
            threat_model = threat_model_by_id.get(requirement_id, {})
            evaluation_payload = {
                "requirement_id": finding.get("requirement_id"),
                "requirement": optimized.get("requirement") or finding.get("requirement", ""),
                "optimized_requirement": optimized.get("optimized_requirement", ""),
                "vulnerability_type": finding.get("vulnerability_type", ""),
                "missing_security_control": finding.get("missing_security_control", ""),
                "recommendation": finding.get("recommendation", ""),
                "threat_scenario": threat_model.get("threat_scenario", ""),
                "potential_impact": threat_model.get("potential_impact", ""),
            }

            try:
                reviewer_1 = _sanitize_reviewer_evaluation(
                    ensure_json_object(
                        _invoke_json_schema(
                            reviewer_1_llm,
                            EVALUATION_SYSTEM_PROMPT,
                            evaluation_payload,
                            EVALUATION_RESPONSE_SCHEMA,
                        )
                    )
                )
            except ValueError as exc:
                raise ValueError(
                    f"evaluation reviewer 1 returned invalid JSON object for id {requirement_id}: {exc}"
                ) from exc

            try:
                reviewer_2 = _sanitize_reviewer_evaluation(
                    ensure_json_object(
                        _invoke_json_schema(
                            reviewer_2_llm,
                            EVALUATION_SYSTEM_PROMPT,
                            evaluation_payload,
                            EVALUATION_RESPONSE_SCHEMA,
                        )
                    )
                )
            except ValueError as exc:
                raise ValueError(
                    f"evaluation reviewer 2 returned invalid JSON object for id {requirement_id}: {exc}"
                ) from exc

            merged_evaluations.append(
                {
                    "requirement_id": finding.get("requirement_id"),
                    "requirement": evaluation_payload["requirement"],
                    "optimized_requirement": optimized.get("optimized_requirement", ""),
                    "reviewer_1": reviewer_1,
                    "reviewer_2": reviewer_2,
                }
            )

        reviewer_1_model = reviewer_1_label or _model_label(reviewer_1_llm, "reviewer_1")
        reviewer_2_model = reviewer_2_label or _model_label(reviewer_2_llm, "reviewer_2")

        for evaluation in merged_evaluations:
            reviewer_1 = dict(evaluation["reviewer_1"])
            reviewer_2 = dict(evaluation["reviewer_2"])
            reviewer_1["model"] = reviewer_1_model
            reviewer_2["model"] = reviewer_2_model
            agreement = reviewer_1["judge"] == reviewer_2["judge"]
            final_judge = reviewer_1["judge"] if agreement else "Not Resolved"
            evaluation["judge"] = final_judge
            evaluation["final_judge_source"] = (
                "consensus" if agreement else "conservative_disagreement"
            )
            evaluation["agreement"] = agreement
            evaluation["reviewer_1"] = reviewer_1
            evaluation["reviewer_2"] = reviewer_2

        return {
            "evaluations": merged_evaluations,
            "evaluation_summary": _calculate_evaluation_summary(
                merged_evaluations,
                reviewer_1_model,
                reviewer_2_model,
            ),
            "quantitative_metrics": _calculate_quantitative_metrics(
                state.get("requirements", []),
                findings,
            ),
            "baseline_comparison": None,
        }

    return node


def build_graph(
    llm: ChatModel | None = None,
    evaluator_1_llm: ChatModel | None = None,
    evaluator_2_llm: ChatModel | None = None,
    evaluator_1_label: str | None = None,
    evaluator_2_label: str | None = None,
):
    """Build and compile the LangGraph workflow."""
    model = llm or get_chat_model()
    reviewer_1_model = evaluator_1_llm or get_chat_model(env_prefix="EVALUATOR_1")
    reviewer_2_model = evaluator_2_llm or get_chat_model(env_prefix="EVALUATOR_2")
    graph = StateGraph(SecurityRequirementsState)

    graph.add_node("security_analyzer_agent", security_analysis_node(model))
    graph.add_node("threat_modeling_agent", threat_modeling_node(model))
    graph.add_node("requirement_refinement_agent", optimize_requirements_node(model))
    graph.add_node(
        "security_evaluator_agent",
        evaluation_node(
            reviewer_1_model,
            reviewer_2_model,
            evaluator_1_label,
            evaluator_2_label,
        ),
    )

    graph.set_entry_point("security_analyzer_agent")
    graph.add_edge("security_analyzer_agent", END)
    # graph.add_edge("security_analyzer_agent", "threat_modeling_agent")
    # graph.add_edge("threat_modeling_agent", "requirement_refinement_agent")
    # graph.add_edge("requirement_refinement_agent", "security_evaluator_agent")
    # graph.add_edge("security_evaluator_agent", END)

    return graph.compile()


def run_security_requirements_agent(
    requirements: dict[str, Any] | list[dict[str, Any]],
    llm: ChatModel | None = None,
    evaluator_1_llm: ChatModel | None = None,
    evaluator_2_llm: ChatModel | None = None,
    evaluator_1_label: str | None = None,
    evaluator_2_label: str | None = None,
) -> SecurityRequirementsState:
    """Run the complete graph and return findings, optimized requirements, and evaluations."""
    app = build_graph(
        llm=llm,
        evaluator_1_llm=evaluator_1_llm,
        evaluator_2_llm=evaluator_2_llm,
        evaluator_1_label=evaluator_1_label,
        evaluator_2_label=evaluator_2_label,
    )
    if isinstance(requirements, dict):
        parsed_requirements = requirements.get("parsed_requirements")
        if not isinstance(parsed_requirements, list):
            raise ValueError(
                "Input requirements must be a list or a dict containing "
                "'parsed_requirements'."
            )
    elif isinstance(requirements, list):
        parsed_requirements = requirements
    else:
        raise ValueError(
            "Input requirements must be a list or a dict containing "
            "'parsed_requirements'."
        )

    return app.invoke({"requirements": parsed_requirements})
