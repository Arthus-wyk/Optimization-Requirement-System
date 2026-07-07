import json
import sys
import types
import unittest
from types import SimpleNamespace
from typing import Any

messages_module = types.ModuleType("langchain_core.messages")


class BaseMessage:
    def __init__(self, content: str = "", additional_kwargs: dict[str, Any] | None = None) -> None:
        self.content = content
        self.additional_kwargs = additional_kwargs or {}


class AIMessage(BaseMessage):
    pass


class HumanMessage(BaseMessage):
    pass


class SystemMessage(BaseMessage):
    pass


messages_module.AIMessage = AIMessage
messages_module.BaseMessage = BaseMessage
messages_module.HumanMessage = HumanMessage
messages_module.SystemMessage = SystemMessage
sys.modules.setdefault("langchain_core", types.ModuleType("langchain_core"))
sys.modules["langchain_core.messages"] = messages_module

graph_module = types.ModuleType("langgraph.graph")
graph_module.END = "__end__"


class StateGraph:
    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        pass


graph_module.StateGraph = StateGraph
sys.modules.setdefault("langgraph", types.ModuleType("langgraph"))
sys.modules["langgraph.graph"] = graph_module

openai_module = types.ModuleType("openai")


class OpenAI:
    pass


openai_module.OpenAI = OpenAI
sys.modules["openai"] = openai_module

rag_retriever_module = types.ModuleType("RAG.retriever")


class Retriever:
    pass


rag_retriever_module.Retriever = Retriever
sys.modules["RAG.retriever"] = rag_retriever_module

from security_requirements_agent import graph
from security_requirements_agent.models import OllamaCloudChatModel, get_chat_model


class FakeRetriever:
    instances: list["FakeRetriever"] = []

    def __init__(self) -> None:
        self.queries: list[str] = []
        FakeRetriever.instances.append(self)

    def search(self, query: str) -> list[tuple[Any, float]]:
        self.queries.append(query)
        if "maintenance work" in query:
            return [
                (
                    SimpleNamespace(
                        text=(
                            "CWE ID\n"
                            "CWE-353\n\n"
                            "CWE name\n"
                            "Missing Support for Integrity Check"
                        ),
                        metadata={
                            "source_relative_path": "CWE_353_Missing_Support_for_Integrity_Check.txt",
                            "rag_vector_score": 0.52545565141206,
                        },
                        title="Missing",
                    ),
                    0.01639344262295082,
                ),
                (
                    SimpleNamespace(
                        text=(
                            "CWE ID\n"
                            "CWE-324\n\n"
                            "CWE name\n"
                            "Use of a Key Past its Expiration Date"
                        ),
                        metadata={
                            "source_relative_path": "CWE_324_Use_of_a_Key_Past_its_Expiration_Date.txt",
                            "rag_vector_score": 0.5048779510216753,
                        },
                        title="Use",
                    ),
                    0.016129032258064516,
                ),
            ]

        if "display name" in query:
            return [
                (
                    SimpleNamespace(
                        text=(
                            "CWE ID\n"
                            "CWE-79\n\n"
                            "CWE name\n"
                            "Improper Neutralization of Input During Web Page Generation"
                        ),
                        metadata={
                            "source_relative_path": "CWE_79_XSS.txt",
                            "rag_vector_score": 0.58,
                        },
                        title="CWE-79",
                    ),
                    0.0159,
                )
            ]

        return [
            (
                SimpleNamespace(
                    text=(
                        "CWE ID\n"
                        "CWE-89\n\n"
                        "CWE name\n"
                        "Improper Neutralization of Special Elements used in an SQL Command"
                    ),
                    metadata={
                        "source_relative_path": "CWE_89_SQL_Injection.txt",
                        "rag_vector_score": 0.82,
                    },
                    title="CWE-89",
                ),
                0.0164,
            ),
            (
                SimpleNamespace(
                    text=(
                        "CWE ID\n"
                        "CWE-79\n\n"
                        "CWE name\n"
                        "Improper Neutralization of Input During Web Page Generation"
                    ),
                    metadata={
                        "source_relative_path": "CWE_79_XSS.txt",
                        "rag_vector_score": 0.58,
                    },
                    title="CWE-79",
                ),
                0.0159,
            ),
        ]


class FakeSecurityAnalysisModel:
    model = "fake-security-analysis-model"

    def __init__(self) -> None:
        self.payloads: list[dict[str, Any]] = []

    def with_structured_output(self, *args: Any, **kwargs: Any) -> "FakeSecurityAnalysisModel":
        return self

    def invoke(self, messages: list[Any]) -> dict[str, Any]:
        human_message = next(message for message in messages if isinstance(message, HumanMessage))
        payload = json.loads(str(human_message.content))
        self.payloads.append(payload)
        assert "CWE-89" in payload["cwe_context"]
        assert "CWE-79" not in payload["cwe_context"]
        assert payload["cwe_ids"] == ["CWE-89"]
        return {
            "requirement": payload["requirement"],
            "verdict": "vulnerable",
            "cwe_ids": ["CWE-89"],
            "reason": "CWE-89 applies because the requirement builds SQL from user input.",
            "confidence": "high",
        }


class FakeMixedSecurityAnalysisModel(FakeSecurityAnalysisModel):
    def invoke(self, messages: list[Any]) -> dict[str, Any]:
        human_message = next(message for message in messages if isinstance(message, HumanMessage))
        payload = json.loads(str(human_message.content))
        self.payloads.append(payload)

        if "SQL query" in payload["requirement"]:
            return {
                "requirement": payload["requirement"],
                "verdict": "vulnerable",
                "cwe_ids": payload["cwe_ids"],
                "reason": "The selected CWE IDs explain the input-handling weakness.",
                "confidence": "high",
            }

        if "maintenance work" in payload["requirement"]:
            return {
                "requirement": payload["requirement"],
                "verdict": "vulnerable",
                "cwe_ids": payload["cwe_ids"],
                "reason": (
                    "Both connections are indirect, relying on broader concepts of "
                    "data integrity and freshness rather than a direct security control "
                    "in the requirement."
                ),
                "confidence": "low",
            }

        return {
            "requirement": payload["requirement"],
            "verdict": "not_vulnerable",
            "cwe_ids": [],
            "reason": "The requirement does not expose a concrete CWE-level weakness.",
            "confidence": "medium",
        }


class SecurityAnalysisNodeTest(unittest.TestCase):
    def test_get_chat_model_supports_ollama_cloud_alias(self) -> None:
        model = get_chat_model(
            provider="ollama-cloud",
            model="gpt-oss:120b-cloud",
            api_key="dummy-key",
        )

        self.assertIsInstance(model, OllamaCloudChatModel)
        self.assertEqual(model.model_name, "gpt-oss:120b-cloud")
        self.assertEqual(model.base_url, "https://ollama.com")

    def test_security_analysis_node_uses_rag_context_and_returns_cwe_finding(self) -> None:
        original_retriever = graph.Retriever
        FakeRetriever.instances = []
        graph.Retriever = FakeRetriever
        model = FakeSecurityAnalysisModel()

        try:
            node = graph.security_analysis_node(model)
            result = node(
                {
                    "requirements": [
                        {
                            "requirement_id": "REQ-1",
                            "text": "The system shall search users by building a SQL query from input.",
                        }
                    ]
                }
            )
        finally:
            graph.Retriever = original_retriever

        self.assertEqual(
            FakeRetriever.instances[0].queries,
            ["The system shall search users by building a SQL query from input."],
        )
        self.assertEqual(len(model.payloads), 1)

        findings = result["findings"]
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0]["requirement_id"], "REQ-1")
        self.assertEqual(findings[0]["cwe_ids"], ["CWE-89"])
        self.assertEqual(findings[0]["vulnerability_type"], "CWE-89")
        self.assertEqual(findings[0]["severity"], "High")
        self.assertEqual(findings[0]["cwe_verdict"], "vulnerable")
        self.assertIn("CWE-89 applies", findings[0]["explanation"])
        self.assertEqual(findings[0]["llm_cwe_ids"], ["CWE-89"])
        self.assertEqual(
            [item["cwe_id"] for item in findings[0]["rag_cwe_matches"]],
            ["CWE-89"],
        )

    def test_security_analysis_node_outputs_not_vulnerable_when_below_rag_threshold(self) -> None:
        original_retriever = graph.Retriever
        FakeRetriever.instances = []
        graph.Retriever = FakeRetriever
        model = FakeMixedSecurityAnalysisModel()

        try:
            node = graph.security_analysis_node(model)
            result = node(
                {
                    "requirements": [
                        {
                            "requirement_id": "REQ-1",
                            "text": "The system shall search users by building a SQL query from input.",
                        },
                        {
                            "requirement_id": "REQ-2",
                            "text": "The system shall show the user's display name on the profile page.",
                        },
                    ]
                }
            )
        finally:
            graph.Retriever = original_retriever

        findings = result["findings"]
        self.assertEqual(len(findings), 2)
        self.assertTrue(findings[0]["vulnerability_exists"])
        self.assertEqual(findings[0]["cwe_verdict"], "vulnerable")
        self.assertEqual(findings[0]["requirement_id"], "REQ-1")
        self.assertEqual(findings[0]["cwe_ids"], ["CWE-89"])
        self.assertFalse(findings[1]["vulnerability_exists"])
        self.assertEqual(findings[1]["cwe_verdict"], "not_vulnerable")
        self.assertEqual(findings[1]["requirement_id"], "REQ-2")
        self.assertEqual(findings[1]["cwe_ids"], [])
        self.assertEqual(findings[1]["vulnerability_type"], "")
        self.assertEqual(findings[1]["rag_cwe_matches"], [])
        self.assertEqual([item["cwe_ids"] for item in findings[1]["rag_top_candidates"]], [["CWE-79"]])
        self.assertEqual(len(model.payloads), 1)

    def test_security_analysis_node_rejects_indirect_cwe_explanations(self) -> None:
        original_retriever = graph.Retriever
        FakeRetriever.instances = []
        graph.Retriever = FakeRetriever
        model = FakeMixedSecurityAnalysisModel()

        try:
            node = graph.security_analysis_node(model)
            result = node(
                {
                    "requirements": [
                        {
                            "requirement_id": "REQ_020",
                            "text": (
                                "Stakeholder 3: Logistics Manager\n"
                                " If one year has passed since the maintenance work was last done "
                                "on each ambulance, then perform each safety check on each of which "
                                " ambulance."
                            ),
                        }
                    ]
                }
            )
        finally:
            graph.Retriever = original_retriever

        findings = result["findings"]
        self.assertEqual(len(findings), 1)
        self.assertFalse(findings[0]["vulnerability_exists"])
        self.assertEqual(findings[0]["cwe_verdict"], "not_vulnerable")
        self.assertEqual(findings[0]["cwe_ids"], [])
        self.assertEqual(findings[0]["llm_cwe_ids"], ["CWE-353", "CWE-324"])
        self.assertEqual(
            [item["cwe_id"] for item in findings[0]["rag_candidate_cwe_matches"]],
            ["CWE-353", "CWE-324"],
        )
        self.assertEqual(findings[0]["rejection_reason"], "LLM explanation was weak or indirect.")
        self.assertEqual(len(model.payloads), 1)


if __name__ == "__main__":
    unittest.main()
