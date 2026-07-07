# Security Requirements LangGraph Agent

基于 LangGraph 的需求安全分析与优化 agent 系统。默认使用本地 Ollama，也可以通过环境变量切换到 OpenAI 或 OpenAI-compatible API。

## Workflow

1. `security_analysis`：分析输入 JSON array 中每条需求的 `text` 字段，只返回存在安全问题的需求。
2. `opt_requirements`：遍历上一步返回的漏洞数组，逐条调用 LLM 优化需求。
3. `evaluation`：把优化前后内容组成数组，评估安全问题是否已解决。

## Install

```powershell
pip install -r requirements.txt
```

## Ollama Usage

先启动 Ollama，并确保模型已拉取：

```powershell
ollama pull qwen2.5:7b
ollama serve
```

运行：

```powershell
$env:LLM_PROVIDER = "ollama"
$env:OLLAMA_MODEL = "qwen2.5:7b"
python -m security_requirements_agent.cli examples/input_requirements.json -o outputs/result.json
```

只查看评估表格：

```powershell
python -m security_requirements_agent.cli examples/input_requirements.json --table
```

## Ollama Cloud Usage

```powershell
$env:LLM_PROVIDER = "ollama_cloud"
$env:OLLAMA_CLOUD_API_KEY = "your_ollama_cloud_key"
$env:OLLAMA_CLOUD_MODEL = "gpt-oss:120b-cloud"
python -m security_requirements_agent.cli examples/requirements_first20_ollama_cloud.json
```

Equivalent CLI arguments:

```powershell
python -m security_requirements_agent.cli examples/requirements_first20_ollama_cloud.json `
  --provider ollama_cloud `
  --model gpt-oss:120b-cloud `
  --api-key your_ollama_cloud_key
```

## CWE RAG Filtering

The CWE retriever uses RRF ranking scores, so top-ranked items commonly cluster
around `0.016`. Use the stricter vector and relative filters to reduce weak CWE
matches:

```powershell
$env:RAG_CWE_SCORE_THRESHOLD = "0.016"
$env:RAG_CWE_VECTOR_SCORE_THRESHOLD = "0"
$env:RAG_CWE_MIN_RELATIVE_SCORE = "0.98"
$env:RAG_CWE_MAX_MATCHES = "2"
```

Set `RAG_CWE_VECTOR_SCORE_THRESHOLD` only after inspecting your embedding score
range; values like `0.60` may be too strict for some embedding models and can
filter every CWE before the LLM explanation step runs.

The `findings` array contains one analysis result per input requirement. If no
CWE passes the RAG filters, the item is still emitted with
`vulnerability_exists: false` and an empty `cwe_ids` list.
RAG-matched CWE IDs are treated as candidates. The LLM must validate direct
requirement-level applicability; weak analogies or indirect conceptual matches
are emitted as `vulnerability_exists: false` with the rejected candidates kept
for debugging.

## API Model Usage

OpenAI：

```powershell
$env:LLM_PROVIDER = "openai"
$env:OPENAI_API_KEY = "your_api_key"
$env:OPENAI_MODEL = "gpt-4.1-mini"
python -m security_requirements_agent.cli examples/input_requirements.json
```

OpenAI-compatible API：

```powershell
$env:LLM_PROVIDER = "openai"
$env:OPENAI_API_KEY = "your_api_key"
$env:OPENAI_BASE_URL = "https://your-compatible-endpoint/v1"
$env:OPENAI_MODEL = "your-model"
python -m security_requirements_agent.cli examples/input_requirements.json
```

## Dual LLM Evaluation

The evaluation phase uses two independent LLM-as-a-Judge reviewers. Each
reviewer judges every refined requirement as either `Resolved` or
`Not Resolved` based on the original requirement, detected vulnerability,
missing security control, recommendation, threat scenario, and rewritten
requirement.

Reviewer models can be configured through environment variables:

```powershell
$env:EVALUATOR_1_PROVIDER = "openai"
$env:EVALUATOR_1_MODEL = "gpt-4.1-mini"
$env:EVALUATOR_1_API_KEY = "your_openai_key"

$env:EVALUATOR_2_PROVIDER = "gemini"
$env:EVALUATOR_2_MODEL = "gemini-1.5-flash"
$env:EVALUATOR_2_API_KEY = "your_gemini_key"

python -m security_requirements_agent.cli examples/input_requirements.json
```

Or through CLI arguments:

```powershell
python -m security_requirements_agent.cli examples/input_requirements.json `
  --evaluator-1-provider openai `
  --evaluator-1-model gpt-4.1-mini `
  --evaluator-2-provider gemini `
  --evaluator-2-model gemini-1.5-flash
```

The output includes:

- `evaluations`: per-requirement reviewer judgments, agreement flag, and final
  conservative judgment.
- `evaluation_summary.cohens_kappa`: Cohen's Kappa agreement between the two
  reviewers.
- `quantitative_metrics`: precision, recall, F1-score, and vulnerability
  coverage when ground-truth labels are supplied.
- `baseline_comparison`: reserved for future baseline approach comparisons.

To calculate quantitative metrics, include labels such as
`expected_vulnerable`, `gold_vulnerable`, or `gold_vulnerability_exists` in the
input requirements. Optional vulnerability type labels can be provided with
`expected_vulnerability_type` or `gold_vulnerability_type`.

## Python Usage

```python
from security_requirements_agent import run_security_requirements_agent

requirements = [
    {
        "requirement_id": 1,
        "source_file": "sample.docx",
        "source_path": "sample.docx",
        "chunk_index": 0,
        "sentence_index": 0,
        "element_type": "paragraph",
        "page": None,
        "section": "User Management",
        "matched_keywords": ["export"],
        "keyword_count": 1,
        "text": "系统应允许用户导出全部客户信息。"
    }
]

result = run_security_requirements_agent(requirements)
print(result["evaluations"])
```
