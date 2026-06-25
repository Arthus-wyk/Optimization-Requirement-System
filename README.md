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
