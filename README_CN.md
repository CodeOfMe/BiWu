# BiWu (比武)

全后端基准测试套件：支持 Ollama、GGUF、ModelScope、HuggingFace 上的 LLM、嵌入、重排模型评估

## 功能特性

- 🧠 大语言模型评估：MMLU、MMLU-Pro、HellaSwag、ARC、GSM8K、TruthfulQA、C-Eval、CMMLU、HumanEval、BBH
- 📊 嵌入模型评估：MTEB 分类/聚类/检索/语义相似度、C-MTEB 中文评估
- 🔄 重排模型评估：LLM 逐点重排、嵌入重排、LLM 列表重排
- 🔌 多后端支持：Ollama、GGUF (llama-cpp-python)、ModelScope、HuggingFace
- ⚡ 交互选择：自由选择模型和基准测试
- 📋 结构化输出：JSON 输出、富文本表格、ToolResult API 模式
- 🔧 智能体集成：OpenAI 函数调用工具
- 🎮 GPU VRAM 识别：自动检测 GPU，筛选适配模型

## 环境要求

- Python 3.10+
- Ollama 后端：本地运行 Ollama（默认 http://localhost:11434）
- GGUF 后端：`llama-cpp-python`（含 CUDA 支持）
- ModelScope 后端：`modelscope` + `llama-cpp-python`
- HuggingFace 后端：`huggingface_hub` + `llama-cpp-python`
- 网络连接（首次运行下载数据集）

## 安装

```bash
pip install -e .
```

按后端安装：
```bash
pip install -e ".[ollama]"      # Ollama 后端
pip install -e ".[gguf]"        # GGUF 后端
pip install -e ".[modelscope]"  # ModelScope 后端
pip install -e ".[huggingface]" # HuggingFace 后端
pip install -e ".[all]"         # 全部后端
```

## 快速开始

```bash
# 一键自动基准：检测 GPU、选择模型、运行所有测试
biwu auto

# 非交互模式（仅适配 GPU 的模型）
biwu auto --no-confirm

# 指定 VRAM 大小
biwu auto --vram 24 --no-confirm

# 使用 GGUF 后端
biwu auto --backend gguf --no-confirm

# 列出基准测试
biwu list benchmarks

# 列出 Ollama 模型
biwu list models

# 列出适配 GPU VRAM 的模型
biwu list models --gpu-only

# 运行 LLM 基准（Ollama）
biwu run -m llama3 --category llm

# 运行 GGUF 模型基准
biwu run -m /path/to/model.gguf --backend gguf --category llm

# 运行 ModelScope 模型基准
biwu run -m Qwen/Qwen2-7B-Instruct-GGUF --backend modelscope --category llm

# 运行 HuggingFace 模型基准
biwu run -m TheBloke/Llama-2-7B-GGUF --backend huggingface --category llm
```

## CLI 统一参数

| 参数 | 说明 |
|------|------|
| `-V`, `--version` | 显示版本 |
| `-v`, `--verbose` | 详细输出 |
| `-o`, `--output` | 输出到文件（JSON）|
| `--json` | JSON 格式输出 |
| `-q`, `--quiet` | 静默模式 |

## 参考文献

所有基准论文可在 `pdf/` 目录找到，涵盖 MMLU、HellaSwag、ARC、GSM8K、TruthfulQA、CMMLU、C-Eval、HumanEval、MMLU-Pro、BBH、HELM、MTEB、C-MTEB、BEIR、RankLLM、Jina ColBERT 共 17 篇。

## 许可证

GPL-3.0-or-later