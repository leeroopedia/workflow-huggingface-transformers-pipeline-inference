# HuggingFace Transformers Pipeline Inference

> Run inference on pretrained models for text, vision, audio, and multimodal tasks using the high-level Pipeline API.

## Overview

### What is this?

A ready-to-use workflow for running inference on any HuggingFace model through the Transformers Pipeline API. The pipeline handles model loading, input preprocessing, forward pass, and output decoding in a single unified interface — so you can go from a model name and a prompt to results in a few lines of code.

### Why use this?

Without the Pipeline API you would need to manually load the correct model class, tokenizer (or image processor / feature extractor), move tensors to the right device, run the forward pass, and decode outputs. This workflow wraps all of that behind a clean, task-driven interface with sensible defaults, YAML configuration, and batch-processing support.

### When to use this?

Use this workflow when you need to:

- Generate text from a prompt (completions, chat, summarization, translation)
- Classify text (sentiment, topic, zero-shot)
- Transcribe audio (automatic speech recognition)
- Classify or detect objects in images

**Example use cases:**

- Prototyping with a new HuggingFace model
- Running batch inference over a list of prompts
- Comparing outputs across different models or generation parameters
- Building a quick demo or CLI tool on top of a pretrained model

---

## Quick Start

### Prerequisites

- Python 3.10+
- A CUDA GPU is recommended for large models but not required (CPU works for small models)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-huggingface-transformers-pipeline-inference.git
cd workflow-huggingface-transformers-pipeline-inference
pip install -r requirements.txt
```

### Basic Usage

```bash
# Text generation with default config (GPT-2)
python scripts/run_pipeline.py

# Specify a prompt directly
python scripts/run_pipeline.py --prompt "The future of AI is"

# Use a config file
python scripts/run_pipeline.py --config config/default.yaml

# Sentiment analysis
python scripts/run_pipeline.py --config config/text_classification.yaml

# Output as JSON
python scripts/run_pipeline.py --prompt "Hello world" --json
```

---

## Project Structure

```
workflow-huggingface-transformers-pipeline-inference/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml                # Text-generation defaults (GPT-2)
│   └── text_classification.yaml    # Sentiment analysis config
├── src/
│   ├── __init__.py
│   ├── pipeline/
│   │   ├── __init__.py
│   │   ├── factory.py              # Pipeline creation & validation
│   │   ├── runner.py               # Inference execution
│   │   └── postprocessor.py        # Result formatting (text, JSON)
│   ├── models/
│   │   ├── __init__.py
│   │   └── loader.py               # Manual model/tokenizer loading
│   └── utils/
│       ├── __init__.py
│       └── config.py               # YAML config loader
├── scripts/
│   ├── run_pipeline.py             # Main CLI entry point
│   └── run_batch.py                # Batch inference from file/stdin
├── examples/
│   ├── text_generation.py          # Minimal text generation
│   ├── sentiment_analysis.py       # Sentiment classification
│   └── chat_generation.py          # Chat-style generation
└── tests/
    ├── __init__.py
    ├── test_postprocessor.py       # Output formatting tests
    └── test_config.py              # Config loading tests
```

**Why this structure?** This is an inference workflow, so the code is organized around the inference pipeline lifecycle: creation (`factory.py`), execution (`runner.py`), and result handling (`postprocessor.py`). Configuration is separated into YAML files so you can switch between tasks and models without changing code. The `examples/` directory provides standalone scripts that can be run independently of the project's `src/` package.

---

## Configuration

All settings live in YAML files under `config/`. CLI flags override config values.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `task` | Pipeline task identifier | `"text-generation"` |
| `model` | HuggingFace Hub model ID or local path | `"openai-community/gpt2"` |
| `device` | Device to run on (`"cpu"`, `"cuda"`, `0`) | auto-detect |
| `device_map` | Accelerate device map (`"auto"`) | `null` |
| `torch_dtype` | Weight precision (`"float16"`, `"bfloat16"`) | `null` (model default) |
| `trust_remote_code` | Allow custom Hub code | `false` |
| `inference.max_new_tokens` | Max tokens to generate | `100` |
| `inference.temperature` | Sampling temperature | `0.7` |
| `inference.top_k` | Top-k sampling | `50` |
| `inference.top_p` | Nucleus sampling threshold | `0.95` |
| `inference.do_sample` | Enable stochastic sampling | `true` |

---

## Detailed Usage

### Step-by-Step Guide

The workflow follows five steps that mirror the Transformers Pipeline lifecycle:

1. **Environment Setup** — install `transformers[torch]` and dependencies.
2. **Pipeline Instantiation** — call `create_pipeline(task, model)` which wraps `transformers.pipeline()`.
3. **Input Preparation** — provide text strings, chat message lists, image paths, or audio paths.
4. **Run Inference** — call `run_inference(pipe, inputs, **params)`.
5. **Process Results** — call `format_results(results, task)` for human-readable or JSON output.

### Advanced Options

```bash
# Use a specific GPU
python scripts/run_pipeline.py --device cuda:1

# Use bfloat16 precision for memory efficiency
python scripts/run_pipeline.py --dtype bfloat16 --device-map auto

# Lower temperature for more deterministic output
python scripts/run_pipeline.py --temperature 0.2

# Batch inference from a file
python scripts/run_batch.py --input prompts.txt --output results.json

# Pipe prompts from stdin
echo "Explain gravity in one sentence." | python scripts/run_batch.py
```

### Supported Tasks

The Pipeline API supports 30+ tasks. Common ones include:

| Task | Example Model |
|------|---------------|
| `text-generation` | `openai-community/gpt2`, `meta-llama/Llama-3.2-1B` |
| `text-classification` | `distilbert/distilbert-base-uncased-finetuned-sst-2-english` |
| `question-answering` | `distilbert/distilbert-base-cased-distilled-squad` |
| `summarization` | `facebook/bart-large-cnn` |
| `translation` | `Helsinki-NLP/opus-mt-en-fr` |
| `automatic-speech-recognition` | `openai/whisper-small` |
| `image-classification` | `google/vit-base-patch16-224` |
| `zero-shot-classification` | `facebook/bart-large-mnli` |

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The project uses type hints throughout and follows standard Python conventions. Run a linter with:

```bash
pip install ruff
ruff check src/ scripts/ tests/
```

---

## References

- [HuggingFace Transformers Documentation](https://huggingface.co/docs/transformers/index)
- [Pipeline Tutorial](https://huggingface.co/docs/transformers/pipeline_tutorial)
- [Transformers GitHub Repository](https://github.com/huggingface/transformers)
- [HuggingFace Model Hub](https://huggingface.co/models)

---

## License

Apache 2.0
