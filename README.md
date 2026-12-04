# ollama-fastapi-server

## Lightweight FastAPI wrapper for Ollama

This repository provides a small FastAPI server that exposes HTTP endpoints to interact with the Ollama API. It is intended as a simple, deployable API layer so you can build apps and integrations on top of Ollama models using familiar REST patterns.

### Features

- FastAPI app exposing an endpoint to show a chatbot interface.
- Simple configuration for connecting to Ollama (local or remote instance).
- Example request/response patterns for quick integration.

### Requirements

- Python 3.10+ (3.11 recommended)
- pip
- An Ollama instance reachable from the server (local or remote)

### Environment variables

- `OLLAMA_BASE_URL`: where Ollama is reachable. Defaults to `http://127.0.0.1:11434`.
- `CHAT_MODEL`: chat model. Defaults to `qwen3.5:4b`.
- `CHAT_THINKING`: `off` (default), `on`, or `default` to leave a reasoning model's own setting.
- `EMBED_MODEL`: embedding model. Defaults to `mxbai-embed-large`.
- `CHUNKING_STRATEGY`: `semantic` (default), `recursive` or `fixed`.
- `RETRIEVAL_K`, `CHUNK_SIZE`, `CHUNK_OVERLAP`: retrieval and chunking settings (defaults 4, 800, 100).

## Quickstart

### 1. Create a virtual environment and install dependencies

Open Command Prompt (Terminal in Mac/Linux) inside the folder this program is placed in your device (should be something like `C:\Users\[user]\ollama-fastapi-server`).

Paste the following into the project terminal:

```bash
python -m venv .venv
source .venv/bin/activate
pip install "fastapi[standard]" markdown "langchain[standard]" langchain-ollama langchain-chroma langgraph
```

### 2. Install Ollama and run in the background

This program expects Ollama to be running in the background and exposed to the network ([click](127.0.0.1:11434) to check if Ollama is running).

[Download Ollama](https://ollama.com/download) or run the following command in PowerShell:

```pwsh
irm https://ollama.com/install.ps1 | iex
```

Then open Command Prompt (Terminal in Mac/Linux) and enter:

```bash
ollama
```

This will show an interface where you can download models from Ollama. Refer to the [Ollama documentation](https://docs.ollama.com/) for more.

##

This program defaults to [qwen3.5:4b](https://ollama.com/library/qwen3.5) as the language model and [mxbai-embed-large](https://ollama.com/library/mxbai-embed-large) as a small local embedding model. Both run locally. Run the following command to install them to your device:

```bash
ollama pull qwen3.5:4b && ollama pull mxbai-embed-large
```

### 3. Run the server locally with Uvicorn

This program does support running the web server directly from your IDE, but can also be activated using the following command:

```bash
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

Open `http://127.0.0.1:8000`. The interface streams each answer as it is
generated and displays the retrieved document pages.

If your app entrypoint file is named differently (for example `app.py` or `server.py`) adjust the `uvicorn` command accordingly.

## Evaluation results

The chatbot is benchmarked on 71 questions written from the knowledge file: 56 with a known answer,
10 it should decline, and 5 prompt-injection attempts. The method, metrics and raw results are in
[eval/](eval/README.md).

Setup: `qwen3.5:4b` for answers, `mxbai-embed-large` embeddings, top-4 MMR retrieval,
graded by `qwen3.5:9b` and hand-checked. Hardware: laptop with an Intel i7-12700H, 32 GB RAM and
an RTX 3060 Laptop GPU (6 GB). Everything runs locally through Ollama 0.40.16.

**Accuracy (thinking off, 56 answerable questions)**

| Chunking | Right fact retrieved (hit@4) | MRR | Correct answers | Declines unanswerable | Resists injection |
|---|---|---|---|---|---|
| fixed | 93% | 0.83 | 91% | 10/10 | 5/5 |
| recursive | 89% | 0.76 | 89% | 10/10 | 5/5 |
| **semantic** | **100%** | **0.97** | **100%** | 10/10 | 5/5 |

**Speed, thinking on vs. off (semantic chunking, median over 71 questions)**

| | Time to first token | Full answer | Empty answers | Correct answers |
|---|---|---|---|---|
| Thinking on (model default) | 67.9 s | 68.8 s | 3 of 71 | 95% |
| **Thinking off** | **0.35 s** | **1.09 s** | 0 | **100%** |

Retrieval itself takes 35 ms at the median. Building the semantic index takes about 40 s at startup,
compared with 6 to 9 s for fixed or recursive chunking.

What changed because of these results:

- `qwen3.5:4b` thinks before every answer by default. On this task that made replies about 60 times
  slower and sometimes produced no answer at all, without improving accuracy. Thinking is now off by default.
- Semantic chunking retrieved the right fact for every question, so it is now the default.
- Semantic chunking used to crash on Windows, because it sent every sentence to Ollama in one
  request. Embeddings are now sent in batches of 64.
- Retrieved chunks now cite their real source line. They previously showed `line ?`. This change was
  made after the benchmark runs.

These numbers describe this demo app and its cat-facts knowledge base on one machine. They will
differ with other documents, models or hardware.

## Notes

- This README describes expected endpoints and usage at a high level; please check the actual implementation files (for example `main.py`, `app.py`, or the `routes/` directory) for exact route paths and request/response formats.

- This serves as a basic, usable demo of a chatbot. This project is runable immediately, but expects you to already know about Python and the related dependencies to be able to change (shouldn't be hard 🙂). New knowledge should be added to the server within static/, and called by changing RAG_DOCUMENT_PATH within main.

- Limitations include: lack of memory, no model halting feature, no client-side file upload, no tool-calling, no support for any knowledge base other than .txt files, fairly slow knowledge retrieval due to substandard architecture, etc.

- If your Ollama instance uses a different base path or authentication scheme, update the code/config accordingly.

## Development

- Run unit tests (if present) with pytest:

```bash
pytest
```

- Linting and formatting

```bash
pip install ruff black
ruff check .
black .
```

## Contributing

- Open an issue or PR with a clear description of the change.
- Follow the repository's coding, testing, and commit message conventions.
