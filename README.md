# Folio

Local document chat with Bonsai-8B, llama.cpp, EmbeddingNandi-150M, SQLite, and self-hosted Langfuse.

## Quick start

### 1. Install prerequisites

- Install [uv](https://docs.astral.sh/uv/) and make Python 3.12 available with `uv python install 3.12`.
- Start Docker with the Compose plugin for local Langfuse and PostgreSQL. Folio can queue telemetry in SQLite while Docker is unavailable.
- Install Poppler (`pdftoppm`) and Tesseract with the language packs you need for scans. Use `tesseract --list-langs` to check the installed packs.
- Install LibreOffice with `soffice` on PATH for page-numbered Word imports. DOCX has a Python fallback, and legacy DOC can use `antiword`.
- Obtain a local [Bonsai-8B GGUF](https://huggingface.co/prism-ml/Bonsai-8B-gguf) and a Bonsai-compatible [llama.cpp server](https://github.com/ggml-org/llama.cpp). Check that the server accepts the flags used in [run.sh](run.sh).

The commands below run from the repository root. Install persistent dependencies before testing or launching.

```sh
uv venv --python 3.12
uv pip install -r requirements.txt
```

### 2. Download the search models

The first-time download needs internet access. The app loads the models from disk during normal operation.

```sh
uvx --from huggingface_hub hf download FrontiersMind/EmbeddingNandi-150M \
  --revision 7bbb72aff9193062c55556adeee631f0c3057c93 \
  --local-dir data/EmbeddingNandi-150M

uvx --from huggingface_hub hf download Qwen/Qwen3-Reranker-0.6B \
  --revision e61197ed45024b0ed8a2d74b80b4d909f1255473 \
  --local-dir data/Qwen3-Reranker-0.6B
```

### 3. Start Folio

Replace the paths below with the installed server executable and the downloaded GGUF.

```sh
export LLAMA_SERVER="/absolute/path/to/llama-server"
export MODEL_PATH="/absolute/path/to/Bonsai-8B.gguf"
./run.sh
```

The launcher generates a local `.env` on first start, runs Docker Compose, waits for the inference health check on port 8117, and starts Folio on port 8107. Keep this terminal open. Use Ctrl+C to stop Folio and llama.cpp. Run `docker compose stop` to stop Langfuse and PostgreSQL while retaining their data.

| Setting | Default | Purpose |
| --- | --- | --- |
| `MODEL_PATH` | `$BONSAI_DIR/models/Bonsai-8B.gguf` | Generator weights |
| `LLAMA_SERVER` | `$BONSAI_DIR/bin/mac/llama-server` | Compatible llama.cpp executable |
| `NANDI_DIR` | `data/EmbeddingNandi-150M` | Embedding snapshot |
| `RERANKER_DIR` | `data/Qwen3-Reranker-0.6B` | Reranker snapshot |
| `OCR_LANG` | `eng` | Tesseract language, for example `eng+hin` with both packs installed |
| `FOLIO_DATA` | `data/` | Directory for Folio's SQLite database |
| `FOLIO_PORT` | `8107` | Local chat port |

### 4. Index a file and check the citation

Create a small fixture in a temporary directory.

```sh
folio_sample_dir=$(mktemp -d)
printf '%s\n' 'The Library Help Desk rehearsal starts at 10:30 on Tuesday.' \
  > "$folio_sample_dir/Folio Demo.txt"
```

1. Open [Folio](http://127.0.0.1:8107) and select **Add documents**. Upload `Folio Demo.txt`.
2. Wait for **Indexed 1 passages**, then ask **When does the Library Help Desk rehearsal start?**
3. Confirm the answer says **10:30 on Tuesday**. Expand the `Folio Demo.txt · Whole file` citation and check the excerpt.
4. Rate the answer with a thumb button. Open **New chat**, then reopen the original conversation from **Chat history** to check persistence.
5. Ask a question about an unrelated subject to check how Folio handles insufficient evidence.

### 5. Inspect Langfuse traces

Open [Langfuse](http://localhost:3107), sign in as `reader@folio.local`, and select **Folio → Traces**. Read the generated dashboard password locally with `sed -n 's/^LF_PASSWORD=//p' .env`. A trace includes the question, answer, citations, model names, and reranking scores for cited passages. Votes appear as `reader-feedback` scores.

## Architecture

![Folio architecture diagram with three local flows for document indexing, hybrid search and cited answers, and Langfuse feedback.](assets/folio-architecture.png)

See [Model and storage](#model-and-storage) for parameter counts, weight formats, file sizes, and context limits.

```text
Upload → extract / OCR → adaptive chunks → Nandi vectors + SQLite FTS5
Question → BM25 + Nandi cosine search → rank fusion → Qwen reranker
         → Bonsai via llama.cpp → answer + source numbers → cited chat
         → SQLite event queue → local Langfuse → PostgreSQL
```

| File | Responsibility |
| --- | --- |
| [app.py](app.py) | Flask routes, indexing, chat history, citations, feedback export |
| [rag.py](rag.py) | Format extraction, Tesseract OCR, adaptive chunking, Nandi embeddings |
| [hybrid.py](hybrid.py) | FTS5/BM25, cosine ranking, and rank fusion |
| [reranker.py](reranker.py) | Qwen relevance scores and selection of up to five excerpts |
| [static/](static/) | Browser UI for uploads, chat, citations, and feedback |
| [compose.yaml](compose.yaml) | Local Langfuse and PostgreSQL services |

## Local components

| Stage | Implementation |
| --- | --- |
| PDF | pypdf extracts each physical page. Image-only pages and images with short text overlays use Poppler and Tesseract OCR. |
| Scanned images | Pillow opens PNG, JPEG, and TIFF files and applies orientation metadata. Tesseract reads each frame locally. Multi-page TIFFs retain page numbers. OCR defaults to English. Set `OCR_LANG` before launch to select installed Tesseract language packs. |
| Word | Headless LibreOffice renders DOC and DOCX to a temporary PDF so citations can use rendered page numbers. Pagination can vary with fonts. Without LibreOffice, python-docx reads DOCX paragraphs and tables with section/block locations. Legacy DOC fallback requires antiword. |
| Text and Markdown | UTF-8 or BOM-marked UTF-16 with paragraph locations. |
| Chunking | TXT up to 512 Nandi tokens stays whole. Larger TXT and Markdown use line ranges and detected headings. PDFs, scans, and rendered Word keep their page numbers. The parser groups prose and lists by section, isolates fenced code and table blocks, and splits oversized blocks by sentence, row, or line. A single oversized unit falls back to 320-token windows with 32-token overlap. |
| Embeddings | Local FrontiersMind/EmbeddingNandi-150M through PyTorch. Queries and documents use their respective model prompts, masked mean pooling, and 768-dimensional unit vectors. |
| Retrieval | SQLite FTS5/BM25 searches passage text, headings, filenames, and titles across the library. Nandi supplies semantic document and passage rankings. Weighted reciprocal rank fusion combines both candidate sets, favors literal identifiers in keyword search, and reserves shortlist positions for each method. Exact document IDs scope both searches. Qwen3-Reranker-0.6B scores up to 12 candidate excerpts against the question; the five highest-ranked excerpts go to Bonsai. Equal scores preserve hybrid order. |
| Generation | Bonsai sees the retrieved passages and up to two previous turns. llama.cpp constrains the response to JSON with valid source numbers. The server resolves these to stored source metadata. Citation selection and answer correctness still depend on the model. |
| History | SQLite stores turns, cited excerpts, and votes in `data/folio.sqlite3`. Reimporting identical bytes skips duplicate indexing. |
| Observability | Each answer queues a trace with question, answer, model, citations, and chat session. Votes become a numeric Langfuse score named `reader-feedback` (up = 1, down = 0). Changing a vote updates the same score. SQLite holds pending events across restarts while Langfuse is offline. |

## Model and storage

| Role | Default model | Parameters | Weight format | File on disk | Published context | Folio setting |
| --- | --- | ---: | --- | ---: | ---: | --- |
| Answer generation | [Bonsai-8B](https://huggingface.co/prism-ml/Bonsai-8B-gguf) | 8.19B | 1-bit Q1_0 GGUF | 1.16 GB | 65,536 tokens | 8,192-token context, up to 550 output tokens per answer |
| Embeddings | [EmbeddingNandi-150M](https://huggingface.co/FrontiersMind/EmbeddingNandi-150M) | 146M | BF16 Safetensors | 292 MB | 16,384 tokens | Document windows of up to 2,048 text tokens with 128-token overlap |
| Reranking | [Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) | 0.6B | BF16 Safetensors | 1.19 GB | 32K tokens | 2,048 tokens per formatted question–passage pair |

Folio's [llama.cpp launcher](run.sh) sets the generation context, which is shared by the prompt, history, retrieved excerpts, and generated answer. Nandi's document window size in [rag.py](rag.py) counts text before adding the embedding prompt. The reranker in [reranker.py](reranker.py) preserves its scoring suffix when truncating long pairs.

The three model files total about **2.64 GB** on disk in decimal units. Tokenizer and configuration files for the Safetensors models, Python dependencies, Docker images, and indexed documents take additional disk space. Runtime memory also depends on the device and context settings.

Folio loads the existing 1-bit Bonsai-8B GGUF directly from `~/Desktop/Learning/Claude/PrismML/Bonsai-demo/models/Bonsai-8B.gguf` with that project's `bin/mac/llama-server`. Set `BONSAI_DIR` if the project moves. To select a different downloaded model, set `MODEL_PATH` and, if needed, `LLAMA_SERVER` before starting Folio.

Folio loads Nandi from `data/EmbeddingNandi-150M` (model revision `7bbb72aff9193062c55556adeee631f0c3057c93`). Set `NANDI_DIR` to move this local copy. Include its weights, tokenizer, configuration, prompt definitions, and model Python files. Folio converts existing indexes from saved passages before accepting requests, resumes after interruption, and retains citation locations.

The reranker loads the local Hugging Face snapshot at `data/Qwen3-Reranker-0.6B` (revision `e61197ed45024b0ed8a2d74b80b4d909f1255473`). Set `RERANKER_DIR` to move it. It uses the model’s query/document template and normalized yes/no logits. Langfuse records the reranker ID and the relevance scores for cited passages.

### Why EmbeddingNandi-150M?

Nandi combines a 292 MB weight file with support for English, 13 Indic languages, and romanized text such as Hinglish. Its 16,384-token input capacity gives document-level semantic search room to represent longer sections. At a similar parameter count, [Granite Embedding English R2](https://huggingface.co/ibm-granite/granite-embedding-english-r2) supports 8,192 tokens and is trained for English. [Multilingual E5 Small](https://huggingface.co/intfloat/multilingual-e5-small) covers a wider set of languages and caps inputs at 512 tokens.

Folio uses Nandi's 768-dimensional vectors to match meaning, BM25 to match exact terms, and page or line metadata to cite specific passages. It embeds both shorter passages and 2,048-token document windows. The model's language coverage and context capacity explain the choice. Relative retrieval quality on a given library depends on its documents and queries.


The app retains extracted passages and vectors. Uploaded originals and temporary renderings are discarded after indexing. For backup, preserve `data/`, `.env`, and the Compose PostgreSQL volume `fdp_logs`. The deliberately small Langfuse **2.95.11** deployment uses PostgreSQL for both traces and scores. The app, inference, and dashboard listen on loopback. This workspace is intended for one trusted local user.

Upstream projects include [llama.cpp](https://github.com/ggml-org/llama.cpp), [Bonsai](https://huggingface.co/prism-ml), [EmbeddingNandi-150M](https://huggingface.co/FrontiersMind/EmbeddingNandi-150M), and [Langfuse](https://github.com/langfuse/langfuse).


## Verification and troubleshooting

```sh
.venv/bin/python -m unittest -v test_search
curl -fsS http://127.0.0.1:8117/health
curl -fsS http://127.0.0.1:8107/api/state
docker compose ps
```

- **Startup stops before the UI opens.** Check the executable and GGUF paths, confirm port 8117 is free, and read `data/llama.log`.
- **The library loads but answers fail.** Check both local model directories and confirm that the llama.cpp health endpoint responds.
- **A scan misses text.** Confirm the installed OCR language. OCR currently covers image-only pages and pages with fewer than 20 selectable words plus embedded images. A mixed page with a longer text layer may omit text inside images. Check exact codes and numbers against the original.
- **Votes remain pending.** Check Docker Compose and the local Langfuse health endpoint at `http://localhost:3107/api/public/health`. Folio retries queued events.
- **Changing embedding models.** Create a separate data directory and reindex the source files so stored and query vectors use the same encoder.

The repository contains application source and regression tests. Local model weights, credentials, library data, demo videos, and recordings stay on the workstation.
