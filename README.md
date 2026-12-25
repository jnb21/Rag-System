# RAG Document Q&A

Ask questions about your own PDFs and get answers grounded in them, with the passages each answer came from.

The project is split into the three stages of retrieval-augmented generation (RAG), one folder each:

```
PDFs ──► retrieve/  chunk, embed, store, search   (LlamaIndex + Chroma)
              │
              ▼  top 3 chunks
         augment/   build a grounded prompt
              │
              ▼
         generate/  answer with Claude             (LangChain)
```

## How it works

1. **Ingest** (`retrieve/ingest.py`): LlamaIndex loads every PDF in `data/`, splits it into 512-token chunks with a 50-token overlap, and embeds each chunk locally with `sentence-transformers/all-MiniLM-L6-v2`. The vectors go into a Chroma collection persisted to `chroma_db/`, so the index survives restarts.
2. **Retrieve** (`retrieve/retriever.py`): the question is embedded the same way and the 3 most similar chunks are returned with their scores.
3. **Augment** (`augment/prompt.py`): the chunks, each tagged with its source file, are joined into one context block. The prompt tells the model to answer only from that context and to say so when the answer isn't there.
4. **Generate** (`generate/llm.py`): the prompt goes to Claude (`claude-haiku-4-5`) through LangChain. Without an `ANTHROPIC_API_KEY`, it returns the most relevant passage instead (an extractive fallback), so the app still works offline.

## Run it

Requires Python 3 (developed on 3.14).

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Optional: enables generated answers (otherwise the extractive fallback is used)
export ANTHROPIC_API_KEY=...
```

**Web app** (upload PDFs in the browser, then ask questions):

```bash
streamlit run frontend/app.py
```

Each "Process documents" replaces the previously indexed set. Answers come with a "Sources used" panel showing each chunk's file, similarity score and text.

**Command-line walkthrough** (indexes the PDFs already in `data/` and answers one sample question, printing each stage):

```bash
python main.py
```

## Project structure

```
retrieve/   ingest.py (load, chunk, embed, store)  retriever.py (top-k search)
augment/    prompt.py (grounded prompt with source tags)
generate/   llm.py (Claude via LangChain, extractive fallback)
frontend/   app.py (Streamlit UI)
main.py     end-to-end walkthrough of the three stages
data/       your PDFs (git-ignored)
chroma_db/  the persisted index (git-ignored)
```

## Design notes

- **Local embeddings.** MiniLM runs on your machine, so documents are never sent anywhere to be embedded. Only the retrieved chunks and the question reach the LLM, and only when an API key is set.
- **Uploads stay out of git.** `data/*` and `chroma_db/` are ignored, since uploaded documents may be confidential.
- **Answers are checkable.** Every answer shows the chunks behind it, and the prompt forbids answering beyond them.

## History

The first version was built from scratch to learn how retrieval works: word chunking, hashed embeddings, an in-memory vector store and top-k cosine-similarity search, using only Python's standard library, with answers from Claude through the `anthropic` SDK (commits `3c1a40c` to `26c675b`). It was then rebuilt on LlamaIndex, Chroma and LangChain (`cc408df`).
