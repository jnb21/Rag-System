# RAG Document Q&A: working notes for Claude

Ask questions about your own PDFs; answers come grounded in retrieved passages, shown as sources. Python 3 (developed on 3.14). Public repo; branch `main`. README.md explains the pipeline in detail: read it before larger changes.

## Layout: one folder per RAG stage
- `retrieve/ingest.py`: LlamaIndex loads PDFs from `data/`, `SentenceSplitter(512, overlap 50)`, local embeddings `sentence-transformers/all-MiniLM-L6-v2`, Chroma collection `documents` persisted to `chroma_db/`. `build_index()` wipes and re-ingests; `load_index()` reopens.
- `retrieve/retriever.py`: top-k search (k=3 by default).
- `augment/prompt.py`: grounded prompt; chunks tagged with their source file; model must answer only from context.
- `generate/llm.py`: Claude via LangChain (`MODEL` constant, Haiku 4.5). Without `ANTHROPIC_API_KEY` it returns the top passage (extractive fallback), so everything runs offline.
- `frontend/app.py`: Streamlit UI (upload PDFs, "Process documents" replaces the indexed set, "Sources used" panel). Theme in `.streamlit/config.toml`.
- `main.py`: CLI walkthrough of all three stages on one sample question.

## Commands
- Setup: `python -m venv venv && source venv/bin/activate && pip install -r requirements.txt`
- Web app: `streamlit run frontend/app.py`
- CLI: `python main.py`
- No test suite and no linter configured.

## Rules
- `data/*` and `chroma_db/` are git-ignored on purpose (uploaded PDFs may be confidential). Never commit them, and never read user PDFs unless asked.
- Embeddings stay local; only the question and retrieved chunks go to the LLM. Keep that property.
- `requirements.txt` is a full pinned freeze (includes torch); add new deps deliberately, not with a fresh freeze.
- Keep the three-stage folder split: new logic goes in the stage it belongs to.
