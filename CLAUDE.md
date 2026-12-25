# Simple RAG for PDFs: working notes for Claude

Ask questions about your own PDFs; answers come grounded in retrieved passages, shown as sources. Python 3 (developed on 3.14). Public repo; branch `main`.

## Layout: one folder per level
- `level1_load/`: PDF to text per page (pypdf).
- `level2_chunk/`: pages to overlapping word chunks.
- `level3_embed/`: local embeddings, `sentence-transformers/all-MiniLM-L6-v2`.
- `level4_store/`: NumPy vector store saved to `index/`.
- `level5_generate/`: grounded prompt and OpenAI call.
- `main.py`: CLI connecting the levels. `tests/`: one test file per level.

## Commands
- Setup: `python -m venv venv && source venv/bin/activate && pip install -r requirements.txt`
- Tests: `python -m pytest`
- No linter configured.

## Rules
- `data/*` and `index/` are git-ignored on purpose (PDFs may be confidential). Never commit them, and never read user PDFs unless asked.
- Embeddings stay local; only the question and retrieved chunks go to the LLM. Keep that property.
- No RAG framework or vector database: each step should stay readable in this repo.
- `requirements.txt` lists pinned direct dependencies only; add new ones deliberately.
- New logic goes in the level it belongs to.
