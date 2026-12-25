# Simple RAG for PDFs

Ask questions about your own PDFs and get answers grounded in them, with the file and page each answer came from.

There is no RAG framework and no vector database: each level is a short file you can read from top to bottom.

```
PDFs -> level1_load -> level2_chunk -> level3_embed -> level4_store
                                                            |
question -> level3_embed -> search level4_store -> level5_generate -> answer
```

| Level | Job |
|---|---|
| `level1_load/` | PDF to text, page by page (`pypdf`) |
| `level2_chunk/` | Pages to 150-word chunks that overlap by 30 words |
| `level3_embed/` | Text to vectors, on your machine (`all-MiniLM-L6-v2`) |
| `level4_store/` | Save the vectors to one file and search them (`numpy`) |
| `level5_generate/` | Build a prompt from the best chunks and answer with OpenAI |

## Run it

Requires Python 3 (developed on 3.14).

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
export OPENAI_API_KEY=...   # optional

# put your PDFs in data/, then:
python main.py ingest
python main.py ask "How many vacation days do I get?"
```

Run `ingest` again whenever the PDFs change; it replaces the index. The first run downloads the embedding model (about 90 MB). Without an API key, `ask` prints the closest passage instead of a written answer.

Run the tests with `python -m pytest`. They need no API key.

## Good to know

- **Privacy.** Embedding happens on your machine. Only the question and the retrieved chunks go to OpenAI, and only when a key is set. `data/` and `index/` are git-ignored.
- **Chunk size.** The embedding model reads at most 256 tokens and ignores the rest, so chunks are kept below that.
- **Search is exact.** Every chunk is compared with the question, which is fast for thousands of chunks. Millions would need a vector database.
- **Limits.** Scanned PDFs are skipped because there is no OCR. Tables lose their layout. The embedding model works best in English.

The previous LlamaIndex/Chroma version is at commit `a1dbaae`.
