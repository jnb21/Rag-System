# Simple RAG for PDFs

Ask questions about your own PDFs and get answers grounded in them.

The project is being rebuilt from scratch without a RAG framework or a vector database, one folder per level:

| Level | Job |
|---|---|
| `level1_load/` | PDF to text, page by page |
| `level2_chunk/` | Pages to overlapping chunks |
| `level3_embed/` | Text to vectors, on your machine |
| `level4_store/` | Save the vectors and search them |
| `level5_generate/` | Build a prompt and answer with OpenAI |

The previous LlamaIndex/Chroma version is at commit `a1dbaae`.
