"""Ask questions about your PDFs.

python main.py ingest            read the PDFs in data/ and build the index
python main.py ask "question"    answer a question from the index
"""

import argparse
import os
import sys
from pathlib import Path

from openai import OpenAIError

from level1_load.loader import load_folder
from level2_chunk.chunker import chunk_pages
from level3_embed.embedder import embed
from level4_store.store import VectorStore
from level5_generate.llm import generate
from level5_generate.prompt import INSTRUCTIONS, build_prompt

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
INDEX_PATH = ROOT / "index" / "store.npz"


def ingest(data_dir=DATA_DIR, index_path=INDEX_PATH):
    """Levels 1 to 4: PDFs -> pages -> chunks -> vectors -> saved index."""
    pages = load_folder(data_dir)
    chunks = chunk_pages(pages)
    vectors = embed([chunk.text for chunk in chunks])
    VectorStore(chunks, vectors).save(index_path)
    files = len({page.source for page in pages})
    print(f"Indexed {files} PDF(s): {len(pages)} pages, {len(chunks)} chunks.")


def ask(question, top_k=3, index_path=INDEX_PATH):
    """Embed the question, find the closest chunks, and answer from them."""
    if not question.strip():
        raise ValueError("The question is empty")
    if not Path(index_path).exists():
        raise ValueError("No index yet. Put PDFs in data/ and run: python main.py ingest")

    results = VectorStore.load(index_path).search(embed([question])[0], top_k)
    chunks = [chunk for chunk, _ in results]

    if os.environ.get("OPENAI_API_KEY"):
        print(generate(INSTRUCTIONS, build_prompt(question, chunks)))
    else:
        print("(OPENAI_API_KEY is not set, so here is the closest passage.)\n")
        print(chunks[0].text)

    print("\nSources:")
    for number, (chunk, score) in enumerate(results, start=1):
        print(f"  [{number}] {chunk.source}, page {chunk.page} (similarity {score:.2f})")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Ask questions about your PDFs.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("ingest", help="read the PDFs in data/ and build the index")
    ask_parser = commands.add_parser("ask", help="answer a question from the index")
    ask_parser.add_argument("question")
    ask_parser.add_argument("--top-k", type=int, default=3, help="passages to use (default 3)")
    args = parser.parse_args(argv)

    try:
        if args.command == "ingest":
            ingest()
        else:
            ask(args.question, args.top_k)
    except (ValueError, RuntimeError, OpenAIError) as error:
        sys.exit(f"Error: {error}")


if __name__ == "__main__":
    main()
