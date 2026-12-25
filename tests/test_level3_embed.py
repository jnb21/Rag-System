"""Uses the real model; the first run downloads it (about 90 MB)."""

import numpy as np

from level2_chunk.chunker import CHUNK_WORDS
from level3_embed.embedder import _model, embed


def test_vectors_have_length_one():
    vectors = embed(["hello", "a longer piece of text"])
    assert vectors.shape == (2, 384)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, rtol=1e-5)


def test_similar_meaning_scores_higher_than_unrelated():
    question, related, unrelated = embed([
        "How many vacation days do I get?",
        "Employees receive 25 days of paid leave per year.",
        "The engine uses four cylinders.",
    ])
    assert question @ related > question @ unrelated


def test_a_full_chunk_of_prose_fits_in_the_model():
    sentence = "Employees must submit their travel expenses within thirty days of returning. "
    text = " ".join((sentence * 50).split()[:CHUNK_WORDS])
    model = _model()
    assert len(model.tokenizer(text)["input_ids"]) <= model.max_seq_length
