"""The whole pipeline, from a PDF to a printed answer."""

import pytest

import main


@pytest.fixture
def index_path(make_pdf, tmp_path):
    make_pdf("handbook.pdf", [
        "The office is open from eight until six on weekdays.",
        "Employees receive 25 days of paid vacation per year.",
    ])
    path = tmp_path / "index" / "store.npz"
    main.ingest(tmp_path, path)
    return path


def test_without_a_key_it_prints_the_right_passage_and_page(index_path, monkeypatch, capsys):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    main.ask("How much vacation do I get?", index_path=index_path)
    output = capsys.readouterr().out
    assert "25 days of paid vacation" in output
    assert "[1] handbook.pdf, page 2" in output


def test_with_a_key_the_best_passage_goes_to_the_llm(index_path, monkeypatch, capsys):
    prompts = []
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setattr(main, "generate", lambda rules, prompt: prompts.append(prompt) or "25 [1]")
    main.ask("How much vacation do I get?", top_k=1, index_path=index_path)
    assert "25 days of paid vacation" in prompts[0]
    assert "office is open" not in prompts[0]
    assert "25 [1]" in capsys.readouterr().out


def test_asking_before_ingesting_explains_what_to_do(tmp_path):
    with pytest.raises(ValueError, match="python main.py ingest"):
        main.ask("Anything?", index_path=tmp_path / "missing.npz")


def test_empty_question_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="empty"):
        main.ask("  ", index_path=tmp_path / "missing.npz")
