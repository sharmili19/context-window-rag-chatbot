"""End-to-end UI flow tests using Streamlit's AppTest with the network services faked.

Groq, Ollama and the image API are replaced; everything else (routing, retrieval,
ChromaDB, SQLite, rendering) is the real code.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture()
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("CHROMA_PATH", str(tmp_path / "chroma"))
    monkeypatch.setenv("CHAT_DB_PATH", str(tmp_path / "chats.db"))
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key_value")
    monkeypatch.chdir(tmp_path)
    for mod in ("rag", "config", "app"):
        sys.modules.pop(mod, None)

    import streamlit as st
    st.cache_resource.clear()
    st.cache_data.clear()

    import groq_client, images, rag, web
    from tests.test_backend import SAMPLE_HTML, fake_embed, make_docx

    monkeypatch.setattr(rag, "_ollama_embeddings", fake_embed)
    calls = {"prompts": [], "image_queries": []}

    class FakeClient:
        def __init__(self, *a, **k): pass
        def stream_chat_completion(self, messages, model, max_tokens, temperature):
            calls["prompts"].append(messages[-1]["content"])
            yield "Answer part one. "
            yield "See source [1] and bogus [9]."
        def chat_completion(self, messages, model, max_tokens, temperature):
            return "What else does it cover?\nHow is it structured?\nWhy does it matter?"

    monkeypatch.setattr(groq_client, "GroqChatClient", FakeClient)

    def fake_search(query, provider, key, count=8, verify=True):
        calls["image_queries"].append(query)
        return [images.ImageResult("Golden Retriever", "https://x/t.jpg", "https://x/f.jpg",
                                   "https://x/page", "Ann", "CC BY 2.0", "Openverse")]
    monkeypatch.setattr(images, "search_images", fake_search)
    monkeypatch.setattr(web, "load_webpage", lambda url, timeout=15, max_mb=5: web.extract_page(url, SAMPLE_HTML))

    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.calls = calls
    at.docx = make_docx()
    return at


def texts(at):
    return [" ".join(x.value for x in m.markdown) for m in at.chat_message]


def send(at, text):
    at.chat_input[0].set_value(text).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_startup_shows_welcome_and_no_exception(app):
    app.run()
    assert not app.exception
    assert any("Ask anything" in m.value for m in app.markdown)
    assert len(app.chat_input) == 1


def test_general_question_streams_cleans_citations_and_persists(app):
    app.run()
    send(app, "Explain machine learning")
    joined = " ".join(texts(app))
    assert "Answer part one." in joined
    assert [b.label for b in app.button if b.label.endswith("?")]    # follow-up suggestions rendered
    assert len(app.calls["prompts"]) == 1 and "SOURCE EXCERPTS" not in app.calls["prompts"][0]
    # "restart": brand-new session over the same database keeps the conversation
    from streamlit.testing.v1 import AppTest
    again = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert "Answer part one." in " ".join(texts(again))


def test_url_then_followups_use_website_sources(app):
    app.run()
    send(app, "https://example.com/drones What is this website about?")
    prompt = app.calls["prompts"][-1]
    assert "SOURCE EXCERPTS" in prompt and "twenty minutes" in prompt and "Menu item" not in prompt
    assert any("Sources (" in e.label for e in app.expander)
    last = texts(app)[-1]
    assert "[1]" in last and "[9]" not in last                      # invented citation numbers are stripped
    send(app, "How long does the battery last?")
    assert "SOURCE EXCERPTS" in app.calls["prompts"][-1]
    send(app, "Explain recursion in programming")     # unrelated => general, not forced through RAG
    assert "SOURCE EXCERPTS" not in app.calls["prompts"][-1]


def test_image_request_renders_gallery_and_never_calls_llm(app):
    app.run()
    before = len(app.calls["prompts"])
    send(app, "Show me a picture of a Golden Retriever")
    assert app.calls["image_queries"] == ["a Golden Retriever"]
    assert len(app.calls["prompts"]) == before
    assert any("Golden Retriever" in c.value for c in app.caption) or any("Golden Retriever" in m.value for m in app.markdown)


def test_document_mode_without_documents_explains_instead_of_inventing(app):
    app.run()
    app.selectbox(key="answer_mode").select("Documents").run()
    send(app, "What does the document say about batteries?")
    assert "no documents" in " ".join(texts(app)).lower()
    assert app.calls["prompts"] == []


def test_new_chat_delete_and_isolation(app):
    app.run()
    send(app, "Hello there")
    first = app.session_state.chat_id
    [b for b in app.button if b.label == "New chat"][0].click().run()
    assert app.session_state.chat_id != first
    assert any("Ask anything" in m.value for m in app.markdown)
    [b for b in app.button if b.key == f"del_{first}"][0].click().run()
    assert not app.exception
    from store import ChatStore
    assert ChatStore(os.environ["CHAT_DB_PATH"]).chat_exists(first) is False


def test_groq_error_shows_retry_and_retry_recovers(app, monkeypatch):
    import groq_client
    from groq_client import GroqClientError
    app.run()
    good = groq_client.GroqChatClient

    class Boom:
        def __init__(self, *a, **k): pass
        def stream_chat_completion(self, *a, **k):
            raise GroqClientError("Groq API rate limit reached. Please wait a moment and try again.")
            yield

    monkeypatch.setattr(groq_client, "GroqChatClient", Boom)
    send(app, "Tell me a fact")
    assert any("rate limit" in e.value for e in app.error)          # never a blank response
    monkeypatch.setattr(groq_client, "GroqChatClient", good)
    [b for b in app.button if b.label == "Retry"][0].click().run()
    assert not app.exception and "Answer part one." in " ".join(texts(app))
    assert not any("rate limit" in e.value for e in app.error)


def test_regenerate_replaces_last_answer(app):
    app.run()
    send(app, "Say something")
    n = len(app.calls["prompts"])
    [b for b in app.button if b.label == "Regenerate"][0].click().run()
    assert not app.exception and len(app.calls["prompts"]) == n + 1
    assert sum("Answer part one." in t for t in texts(app)) == 1


def test_page_question_uses_exact_page_and_compare_uses_both_sources(app):
    app.run()
    from tests.test_backend import make_pdf, SAMPLE_HTML
    import loaders, web
    from rag import KnowledgeBase
    chat_id = app.session_state.chat_id
    kb = KnowledgeBase(path=os.environ["CHROMA_PATH"], embed_fn=__import__("tests.test_backend", fromlist=["fake_embed"]).fake_embed)
    kb.add_source(chat_id, "document", "ai.pdf", "h", loaders.extract_segments("ai.pdf", make_pdf()))
    page = web.extract_page("https://example.com/drones", SAMPLE_HTML)
    kb.add_source(chat_id, "website", page.url, "w", page.segments, url=page.url)
    app.run()
    send(app, "Explain page 2 of my uploaded PDF")
    prompt = app.calls["prompts"][-1]
    assert "machine learning" in prompt and "search algorithms" not in prompt and "p. 2" in prompt
    send(app, "Compare my PDF with this website")
    prompt = app.calls["prompts"][-1]
    assert "(Document:" in prompt and "(Website:" in prompt
