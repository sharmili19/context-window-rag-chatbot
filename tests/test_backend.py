"""Tests for the multimodal backend: loaders, web safety, RAG store, router, images, chat store."""

from __future__ import annotations

import hashlib
import io
import math
import re

import pytest

import images
import web
from loaders import DocumentError, chunk_segments, extract_segments, Segment
from rag import KnowledgeBase, format_location
from router import (
    KIND_GENERAL, KIND_IMAGE_GENERATE, KIND_IMAGE_SEARCH, KIND_RAG,
    MODE_AUTO, MODE_IMAGES, MODE_WEBSITES, route_message,
)
from store import ChatStore

DIM = 256


def fake_embed(texts):
    """Deterministic bag-of-words embedding so retrieval can be tested without Ollama."""
    out = []
    for text in texts:
        vec = [0.0] * DIM
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        out.append([v / norm for v in vec])
    return out


# ------------------------------------------------------------------ loaders
def make_docx() -> bytes:
    from docx import Document
    doc = Document()
    doc.add_heading("Neural Networks", level=1)
    doc.add_paragraph("A neural network learns weights by backpropagation.")
    doc.add_heading("Transformers", level=1)
    doc.add_paragraph("Transformers use self attention to model sequences.")
    buf = io.BytesIO(); doc.save(buf); return buf.getvalue()


def make_pptx() -> bytes:
    from pptx import Presentation
    prs = Presentation()
    for title in ("Intro to drones", "Battery life"):
        slide = prs.slides.add_slide(prs.slide_layouts[5])
        slide.shapes.title.text = title
    buf = io.BytesIO(); prs.save(buf); return buf.getvalue()


def make_pdf() -> bytes:
    objs = []
    def page_stream(text):
        return f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    pages = ["Chapter one covers search algorithms.", "Chapter three explains machine learning."]
    body = b"%PDF-1.4\n"; offsets = []
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>",
               b"<< /Type /Pages /Kids [3 0 R 5 0 R] /Count 2 >>"]
    objects.append(b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 7 0 R >> >> >>")
    s = page_stream(pages[0]); objects.append(b"<< /Length %d >>\nstream\n" % len(s) + s + b"\nendstream")
    objects.append(b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 6 0 R /Resources << /Font << /F1 7 0 R >> >> >>")
    s = page_stream(pages[1]); objects.append(b"<< /Length %d >>\nstream\n" % len(s) + s + b"\nendstream")
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    for i, obj in enumerate(objects, start=1):
        offsets.append(len(body)); body += b"%d 0 obj\n" % i + obj + b"\nendobj\n"
    xref = len(body)
    body += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for off in offsets:
        body += b"%010d 00000 n \n" % off
    body += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF" % (len(objects) + 1, xref)
    return body


def test_pdf_keeps_page_numbers():
    segs = extract_segments("ai.pdf", make_pdf())
    assert [s.page for s in segs] == [1, 2]
    assert "machine learning" in segs[1].text


def test_docx_sections_and_pptx_slides():
    segs = extract_segments("a.docx", make_docx())
    assert {s.section for s in segs} == {"Neural Networks", "Transformers"}
    slides = extract_segments("a.pptx", make_pptx())
    assert [s.page for s in slides] == [1, 2] and slides[1].section == "Slide 2"


def test_csv_and_txt():
    segs = extract_segments("d.csv", b"name,age\nAnn,30\nBob,25\n")
    assert any("name: Ann; age: 30" in s.text for s in segs)
    assert extract_segments("n.txt", "héllo world".encode("utf-8"))[0].text == "héllo world"


@pytest.mark.parametrize("name,data", [
    ("x.exe", b"abc"), ("empty.txt", b""), ("bad.pdf", b"not a pdf"),
    ("bad.docx", b"not a docx"), ("bad.pptx", b"not a pptx"), ("blank.txt", b"   \n  "),
])
def test_bad_documents_raise_clear_errors(name, data):
    with pytest.raises(DocumentError):
        extract_segments(name, data)


def test_size_limit():
    with pytest.raises(DocumentError, match="larger"):
        extract_segments("big.txt", b"a" * (2 * 1024 * 1024), max_mb=1)


def test_chunking_preserves_metadata_and_overlap():
    text = ". ".join(f"Sentence number {i} about topic" for i in range(200))
    chunks = chunk_segments([Segment(text=text, page=7, section="Page 7")], chunk_size=300, overlap=50)
    assert len(chunks) > 3 and all(c.page == 7 and len(c.text) <= 300 for c in chunks)


# ------------------------------------------------------------------ web safety
@pytest.mark.parametrize("url", [
    "http://localhost/", "http://127.0.0.1/", "http://10.0.0.5/", "http://192.168.1.1/",
    "http://169.254.169.254/latest/meta-data/", "http://[::1]/", "http://0.0.0.0/",
    "ftp://example.com/", "file:///etc/passwd", "http://user:pw@example.com/", "http://example.com:22/",
])
def test_ssrf_and_bad_urls_blocked(url):
    with pytest.raises(web.UrlError):
        web.validate_url(url)


def test_redirect_to_private_address_is_blocked(monkeypatch):
    monkeypatch.setattr(web, "validate_url", lambda u: web.validate_url.__wrapped__(u) if False else (
        u if "public.test" in u else (_ for _ in ()).throw(web.UrlError("blocked"))))

    class Resp:
        status_code = 302
        headers = {"Location": "http://169.254.169.254/"}
        def __enter__(self): return self
        def __exit__(self, *a): return False

    class Sess:
        def get(self, *a, **k): return Resp()

    with pytest.raises(web.UrlError):
        web.fetch_html("http://public.test/", session=Sess())


SAMPLE_HTML = """<html><head><title>Drone Guide</title></head><body>
<nav><a href='/'>Home</a><a href='/x'>Menu item that must vanish</a></nav>
<div class="advertisement">BUY NOW cheap pills advert</div>
<article><h1>Drone Guide</h1><p>Drones are unmanned aircraft used for photography and delivery.</p>
<h2>Batteries</h2><p>Lithium polymer batteries give roughly twenty minutes of flight time.</p></article>
<script>alert('x')</script><footer>Copyright footer junk</footer></body></html>"""


def test_extraction_removes_noise_and_keeps_sections():
    page = web.extract_page("https://example.com/drones", SAMPLE_HTML)
    assert page.title == "Drone Guide"
    for junk in ("BUY NOW", "Menu item", "alert", "Copyright footer"):
        assert junk not in page.text
    assert {s.section for s in page.segments} == {"Drone Guide", "Batteries"}
    assert "twenty minutes" in page.text


def test_empty_page_raises():
    with pytest.raises(web.UrlError):
        web.extract_page("https://e.com", "<html><body><div id='app'></div></body></html>")


def test_find_urls():
    assert web.find_urls("see https://a.com/x, and (https://b.org).") == ["https://a.com/x", "https://b.org"]


# ------------------------------------------------------------------ knowledge base
@pytest.fixture()
def kb(tmp_path):
    return KnowledgeBase(path=str(tmp_path / "chroma"), embed_fn=fake_embed)


def test_hybrid_retrieval_isolation_dedup_delete(kb):
    doc = extract_segments("ai.pdf", make_pdf())
    r1 = kb.add_source("chatA", "document", "ai.pdf", "h1", doc)
    assert r1["status"] == "indexed" and r1["chunks"] >= 2
    assert kb.add_source("chatA", "document", "ai.pdf", "h1", doc)["status"] == "duplicate"
    page = web.extract_page("https://example.com/drones", SAMPLE_HTML)
    kb.add_source("chatA", "website", "https://example.com/drones", "w1", page.segments, url=page.url)

    hits = kb.search("machine learning chapter three", "chatA", ["document"], top_k=2)
    assert hits[0]["page"] == 2 and "p. 2" in format_location(hits[0])
    both = kb.search("battery flight time", "chatA", ["document", "website"], top_k=4)
    assert {h["source_type"] for h in both} == {"document", "website"}
    web_hit = kb.search("battery flight time", "chatA", ["website"], top_k=1)[0]
    assert web_hit["section"] == "Batteries" and web_hit["url"].startswith("https://example.com")

    assert kb.search("machine learning", "chatB") == []          # no cross-chat leakage
    assert kb.list_sources("chatB") == []
    assert len(kb.list_sources("chatA")) == 2
    key = [s for s in kb.list_sources("chatA") if s["source_type"] == "document"][0]["source_key"]
    kb.delete_source("chatA", key)
    assert [s["source_type"] for s in kb.list_sources("chatA")] == ["website"]
    kb.delete_chat("chatA")
    assert kb.count("chatA") == 0


def test_failed_embedding_leaves_nothing_behind(tmp_path):
    def boom(texts): raise RuntimeError("ollama down")
    bad = KnowledgeBase(path=str(tmp_path / "c2"), embed_fn=boom)
    with pytest.raises(RuntimeError):
        bad.add_source("c", "document", "a.txt", "h", [Segment(text="hello world " * 20)])
    assert bad.count("c") == 0


def test_max_distance_filters_irrelevant(kb):
    kb.add_source("c", "document", "a.txt", "h", [Segment(text="quantum chromodynamics gluons quarks")])
    assert kb.search("pasta recipe tomato", "c", max_distance=0.5) == []


# ------------------------------------------------------------------ router
def test_router_decisions():
    assert route_message("Explain machine learning").kind == KIND_GENERAL
    r = route_message("Show me a picture of a Golden Retriever")
    assert r.kind == KIND_IMAGE_SEARCH and r.query.lower() == "a golden retriever"
    assert route_message("Find images of mountains").query == "mountains"
    assert route_message("Generate an image of a robot painting").kind == KIND_IMAGE_GENERATE
    assert route_message("Explain machine learning", has_documents=True).strict is False
    r = route_message("What does my uploaded document say about machine learning?", has_documents=True)
    assert r.kind == KIND_RAG and list(r.source_types) == ["document"] and r.strict
    r = route_message("Explain the information from this URL", has_websites=True)
    assert list(r.source_types) == ["website"]
    r = route_message("Compare my PDF with this website", has_documents=True, has_websites=True)
    assert set(r.source_types) == {"document", "website"}
    r = route_message("https://example.com What is this website about?")
    assert r.kind == KIND_RAG and r.urls == ("https://example.com",)
    assert route_message("tell me more about it", previous_source_types=["website"]).source_types == ("website",)
    assert route_message("Explain recursion", mode=MODE_WEBSITES).kind == KIND_RAG
    assert route_message("a cat", mode=MODE_IMAGES).kind == KIND_IMAGE_SEARCH


# ------------------------------------------------------------------ images
def test_subject_extraction_and_relevance():
    assert images.extract_subject("Show me an image of artificial intelligence") == "artificial intelligence"
    assert images.extract_subject("Give me a picture of a flower") == "a flower"
    assert images.is_relevant("golden retriever", "Golden Retrievers playing in a park")
    assert not images.is_relevant("golden retriever", "Sunset over the ocean")
    assert images.is_relevant("flower", "Pink flowers in bloom")


def test_openverse_filters_unrelated_and_verifies(monkeypatch):
    payload = {"results": [
        {"title": "Golden Retriever puppy", "url": "https://x/1.jpg", "thumbnail": "https://x/t1.jpg",
         "creator": "Ann", "license": "by", "license_version": "2.0", "foreign_landing_url": "https://x/p1",
         "tags": [{"name": "dog"}]},
        {"title": "Mountain lake", "url": "https://x/2.jpg", "thumbnail": "https://x/t2.jpg", "tags": []},
        {"title": "Golden retriever broken", "url": "https://x/3.jpg", "thumbnail": "https://x/t3.jpg", "tags": []},
    ]}
    monkeypatch.setattr(images, "_get_json", lambda *a, **k: payload)
    monkeypatch.setattr(images, "_thumbnail_loads", lambda r: "t3" not in r.thumb_url)
    res = images.search_images("golden retriever", provider="openverse")
    assert [r.title for r in res] == ["Golden Retriever puppy"]
    assert res[0].creator == "Ann" and res[0].license == "CC BY 2.0" and res[0].page_url == "https://x/p1"


def test_keyed_providers_require_keys():
    for p in ("pexels", "unsplash", "pixabay"):
        with pytest.raises(images.ImageSearchError, match="IMAGE_SEARCH_API_KEY"):
            images.search_images("cat", provider=p, api_key="")
    with pytest.raises(images.ImageSearchError):
        images.generate_image("a cat", api_key="")


# ------------------------------------------------------------------ chat store
def test_chat_store_persistence(tmp_path):
    path = str(tmp_path / "chats.db")
    s = ChatStore(path)
    cid = s.create_chat()
    s.add_message(cid, "user", "hi")
    mid = s.add_message(cid, "assistant", "hello", {"sources": [{"source": "a.pdf"}]})
    s.rename_chat(cid, "  My   chat ")
    reopened = ChatStore(path)                      # simulates an app restart
    assert reopened.get_title(cid) == "My chat"
    msgs = reopened.get_messages(cid)
    assert [m["content"] for m in msgs] == ["hi", "hello"] and msgs[1]["meta"]["sources"][0]["source"] == "a.pdf"
    reopened.delete_message(mid)
    assert len(reopened.get_messages(cid)) == 1
    reopened.delete_chat(cid)
    assert reopened.list_chats() == [] and reopened.get_messages(cid) == []
