"""Knowledge Workspace: multimodal RAG chatbot.

Groq answers questions; Ollama creates local embeddings; ChromaDB stores document and
website chunks per chat; image search/generation runs server-side with keys from .env.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import urllib.request
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from typing import Any, Dict, List, Optional

import streamlit as st

from config import (
    ALLOWED_DOCUMENT_EXTENSIONS,
    DEFAULT_SAFETY_MARGIN,
    MODEL_REGISTRY,
    ConfigValidationError,
    get_model_context_limit,
    get_model_max_output,
    get_rag_max_distance,
    get_rag_top_k,
    is_api_key_configured,
    load_app_config,
    load_env_config,
    validate_settings,
)
from context_manager import ContextBudgetError, ContextManager, TokenEstimator
from groq_client import GroqChatClient, GroqClientError
from images import ImageSearchError, extract_subject, generate_image, search_images
from loaders import DocumentError, extract_segments
from prompts import (
    BASE_SYSTEM_PROMPT,
    build_rag_prompt,
    build_source_list,
    clean_citations,
    parse_suggestions,
    requested_page,
    wants_summary,
)
from rag import DOCUMENT, OLLAMA_HOST, WEBSITE, EmbeddingError, KnowledgeBase
from router import (
    KIND_GENERAL,
    KIND_IMAGE_GENERATE,
    KIND_IMAGE_SEARCH,
    KIND_RAG,
    MODE_AUTO,
    MODE_IMAGES,
    MODES,
    is_follow_up,
    route_message,
)
from store import ChatStore
from theme import CSS
from web import UrlError, find_urls, load_webpage

st.set_page_config(page_title="Knowledge Workspace", page_icon="K", layout="wide",
                   initial_sidebar_state="expanded")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler("app.log", encoding="utf-8")],
    force=False,
)
log = logging.getLogger("knowledge_workspace")

SUGGESTED_PROMPTS = [
    "Explain how retrieval-augmented generation works",
    "Show me a picture of a Golden Retriever",
    "Write a Python function that merges two sorted lists",
    "What is the difference between a process and a thread?",
]
URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
TOP_LEVEL_ERROR_HINT = "Use Retry to try again."


# ----------------------------------------------------------------------------- services
@st.cache_resource(show_spinner=False)
def _services():
    cfg = load_app_config()
    return cfg, ChatStore(cfg.chat_db_path), KnowledgeBase()


@st.cache_resource(show_spinner=False)
def _get_token_estimator() -> TokenEstimator:
    return TokenEstimator()


@st.cache_data(ttl=30, show_spinner=False)
def _ollama_status() -> bool:
    try:
        with urllib.request.urlopen(f"{OLLAMA_HOST}/api/tags", timeout=1.5) as response:
            return response.status == 200
    except Exception:
        return False


# ----------------------------------------------------------------------------- state
def _init_session_state() -> None:
    env_cfg = load_env_config()
    ss = st.session_state
    ss.setdefault("selected_model", env_cfg.default_model)
    ss.setdefault("context_override_enabled", False)
    ss.setdefault("context_window", get_model_context_limit(env_cfg.default_model))
    ss.setdefault("max_response_tokens",
                  min(env_cfg.default_max_response_tokens, get_model_max_output(env_cfg.default_model)))
    ss.setdefault("safety_margin", env_cfg.default_safety_margin)
    ss.setdefault("temperature", env_cfg.default_temperature)
    ss.setdefault("system_prompt", BASE_SYSTEM_PROMPT)
    ss.setdefault("answer_mode", MODE_AUTO)
    ss.setdefault("rag_top_k", get_rag_top_k())
    ss.setdefault("suggest_followups", True)
    ss.setdefault("retry", None)
    ss.setdefault("pending", None)


def _ensure_chat(store: ChatStore) -> str:
    chat_id = st.session_state.get("chat_id")
    if chat_id and store.chat_exists(chat_id):
        return chat_id
    chats = store.list_chats()
    chat_id = chats[0]["id"] if chats else store.create_chat()
    st.session_state.chat_id = chat_id
    return chat_id


def _build_ctx(messages: List[Dict[str, Any]]) -> ContextManager:
    """Rebuild the token-budgeted conversation context from persisted messages."""
    ss = st.session_state
    ctx = ContextManager(
        model=ss.selected_model,
        system_prompt=ss.system_prompt,
        reserved_output_tokens=ss.max_response_tokens,
        safety_margin=ss.safety_margin,
        context_limit_override=ss.context_window if ss.context_override_enabled else None,
        estimator=_get_token_estimator(),
    )
    for msg in messages:
        if msg["meta"].get("kind") == "note" or not msg["content"].strip():
            continue
        ctx.add_message(msg["role"], msg["content"])
    return ctx


def _sha(data: bytes | str) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


# ----------------------------------------------------------------------------- ingestion
def _ingest_document(kb: KnowledgeBase, cfg, chat_id: str, name: str, raw: bytes, progress=None):
    """Returns (level, message) where level is success | info | error."""
    name = Path(name).name
    try:
        segments = extract_segments(name, raw, cfg.max_upload_mb)
        result = kb.add_source(chat_id, DOCUMENT, name, _sha(raw), segments, progress=progress)
    except DocumentError as exc:
        return "error", f"{name}: {exc}"
    except EmbeddingError as exc:
        return "error", f"{name}: {exc}"
    except Exception as exc:  # noqa: BLE001 - report instead of crashing the UI
        log.exception("Document indexing failed for %s", name)
        return "error", f"{name}: unexpected error while indexing ({type(exc).__name__})."
    if result["status"] == "duplicate":
        return "info", f"{name} is already indexed in this chat, so it was not added again."
    return "success", f"Indexed {name}: {result['chunks']} chunks from {len(segments)} section(s)."


def _ingest_url(kb: KnowledgeBase, cfg, chat_id: str, url: str):
    try:
        page = load_webpage(url, timeout=cfg.url_timeout, max_mb=cfg.max_page_mb)
        result = kb.add_source(chat_id, WEBSITE, page.url, _sha(page.text), page.segments, url=page.url)
    except UrlError as exc:
        return "error", f"{url}: {exc}"
    except EmbeddingError as exc:
        return "error", f"{url}: {exc}"
    except Exception as exc:  # noqa: BLE001
        log.exception("Website indexing failed for %s", url)
        return "error", f"{url}: unexpected error while reading the page ({type(exc).__name__})."
    if result["status"] == "duplicate":
        return "info", f"{page.url} is already indexed in this chat."
    return "success", f"Read \"{page.title}\" ({page.url}): {result['chunks']} chunks indexed."


def _show_level(level: str, message: str) -> None:
    {"success": st.success, "info": st.info, "error": st.error}[level](message)


def _save_note(store: ChatStore, chat_id: str, results: List[tuple]) -> None:
    lines = [("- " if len(results) > 1 else "") + msg for _, msg in results]
    store.add_message(chat_id, "assistant", "\n".join(lines), {"kind": "note"})


# ----------------------------------------------------------------------------- rendering
def _render_gallery(images_meta: List[Dict[str, Any]]) -> None:
    columns_per_row = 4
    for start in range(0, len(images_meta), columns_per_row):
        row = images_meta[start : start + columns_per_row]
        cols = st.columns(columns_per_row)
        for col, item in zip(cols, row):
            with col:
                st.image(item["thumb_url"], width='stretch')
                title = (item.get("title") or "Image")[:60].replace("[", "(").replace("]", ")")
                st.caption(f"[{title}]({item['page_url']})  \nby {item['creator']} Â· {item['license']} Â· {item['provider']}")


def _render_sources(sources: List[Dict[str, Any]]) -> None:
    chips = []
    for s in sources:
        chips.append(f'<span class="src-chip"><b>[{s["n"]}]</b> {escape(s["label"])}</span>')
    with st.expander(f"Sources ({len(sources)})", expanded=False):
        st.markdown("".join(chips), unsafe_allow_html=True)
        for s in sources:
            heading = f"**[{s['n']}] {s['label']}**"
            if s.get("url"):
                heading += f"  \n{s['url']}"
            st.markdown(heading)
            st.text(s["excerpt"])


def _render_assistant(msg: Dict[str, Any], is_last: bool) -> None:
    meta = msg["meta"]
    with st.chat_message("assistant"):
        st.markdown('<span class="msg-ai"></span>', unsafe_allow_html=True)
        if meta.get("route"):
            st.markdown(f'<div class="route-note">{meta["route"]}</div>', unsafe_allow_html=True)
        st.markdown(msg["content"])
        if meta.get("stopped"):
            st.caption("Generation was stopped before it finished.")
        if meta.get("images"):
            _render_gallery(meta["images"])
        if meta.get("generated_path") and Path(meta["generated_path"]).exists():
            st.image(meta["generated_path"], caption="AI-generated image", width=420)
        if meta.get("sources"):
            _render_sources(meta["sources"])
        if meta.get("kind") != "note":
            c1, c2, _ = st.columns([1, 1, 6])
            with c1:
                with st.popover("Copy"):
                    st.caption("Use the copy icon at the top right of the box.")
                    st.code(msg["content"], language="markdown", wrap_lines=True)
            if is_last:
                with c2:
                    if st.button("Regenerate", key=f"regen_{msg['id']}"):
                        st.session_state.pending = {"regen": True}
                        st.rerun()
        if is_last and meta.get("suggestions"):
            st.caption("Follow-up questions")
            for i, suggestion in enumerate(meta["suggestions"]):
                if st.button(suggestion, key=f"sugg_{msg['id']}_{i}", width='stretch'):
                    st.session_state.pending = {"text": suggestion}
                    st.rerun()


def _render_history(messages: List[Dict[str, Any]]) -> None:
    last_id = messages[-1]["id"] if messages else None
    for msg in messages:
        if msg["role"] == "user":
            with st.chat_message("user"):
                st.markdown('<span class="msg-user"></span>', unsafe_allow_html=True)
                st.markdown(msg["content"])
        else:
            _render_assistant(msg, is_last=(msg["id"] == last_id))


def _render_welcome(chat_sources: List[Dict[str, Any]]) -> None:
    st.markdown(
        """<div class="hero"><h1>Ask anything, or ground it in your own sources.</h1>
        <p>Chat with a general AI, paste a website URL, attach PDF, DOCX, TXT, CSV or PPTX files with the
        paperclip in the message box, or ask for pictures. Answers from your sources include numbered citations.</p></div>""",
        unsafe_allow_html=True,
    )
    cols = st.columns(2)
    for i, prompt in enumerate(SUGGESTED_PROMPTS):
        with cols[i % 2]:
            if st.button(prompt, key=f"welcome_{i}", width='stretch'):
                st.session_state.pending = {"text": prompt}
                st.rerun()


# ----------------------------------------------------------------------------- sidebar
def _render_sidebar(cfg, store: ChatStore, kb: KnowledgeBase, chat_id: str, ctx: ContextManager) -> None:
    ss = st.session_state
    with st.sidebar:
        st.markdown(
            '<div class="brand"><div class="brand-logo">K</div><div><div class="brand-name">Knowledge Workspace</div>'
            '<div class="brand-sub">Groq + RAG + Images</div></div></div>',
            unsafe_allow_html=True,
        )
        if st.button("New chat", type="primary", width='stretch'):
            ss.chat_id = store.create_chat()
            ss.retry = None
            st.rerun()

        st.markdown("#### Chats")
        chats = store.list_chats()
        with st.container(height=min(60 + 44 * len(chats), 300)):
            for chat in chats:
                is_current = chat["id"] == chat_id
                c1, c2 = st.columns([5, 1])
                with c1:
                    label = chat["title"] if len(chat["title"]) <= 28 else chat["title"][:27] + "â€¦"
                    if st.button(("â— " if is_current else "") + label, key=f"open_{chat['id']}",
                                 width='stretch', help=chat["title"]):
                        ss.chat_id = chat["id"]
                        ss.retry = None
                        st.rerun()
                with c2:
                    if st.button("âœ•", key=f"del_{chat['id']}", help="Delete this chat"):
                        store.delete_chat(chat["id"])
                        kb.delete_chat(chat["id"])
                        if is_current:
                            ss.pop("chat_id", None)
                        st.rerun()

        with st.expander("Rename this chat"):
            new_title = st.text_input("Chat title", value=store.get_title(chat_id) or "", key=f"rename_{chat_id}",
                                      label_visibility="collapsed", max_chars=80)
            if st.button("Save title", key=f"rename_btn_{chat_id}", width='stretch'):
                store.rename_chat(chat_id, new_title)
                st.rerun()

        st.selectbox(
            "Answer source", MODES, key="answer_mode",
            help="Auto picks documents, websites, images or general knowledge for each message. "
                 "Choose a mode to force it.",
        )

        # ---- URL research
        with st.expander("URL research"):
            url_value = st.text_input("Website URL", key=f"url_input_{chat_id}", placeholder="https://example.com/article")
            if st.button("Read and index website", key="add_url", width='stretch'):
                if not url_value.strip():
                    st.warning("Paste a URL first.")
                else:
                    with st.spinner("Fetching and indexing the page..."):
                        result = _ingest_url(kb, cfg, chat_id, url_value.strip())
                    _save_note(store, chat_id, [result])
                    st.rerun()

        # ---- Documents
        with st.expander("Document upload", expanded=False):
            uploaded = st.file_uploader(
                "Drag and drop files here",
                type=[e.lstrip(".") for e in ALLOWED_DOCUMENT_EXTENSIONS],
                accept_multiple_files=True,
                key=f"uploader_{chat_id}",
                help=f"PDF, DOCX, TXT, CSV, PPTX up to {cfg.max_upload_mb} MB each. Scanned PDFs need OCR.",
            )
            if st.button("Index documents", key="index_docs", width='stretch'):
                if not uploaded:
                    st.warning("Choose at least one document first.")
                else:
                    results = []
                    for file in uploaded:
                        bar = st.progress(0.0, text=f"Indexing {file.name}")
                        results.append(_ingest_document(kb, cfg, chat_id, file.name, file.getvalue(),
                                                        progress=lambda f, b=bar, n=file.name: b.progress(f, text=f"Indexing {n}")))
                        bar.empty()
                    _save_note(store, chat_id, results)
                    st.rerun()

        sources = kb.list_sources(chat_id)
        with st.expander(f"Sources in this chat ({len(sources)})", expanded=bool(sources)):
            if not sources:
                st.caption("No documents or websites yet.")
            for s in sources:
                c1, c2 = st.columns([5, 1])
                kind = "URL" if s["source_type"] == WEBSITE else "Doc"
                with c1:
                    st.markdown(f"**{kind}** Â· {s['name'][:46]}  \n{s['chunks']} chunks")
                with c2:
                    if st.button("âœ•", key=f"rm_{s['source_key']}", help="Remove this source"):
                        kb.delete_source(chat_id, s["source_key"])
                        st.rerun()

        # ---- Image search
        with st.expander("Image search"):
            image_query = st.text_input("Describe the images", key=f"img_query_{chat_id}", placeholder="mountain lake at sunrise")
            if st.button("Search images", key="img_search_btn", width='stretch'):
                if image_query.strip():
                    ss.pending = {"text": f"Show me images of {image_query.strip()}", "mode": MODE_IMAGES}
                    st.rerun()
                else:
                    st.warning("Describe what to look for.")

        # ---- Settings
        with st.expander("Settings"):
            _render_settings(ctx)

        st.divider()
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Clear chat", width='stretch', help="Delete the messages in this chat (keeps sources)"):
                store.clear_messages(chat_id)
                ss.retry = None
                st.rerun()
        with c2:
            confirm = st.checkbox("Confirm", key="confirm_clear_all", help="Tick to enable deleting every chat")
        if st.button("Clear all chat history", width='stretch', disabled=not confirm):
            for old_id in store.delete_all_chats():
                kb.delete_chat(old_id)
            ss.pop("chat_id", None)
            ss.retry = None
            st.rerun()

        messages = store.get_messages(chat_id)
        if messages:
            st.download_button(
                "Download chat (JSON)", data=_format_history_json(messages, ss.selected_model),
                file_name="chat_export.json", mime="application/json", width='stretch',
            )


def _format_history_json(messages: List[Dict[str, Any]], model: str) -> str:
    payload = {
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "messages": [{"role": m["role"], "content": m["content"], "sources": m["meta"].get("sources", [])}
                     for m in messages],
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


def _render_settings(ctx: ContextManager) -> None:
    ss = st.session_state
    st.markdown("**Services**")
    st.markdown(
        f'<span class="{"status-ok" if is_api_key_configured() else "status-bad"}">Groq API key: '
        f'{"configured" if is_api_key_configured() else "missing in .env"}</span><br>'
        f'<span class="{"status-ok" if _ollama_status() else "status-bad"}">Ollama embeddings: '
        f'{"running" if _ollama_status() else "not reachable"}</span>',
        unsafe_allow_html=True,
    )

    model_options = list(MODEL_REGISTRY.keys())
    custom_choice = "Custom model ID..."
    dropdown_options = model_options + [custom_choice]
    current_model = ss.selected_model
    default_idx = dropdown_options.index(current_model) if current_model in model_options else len(dropdown_options) - 1
    chosen = st.selectbox("AI model", dropdown_options, index=default_idx)
    if chosen == custom_choice:
        model_input = st.text_input("Custom Groq model ID", value=current_model if current_model not in model_options else "",
                                    placeholder="e.g. openai/gpt-oss-120b").strip()
        active_model = model_input or current_model
    else:
        active_model = chosen
    model_changed = active_model != ss.selected_model
    ss.selected_model = active_model

    override = st.checkbox("Override context window budget", value=ss.context_override_enabled)
    ss.context_override_enabled = override
    auto_limit = get_model_context_limit(active_model)
    if model_changed and not override:
        ss.context_window = auto_limit
    if override:
        ss.context_window = int(st.number_input("Context window budget (tokens)", min_value=256, max_value=1_000_000,
                                                value=int(ss.context_window), step=512))
        context_override: Optional[int] = ss.context_window
    else:
        ss.context_window = auto_limit
        context_override = None
        st.caption(f"Model context limit: {auto_limit:,} tokens")
    context_window = ss.context_window

    max_out_cap = min(get_model_max_output(active_model), max(1, context_window - DEFAULT_SAFETY_MARGIN - 1))
    ss.max_response_tokens = int(st.number_input(
        "Max response tokens", min_value=1, max_value=max(1, max_out_cap),
        value=max(1, min(int(ss.max_response_tokens), max_out_cap)), step=128))
    ss.safety_margin = int(st.number_input(
        "Safety margin (tokens)", min_value=0, max_value=max(0, context_window - ss.max_response_tokens - 1),
        value=min(int(ss.safety_margin), max(0, context_window - ss.max_response_tokens - 1)), step=64))
    ss.temperature = float(st.slider("Temperature", 0.0, 2.0, float(ss.temperature), 0.05))
    ss.system_prompt = st.text_area("System instructions", value=ss.system_prompt, height=100)
    st.slider("Retrieved chunks per question", 1, 12, key="rag_top_k")
    st.checkbox("Suggest follow-up questions", key="suggest_followups",
                help="Uses one extra small Groq request after each answer.")

    ctx.update_config(model=active_model, system_prompt=ss.system_prompt,
                      reserved_output_tokens=ss.max_response_tokens, safety_margin=ss.safety_margin,
                      context_limit_override=context_override)
    st.markdown("**Context monitor**")
    metrics = ctx.get_metrics()
    ratio = min(1.0, metrics.estimated_input_tokens / metrics.available_input_budget) if metrics.available_input_budget > 0 else 1.0
    st.progress(ratio, text=f"~{metrics.estimated_input_tokens:,} / {metrics.available_input_budget:,} tokens ({int(ratio * 100)}%)")
    st.caption(f"Token counter: {metrics.estimator_label}")
    if metrics.warning:
        st.warning(metrics.warning)


# ----------------------------------------------------------------------------- answering
def _previous_source_types(messages: List[Dict[str, Any]]) -> Optional[List[str]]:
    for msg in reversed(messages):
        if msg["role"] == "assistant" and msg["meta"].get("kind") != "note":
            return msg["meta"].get("source_types") or None
    return None


def _previous_user_text(messages: List[Dict[str, Any]]) -> str:
    users = [m for m in messages if m["role"] == "user"]
    return users[-2]["content"] if len(users) >= 2 else ""


def _finish(store: ChatStore, chat_id: str, content: str, meta: Dict[str, Any]) -> None:
    store.add_message(chat_id, "assistant", content, meta)
    st.rerun()


def _fail(message: str, text: str) -> None:
    st.session_state.retry = {"text": text, "error": message}


def _suggest_followups(client: GroqChatClient, model: str, question: str, answer: str) -> List[str]:
    try:
        raw = client.chat_completion(
            messages=[
                {"role": "system", "content": "Suggest exactly 3 short follow-up questions the user might ask next. "
                 "One per line, each ending with a question mark, no numbering, no extra text."},
                {"role": "user", "content": f"Question: {question[:500]}\n\nAnswer: {answer[:1500]}"},
            ],
            model=model, max_tokens=400, temperature=0.7,
        )
        return parse_suggestions(raw)
    except Exception:  # noqa: BLE001 - suggestions are optional
        return []


def run_turn(chat_id: str, text: str, files: list, regen: bool, forced_mode: Optional[str]) -> None:
    cfg, store, kb = _services()
    ss = st.session_state
    ss.retry = None
    mode = forced_mode or ss.answer_mode

    # ---- user message
    if regen:
        messages = store.get_messages(chat_id)
        last_user = max((i for i, m in enumerate(messages) if m["role"] == "user"), default=None)
        if last_user is None:
            return
        text = messages[last_user]["content"]
        user_msg_id = messages[last_user]["id"]
        for m in messages[last_user + 1:]:
            store.delete_message(m["id"])
        files = []
        display_text = text
    else:
        names = [f.name for f in files]
        display_text = text + (("\n\nAttached: " + ", ".join(names)) if names else "")
        user_msg_id = store.add_message(chat_id, "user", display_text.strip())
        if (store.get_title(chat_id) or "New chat") == "New chat":
            title = URL_RE.sub("", text).strip() or (names[0] if names else "New chat")
            store.rename_chat(chat_id, title[:48])
    with st.chat_message("user"):
        st.markdown('<span class="msg-user"></span>', unsafe_allow_html=True)
        st.markdown(display_text)

    with st.chat_message("assistant"):
        st.markdown('<span class="msg-ai"></span>', unsafe_allow_html=True)

        # ---- attachments
        if files:
            results = []
            with st.status("Processing attachments", expanded=True) as status:
                for file in files:
                    bar = st.progress(0.0, text=f"Indexing {file.name}")
                    results.append(_ingest_document(kb, cfg, chat_id, file.name, file.getvalue(),
                                                    progress=lambda f, b=bar, n=file.name: b.progress(f, text=f"Indexing {n}")))
                    bar.empty()
                for level, msg in results:
                    _show_level(level, msg)
                failed = all(level == "error" for level, _ in results)
                status.update(label="Attachments processed", state="error" if failed else "complete")
            _save_note(store, chat_id, results)
            if not text.strip():
                st.rerun()

        # ---- routing
        sources = kb.list_sources(chat_id)
        has_docs = any(s["source_type"] == DOCUMENT for s in sources)
        has_web = any(s["source_type"] == WEBSITE for s in sources)
        history = store.get_messages(chat_id)
        prior = [m for m in history if m["id"] < user_msg_id]
        route = route_message(text, mode, has_docs, has_web, _previous_source_types(prior))

        # ---- website ingestion
        question = text
        ingested_urls = 0
        if route.urls and route.kind == KIND_RAG:
            for url in route.urls[:3]:
                with st.spinner(f"Reading {url}"):
                    level, msg = _ingest_url(kb, cfg, chat_id, url)
                _show_level(level, msg)
                _save_note(store, chat_id, [(level, msg)])
                if level != "error":
                    ingested_urls += 1
            question = URL_RE.sub("", text).strip() or "Summarize this page: its purpose, key points and main takeaways."
            if ingested_urls == 0 and not any(s["source_type"] for s in kb.list_sources(chat_id)):
                _fail("The website could not be read, so there is nothing to answer from.", text)
                return
            has_web = has_web or ingested_urls > 0

        # ---- image search
        if route.kind == KIND_IMAGE_SEARCH:
            query = route.query or extract_subject(text)
            try:
                with st.spinner(f"Searching images for â€œ{query}â€..."):
                    found = search_images(query, cfg.image_provider, cfg.image_api_key, count=8)
            except ImageSearchError as exc:
                _fail(f"Image search failed: {exc}", text)
                return
            if not found:
                _finish(store, chat_id,
                        f"I couldn't find relevant, loadable images for **{query}**. Try different or more specific words.",
                        {"route": route.reason, "kind": "answer"})
                return
            _finish(store, chat_id, f"Here are {len(found)} images of **{query}**. Each links to its original page.",
                    {"route": route.reason, "kind": "answer", "images": [asdict(r) for r in found]})
            return

        if route.kind == KIND_IMAGE_GENERATE:
            if not cfg.image_gen_api_key:
                _finish(store, chat_id,
                        "Image generation is not configured. Add `IMAGE_GEN_API_KEY` to `.env` to enable it. "
                        "I can still **search** for existing pictures: ask â€œshow me images of â€¦â€.",
                        {"route": route.reason, "kind": "answer"})
                return
            try:
                with st.spinner("Generating image..."):
                    data = generate_image(route.query or text, cfg.image_gen_api_key, cfg.image_gen_model, cfg.image_gen_base_url)
            except ImageSearchError as exc:
                _fail(f"Image generation failed: {exc}", text)
                return
            out_dir = Path("generated_images")
            out_dir.mkdir(exist_ok=True)
            path = out_dir / f"{uuid.uuid4().hex}.png"
            path.write_bytes(data)
            _finish(store, chat_id, f"Generated an original image for: **{route.query or text}**.",
                    {"route": route.reason, "kind": "answer", "generated_path": str(path)})
            return

        # ---- retrieval
        retrieved: List[Dict[str, Any]] = []
        used_types: List[str] = []
        route_label = route.reason
        user_prompt = question
        if route.kind == KIND_RAG:
            present = {s["source_type"] for s in kb.list_sources(chat_id)}
            wanted = list(route.source_types)
            if ingested_urls and WEBSITE not in wanted:
                wanted.append(WEBSITE)
            types = [t for t in wanted if t in present]
            if not types:
                if route.strict:
                    label = {"document": "documents", "website": "websites"}
                    _finish(store, chat_id,
                            f"There are no {' or '.join(label[t] for t in wanted)} in this chat yet. Attach files with the paperclip "
                            "in the message box, or paste a website URL, then ask again. You can also switch **Answer source** to *General AI*.",
                            {"route": route.reason, "kind": "answer"})
                    return
                route = route_message(text, MODE_AUTO)  # nothing to search: fall back to general
            else:
                try:
                    page = requested_page(question)
                    with st.spinner("Searching your sources..."):
                        if page is not None:
                            retrieved = kb.get_by_page(chat_id, page, types)
                            if not retrieved:
                                _finish(store, chat_id, f"I couldn't find page or slide {page} in your sources.",
                                        {"route": route.reason, "kind": "answer"})
                                return
                        elif wants_summary(question) and route.strict:
                            retrieved = kb.sample_chunks(chat_id, types, limit=max(10, ss.rag_top_k * 2))
                        if not retrieved:
                            query_text = question
                            if is_follow_up(question) and _previous_user_text(history):
                                query_text = f"{_previous_user_text(history)} {question}"
                            retrieved = kb.search(query_text, chat_id, types, top_k=ss.rag_top_k,
                                                  max_distance=None if route.strict else get_rag_max_distance())
                except EmbeddingError as exc:
                    _fail(str(exc), text)
                    return
                except Exception as exc:  # noqa: BLE001
                    log.exception("Retrieval failed")
                    _fail(f"Searching your sources failed ({type(exc).__name__}).", text)
                    return
                if retrieved:
                    used_types = sorted({h["source_type"] for h in retrieved})
                    user_prompt = build_rag_prompt(question, retrieved)
                    route_label = route.reason + " Â· answering from " + " and ".join(
                        "documents" if t == DOCUMENT else "websites" for t in used_types)
                elif route.strict:
                    _finish(store, chat_id, "I couldn't find anything relevant to that in your sources.",
                            {"route": route.reason, "kind": "answer"})
                    return
                else:
                    route_label = "General question (your sources did not look relevant)"

        # ---- generation
        try:
            validated = validate_settings(ss.selected_model, ss.context_window, ss.max_response_tokens,
                                          ss.temperature, ss.system_prompt, ss.safety_margin)
            ctx = _build_ctx(prior)
            build = ctx.prepare_request(user_prompt, commit=False)
            client = GroqChatClient()
        except (ConfigValidationError, ContextBudgetError, GroqClientError) as exc:
            _fail(str(exc), text)
            return
        if build.warning:
            st.warning(build.warning)

        st.markdown(f'<div class="route-note">{route_label}</div>', unsafe_allow_html=True)
        placeholder = st.empty()
        parts: List[str] = []
        completed = False
        saved = False
        try:
            with st.spinner("Thinking..."):
                for chunk in client.stream_chat_completion(build.messages, validated.model,
                                                           validated.max_response_tokens, validated.temperature):
                    parts.append(chunk)
                    placeholder.markdown("".join(parts) + "â–Œ")
            completed = True
        except GroqClientError as exc:
            _fail(str(exc), text)
        finally:
            partial = "".join(parts).strip()
            if partial and not completed and not saved:
                # Covers the Stop button and mid-stream errors: keep what was generated.
                store.add_message(chat_id, "assistant", partial,
                                  {"route": route_label, "kind": "answer", "stopped": True,
                                   "sources": build_source_list(retrieved) if retrieved else [],
                                   "source_types": used_types})
                saved = True
        if not completed:
            return

        answer = "".join(parts).strip()
        if not answer:
            _fail("The model returned an empty response. If you use a reasoning model, raise "
                  "â€œMax response tokensâ€ in Settings and retry.", text)
            return
        if retrieved:
            answer = clean_citations(answer, len(retrieved))
        placeholder.markdown(answer)
        meta: Dict[str, Any] = {"route": route_label, "kind": "answer", "source_types": used_types}
        if retrieved:
            meta["sources"] = build_source_list(retrieved)
        if ss.suggest_followups:
            meta["suggestions"] = _suggest_followups(client, validated.model, question, answer)
        _finish(store, chat_id, answer, meta)


# ----------------------------------------------------------------------------- main
def main() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    _init_session_state()
    cfg, store, kb = _services()
    chat_id = _ensure_chat(store)
    messages = store.get_messages(chat_id)
    ctx = _build_ctx(messages)
    _render_sidebar(cfg, store, kb, chat_id, ctx)

    if not is_api_key_configured():
        st.warning("Add your Groq API key to the `.env` file (GROQ_API_KEY) and restart to enable answers.")

    if not messages:
        _render_welcome(kb.list_sources(chat_id))
    else:
        st.caption(store.get_title(chat_id) or "")
        _render_history(messages)

    submitted = st.chat_input(
        "Ask anything, paste a URL, or attach filesâ€¦",
        accept_file="multiple",
        file_type=[e.lstrip(".") for e in ALLOWED_DOCUMENT_EXTENSIONS],
    )
    pending = st.session_state.pending
    st.session_state.pending = None

    if submitted:
        text = (getattr(submitted, "text", None) if not isinstance(submitted, str) else submitted) or ""
        files = list(getattr(submitted, "files", []) or []) if not isinstance(submitted, str) else []
        if text.strip() or files:
            run_turn(chat_id, text.strip(), files, regen=False, forced_mode=None)
    elif pending:
        run_turn(chat_id, pending.get("text", ""), [], regen=bool(pending.get("regen")),
                 forced_mode=pending.get("mode"))

    retry = st.session_state.retry
    if retry:
        st.error(f"{retry['error']}  {TOP_LEVEL_ERROR_HINT}")
        if st.button("Retry", type="primary"):
            st.session_state.pending = {"regen": True}
            st.rerun()


if __name__ == "__main__":
    main()

