"""Rule-based intent routing: general chat, images, documents, websites or both."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

from images import extract_subject
from web import find_urls

MODE_AUTO = "Auto"
MODE_GENERAL = "General AI"
MODE_DOCUMENTS = "Documents"
MODE_WEBSITES = "Websites"
MODE_BOTH = "Documents + Websites"
MODE_IMAGES = "Image search"
MODES = [MODE_AUTO, MODE_GENERAL, MODE_DOCUMENTS, MODE_WEBSITES, MODE_BOTH, MODE_IMAGES]

KIND_GENERAL = "general"
KIND_RAG = "rag"
KIND_IMAGE_SEARCH = "image_search"
KIND_IMAGE_GENERATE = "image_generate"

_VISUAL = r"(?:images?|pictures?|photos?|pics?|photographs?|illustrations?)"
_IMAGE_SEARCH = re.compile(
    rf"\b(?:show|find|give|get|display|search(?:\s+for)?|look\s+for|fetch|pull\s+up)\b[^.?!]{{0,25}}?\b{_VISUAL}\b"
    rf"|^\s*{_VISUAL}\s+of\b|\b{_VISUAL}\s+of\b.{{0,60}}$|\bwhat\s+does\s+.+\s+look\s+like\b",
    re.IGNORECASE,
)
_IMAGE_GENERATE = re.compile(
    rf"\b(?:generate|create|make|draw|paint|design|render)\b[^.?!]{{0,25}}?\b{_VISUAL}\b"
    r"|\bai[- ]generated\b|\bgenerate\b.{0,20}\b(?:art|artwork|logo)\b",
    re.IGNORECASE,
)
_DOC_CUES = re.compile(
    r"\b(uploaded|upload|my (?:pdf|doc|docx|document|file|files|slides?|deck|presentation|spreadsheet|csv)|"
    r"the (?:pdf|document|docx|file|csv|presentation|slides?)|this (?:pdf|document|file|csv|presentation)|"
    r"page\s+\d+|chapter\s+\w+|slide\s+\d+|in the (?:doc|document|pdf))\b",
    re.IGNORECASE,
)
_WEB_CUES = re.compile(
    r"\b(this|the|that) (?:website|web ?site|webpage|web page|page|site|url|link|article|blog(?: post)?)\b"
    r"|\bfrom (?:the|this) (?:url|link|site|website)\b|\bthe website\b",
    re.IGNORECASE,
)
_COMPARE = re.compile(r"\b(compare|versus|vs\.?|difference between|contrast|both)\b", re.IGNORECASE)
_FOLLOW_UP = re.compile(
    r"^(and|also|what about|how about|why|how|can you|could you|explain (?:that|more|it|further)|tell me more|"
    r"elaborate|summari[sz]e (?:it|that|this)|go on|continue|more|then|so)\b|\b(it|its|that|this|they|them|those|these|he|she)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Route:
    kind: str
    reason: str
    query: str = ""
    source_types: Sequence[str] = field(default_factory=tuple)
    urls: Sequence[str] = field(default_factory=tuple)
    # "auto" retrieval means: use retrieved chunks only if they are relevant enough.
    strict: bool = True


def is_follow_up(text: str) -> bool:
    words = text.split()
    return len(words) <= 14 and bool(_FOLLOW_UP.search(text.strip()))


def route_message(
    text: str,
    mode: str = MODE_AUTO,
    has_documents: bool = False,
    has_websites: bool = False,
    previous_source_types: Optional[Sequence[str]] = None,
) -> Route:
    """Decide how to answer a message.

    URLs in a message are always treated as websites to ingest, unless the user forced
    General or Image mode.
    """
    text = (text or "").strip()
    urls = find_urls(text)

    if mode == MODE_IMAGES:
        return Route(KIND_IMAGE_SEARCH, "Image search mode selected", query=extract_subject(text))
    if mode == MODE_GENERAL:
        return Route(KIND_GENERAL, "General AI mode selected")

    if mode == MODE_AUTO:
        if _IMAGE_GENERATE.search(text):
            return Route(KIND_IMAGE_GENERATE, "Looks like a request to generate an image", query=extract_subject(text))
        if _IMAGE_SEARCH.search(text) and not urls:
            return Route(KIND_IMAGE_SEARCH, "Looks like a request for images", query=extract_subject(text))

    forced = {
        MODE_DOCUMENTS: ("document",),
        MODE_WEBSITES: ("website",),
        MODE_BOTH: ("document", "website"),
    }.get(mode)
    if forced is not None:
        return Route(KIND_RAG, f"{mode} mode selected", query=text, source_types=forced, urls=tuple(urls))

    # ---- Auto mode from here on
    types: List[str] = []
    reason = ""
    wants_docs = bool(_DOC_CUES.search(text))
    wants_web = bool(_WEB_CUES.search(text)) or bool(urls)
    if _COMPARE.search(text) and has_documents and has_websites and (wants_docs or wants_web or True):
        types, reason = ["document", "website"], "Comparison across documents and websites"
    elif wants_docs and wants_web and has_documents:
        types, reason = ["document", "website"], "Mentions both documents and websites"
    elif wants_docs and has_documents:
        types, reason = ["document"], "Mentions your uploaded documents"
    elif wants_web and (has_websites or urls):
        types, reason = ["website"], "Mentions a website or URL"
    elif is_follow_up(text) and previous_source_types:
        types, reason = list(previous_source_types), "Follow-up to a source-based answer"

    if types:
        return Route(KIND_RAG, reason, query=text, source_types=tuple(types), urls=tuple(urls))

    # No explicit cue: let retrieval relevance decide, otherwise answer from general knowledge.
    available = [t for t, present in (("document", has_documents), ("website", has_websites)) if present]
    if available:
        return Route(KIND_RAG, "Checking your sources for relevant content", query=text,
                     source_types=tuple(available), urls=tuple(urls), strict=False)
    return Route(KIND_GENERAL, "General question", urls=tuple(urls))
