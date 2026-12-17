"""Safe website fetching (SSRF-protected) and readable-text extraction."""

from __future__ import annotations

import ipaddress
import re
import socket
from dataclasses import dataclass
from typing import List, Optional, Tuple
from urllib.parse import urljoin, urlparse, urlunparse

import requests
from bs4 import BeautifulSoup

from loaders import Segment

MAX_REDIRECTS = 5
USER_AGENT = "Mozilla/5.0 (compatible; KnowledgeWorkspaceBot/1.0; +local-research-assistant)"
URL_PATTERN = re.compile(r"https?://[^\s<>\"')\]]+", re.IGNORECASE)
ALLOWED_CONTENT_TYPES = ("text/html", "application/xhtml+xml", "text/plain")
NOISE_TAGS = (
    "script", "style", "noscript", "nav", "header", "footer", "aside", "form", "iframe",
    "svg", "canvas", "button", "select", "input", "template", "dialog",
)
NOISE_HINTS = re.compile(
    r"(^|[-_ ])(ad|ads|advert|advertisement|sponsor|sponsored|banner|cookie|consent|popup|modal|"
    r"newsletter|subscribe|share|social|sidebar|breadcrumb|menu|navbar|comment|related|promo)([-_ ]|$)",
    re.IGNORECASE,
)


class UrlError(ValueError):
    """Raised for invalid, blocked or unreachable URLs."""


@dataclass(frozen=True)
class WebPage:
    url: str
    title: str
    segments: List[Segment]
    text: str


def find_urls(text: str) -> List[str]:
    """Return http(s) URLs found in text, in order and de-duplicated."""
    found = [u.rstrip(".,;:!?") for u in URL_PATTERN.findall(text or "")]
    return list(dict.fromkeys(found))


def _is_public_ip(address: str) -> bool:
    ip = ipaddress.ip_address(address)
    if getattr(ip, "ipv4_mapped", None):
        ip = ip.ipv4_mapped
    return not (
        ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast
        or ip.is_reserved or ip.is_unspecified
    )


def validate_url(url: str) -> str:
    """Validate scheme/host and block private-network targets (SSRF protection)."""
    url = (url or "").strip()
    if not url:
        raise UrlError("Please provide a URL.")
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise UrlError("Only http:// and https:// URLs are supported.")
    if not parsed.hostname:
        raise UrlError("The URL has no valid host name.")
    if parsed.username or parsed.password:
        raise UrlError("URLs containing credentials are not allowed.")
    if parsed.port not in (None, 80, 443, 8080, 8443):
        raise UrlError("This URL port is not allowed.")
    host = parsed.hostname
    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80),
                                   type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise UrlError(f"The host '{host}' could not be resolved.") from exc
    addresses = {info[4][0] for info in infos}
    if not addresses:
        raise UrlError(f"The host '{host}' could not be resolved.")
    for address in addresses:
        if not _is_public_ip(address):
            raise UrlError("This URL points to a private or local network address and was blocked.")
    return urlunparse(parsed._replace(fragment=""))


def fetch_html(url: str, timeout: int = 15, max_mb: int = 5,
               session: Optional[requests.Session] = None) -> Tuple[str, str]:
    """Fetch a page safely; every redirect hop is re-validated. Returns (final_url, html)."""
    http = session or requests.Session()
    current = validate_url(url)
    max_bytes = max_mb * 1024 * 1024
    for _ in range(MAX_REDIRECTS + 1):
        try:
            response = http.get(
                current, timeout=timeout, stream=True, allow_redirects=False,
                headers={"User-Agent": USER_AGENT, "Accept": "text/html,application/xhtml+xml,text/plain"},
            )
        except requests.exceptions.Timeout as exc:
            raise UrlError("The website took too long to respond.") from exc
        except requests.exceptions.SSLError as exc:
            raise UrlError("The website's security certificate could not be verified.") from exc
        except requests.exceptions.RequestException as exc:
            raise UrlError("The website could not be reached.") from exc

        with response:
            if response.status_code in (301, 302, 303, 307, 308):
                location = response.headers.get("Location")
                if not location:
                    raise UrlError("The website returned an invalid redirect.")
                current = validate_url(urljoin(current, location))
                continue
            if response.status_code in (401, 403):
                raise UrlError(f"The website refused access (HTTP {response.status_code}).")
            if response.status_code == 404:
                raise UrlError("The page was not found (HTTP 404).")
            if response.status_code >= 400:
                raise UrlError(f"The website returned an error (HTTP {response.status_code}).")
            content_type = response.headers.get("Content-Type", "").split(";")[0].strip().lower()
            if content_type and content_type not in ALLOWED_CONTENT_TYPES:
                raise UrlError(f"Unsupported content type '{content_type}'. Only web pages are supported.")
            body = bytearray()
            for block in response.iter_content(chunk_size=65536):
                body.extend(block)
                if len(body) > max_bytes:
                    raise UrlError(f"The page is larger than the {max_mb} MB limit.")
            encoding = response.encoding or "utf-8"
            if encoding.lower() == "iso-8859-1" and "charset" not in response.headers.get("Content-Type", ""):
                encoding = "utf-8"
            return current, bytes(body).decode(encoding, errors="replace")
    raise UrlError("The website redirected too many times.")


def _is_noise(tag) -> bool:
    attrs = getattr(tag, "attrs", None)
    if not attrs:
        return False
    classes = " ".join(attrs.get("class", []) if isinstance(attrs.get("class"), list) else [str(attrs.get("class", ""))])
    ident = str(attrs.get("id", ""))
    role = str(attrs.get("role", ""))
    return bool(NOISE_HINTS.search(classes) or NOISE_HINTS.search(ident)
                or role in ("navigation", "banner", "contentinfo", "complementary", "search")
                or attrs.get("aria-hidden") == "true")


def extract_page(url: str, html: str) -> WebPage:
    """Extract readable, sectioned text from HTML, dropping navigation, ads and scripts."""
    soup = BeautifulSoup(html, "lxml")
    title = (soup.title.get_text(strip=True) if soup.title else "") or urlparse(url).netloc
    for tag in soup(list(NOISE_TAGS)):
        tag.decompose()
    for tag in soup.find_all(True):
        if _is_noise(tag) and tag.name not in ("html", "body", "article", "main"):
            tag.decompose()

    root = soup.find("article") or soup.find("main") or soup.find(attrs={"role": "main"}) or soup.body or soup
    segments: List[Segment] = []
    heading = title
    buffer: List[str] = []

    def flush() -> None:
        text = "\n".join(buffer).strip()
        if len(text) >= 20:
            segments.append(Segment(text=text, section=heading[:120]))
        buffer.clear()

    for element in root.find_all(["h1", "h2", "h3", "h4", "p", "li", "pre", "blockquote", "td", "th", "dt", "dd"]):
        text = " ".join(element.get_text(" ", strip=True).split())
        if not text:
            continue
        if element.name in ("h1", "h2", "h3", "h4"):
            flush()
            heading = text
            buffer.append(text)
        elif element.name in ("td", "th") and element.find_parent(["td", "th"]):
            continue
        elif element.name == "li" and element.find(["p", "li"]):
            continue
        else:
            if len(text) > 2:
                buffer.append(text)
    flush()

    if not segments:
        # Plain-text pages or unusual markup: fall back to all visible text.
        text = "\n".join(line.strip() for line in root.get_text("\n").splitlines() if line.strip())
        if len(text) >= 20:
            segments.append(Segment(text=text, section=title[:120]))
    if not segments:
        raise UrlError("No readable text could be extracted from this page. It may need JavaScript to load.")
    full_text = "\n\n".join(s.text for s in segments)
    return WebPage(url=url, title=title.strip(), segments=segments, text=full_text)


def load_webpage(url: str, timeout: int = 15, max_mb: int = 5) -> WebPage:
    """Validate, fetch and extract a webpage."""
    final_url, html = fetch_html(url, timeout=timeout, max_mb=max_mb)
    return extract_page(final_url, html)
