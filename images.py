
"""Image search using legitimate provider APIs and optional AI generation."""

from __future__ import annotations

import base64
import html
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Dict, List, Optional

import requests

REQUEST_TIMEOUT = 15
USER_AGENT = "ContextWindowRAGChatbot/1.0 (image search)"


class ImageSearchError(RuntimeError):
    """Raised when an image provider fails."""


@dataclass(frozen=True)
class ImageResult:
    title: str
    thumb_url: str
    full_url: str
    page_url: str
    creator: str
    license: str
    provider: str


def extract_subject(request_text: str) -> str:
    """Extract the requested subject from natural-language image prompts."""

    text = (request_text or "").strip().rstrip("?.! ")

    patterns = [
        r"\b(?:images?|pictures?|photos?|pics?|illustrations?|diagrams?)"
        r"\s+(?:of|for|about|showing)\s+(.+)$",
        r"\b(?:search|find|show|display|get)\s+"
        r"(?:me\s+)?(?:images?|pictures?|photos?)\s+(?:of\s+)?(.+)$",
        r"\b(?:i\s+want|i\s+need)\s+(?:images?|pictures?|photos?)"
        r"\s+(?:of\s+)?(.+)$",
    ]

    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            subject = match.group(1).strip()
            subject = re.sub(
                r"\b(please|for me|thank you)\b",
                "",
                subject,
                flags=re.IGNORECASE,
            )
            return " ".join(subject.split()).strip(" ,.")

    return text


def _get_json(
    url: str,
    params: Optional[Dict] = None,
    headers: Optional[Dict] = None,
) -> Dict:
    request_headers = {"User-Agent": USER_AGENT}
    if headers:
        request_headers.update(headers)

    try:
        response = requests.get(
            url,
            params=params,
            headers=request_headers,
            timeout=REQUEST_TIMEOUT,
        )
    except requests.exceptions.Timeout as exc:
        raise ImageSearchError("The image service timed out.") from exc
    except requests.exceptions.RequestException as exc:
        raise ImageSearchError(
            "The image service could not be reached."
        ) from exc

    if response.status_code in (401, 403):
        raise ImageSearchError(
            "The image service rejected the API key. "
            "Check IMAGE_SEARCH_API_KEY."
        )

    if response.status_code == 429:
        raise ImageSearchError(
            "Image search rate limit reached. Try again later."
        )

    if response.status_code >= 400:
        raise ImageSearchError(
            f"Image service returned HTTP {response.status_code}."
        )

    try:
        return response.json()
    except ValueError as exc:
        raise ImageSearchError(
            "The image service returned invalid JSON."
        ) from exc


def _clean_text(value: str) -> str:
    value = html.unescape(str(value or ""))
    value = re.sub(r"<[^>]+>", " ", value)
    return " ".join(value.split())


def _result(
    title: str,
    thumbnail: str,
    full: str,
    page_url: str,
    creator: str,
    license_name: str,
    provider: str,
) -> Optional[ImageResult]:
    """Create a result only when it has a usable thumbnail."""

    if not thumbnail:
        return None

    if not thumbnail.startswith(("https://", "http://")):
        return None

    if full and not full.startswith(("https://", "http://")):
        full = thumbnail

    return ImageResult(
        title=_clean_text(title) or "Image result",
        thumb_url=thumbnail,
        full_url=full or thumbnail,
        page_url=page_url or "",
        creator=_clean_text(creator) or "Unknown creator",
        license=_clean_text(license_name) or "See source",
        provider=provider,
    )


def _search_openverse(
    query: str,
    count: int,
    api_key: str = "",
) -> List[ImageResult]:
    """Search openly licensed images using Openverse."""

    data = _get_json(
        "https://api.openverse.org/v1/images/",
        params={
            "q": query,
            "page_size": min(max(count * 5, 20), 40),
            "mature": "false",
        },
    )

    results = []

    for item in data.get("results", []):
        thumbnail = item.get("thumbnail") or item.get("url")
        full = item.get("url") or thumbnail

        license_code = (item.get("license") or "").upper()
        version = item.get("license_version") or ""

        license_name = (
            f"CC {license_code} {version}".strip()
            if license_code
            else "See source"
        )

        result = _result(
            title=item.get("title") or query,
            thumbnail=thumbnail,
            full=full,
            page_url=item.get("foreign_landing_url") or full,
            creator=item.get("creator") or "Unknown creator",
            license_name=license_name,
            provider="Openverse",
        )

        if result:
            results.append(result)

    return results


def _search_pexels(
    query: str,
    count: int,
    api_key: str,
) -> List[ImageResult]:
    """Search photographs using Pexels."""

    if not api_key:
        raise ImageSearchError(
            "Pexels requires IMAGE_SEARCH_API_KEY."
        )

    data = _get_json(
        "https://api.pexels.com/v1/search",
        params={
            "query": query,
            "per_page": min(max(count * 4, 20), 40),
        },
        headers={"Authorization": api_key},
    )

    results = []

    for item in data.get("photos", []):
        source = item.get("src") or {}

        thumbnail = (
            source.get("medium")
            or source.get("large")
            or source.get("original")
        )

        full = (
            source.get("large2x")
            or source.get("original")
            or thumbnail
        )

        result = _result(
            title=item.get("alt") or query,
            thumbnail=thumbnail,
            full=full,
            page_url=item.get("url", ""),
            creator=item.get("photographer") or "Unknown photographer",
            license_name="Pexels License",
            provider="Pexels",
        )

        if result:
            results.append(result)

    return results


def _search_unsplash(
    query: str,
    count: int,
    api_key: str,
) -> List[ImageResult]:
    """Search photographs using Unsplash."""

    if not api_key:
        raise ImageSearchError(
            "Unsplash requires IMAGE_SEARCH_API_KEY."
        )

    data = _get_json(
        "https://api.unsplash.com/search/photos",
        params={
            "query": query,
            "per_page": min(max(count * 5, 20), 30),
            "content_filter": "high",
        },
        headers={
            "Authorization": f"Client-ID {api_key}",
            "Accept-Version": "v1",
        },
    )

    results = []

    for item in data.get("results", []):
        urls = item.get("urls") or {}
        user = item.get("user") or {}
        links = item.get("links") or {}

        thumbnail = urls.get("small") or urls.get("thumb")
        full = urls.get("regular") or urls.get("full") or thumbnail

        title = (
            item.get("alt_description")
            or item.get("description")
            or query
        )

        result = _result(
            title=title,
            thumbnail=thumbnail,
            full=full,
            page_url=links.get("html", ""),
            creator=user.get("name") or "Unknown photographer",
            license_name="Unsplash License",
            provider="Unsplash",
        )

        if result:
            results.append(result)

    return results


def _search_pixabay(
    query: str,
    count: int,
    api_key: str,
) -> List[ImageResult]:
    """Search photographs using Pixabay."""

    if not api_key:
        raise ImageSearchError(
            "Pixabay requires IMAGE_SEARCH_API_KEY."
        )

    data = _get_json(
        "https://pixabay.com/api/",
        params={
            "key": api_key,
            "q": query,
            "image_type": "photo",
            "safesearch": "true",
            "per_page": min(max(count * 5, 20), 50),
        },
    )

    results = []

    for item in data.get("hits", []):
        thumbnail = item.get("webformatURL")
        full = item.get("largeImageURL") or thumbnail

        result = _result(
            title=item.get("tags") or query,
            thumbnail=thumbnail,
            full=full,
            page_url=item.get("pageURL", ""),
            creator=item.get("user") or "Unknown creator",
            license_name="Pixabay License",
            provider="Pixabay",
        )

        if result:
            results.append(result)

    return results


def _search_kalam_commons(count: int) -> List[ImageResult]:
    """Search the dedicated Wikimedia category for APJ Kalam."""

    data = _get_json(
        "https://commons.wikimedia.org/w/api.php",
        params={
            "action": "query",
            "format": "json",
            "generator": "categorymembers",
            "gcmtitle": "Category:Portraits of A. P. J. Abdul Kalam",
            "gcmtype": "file",
            "gcmlimit": min(max(count * 3, 20), 50),
            "prop": "imageinfo",
            "iiprop": "url|extmetadata",
            "iiurlwidth": 600,
        },
    )

    pages = (data.get("query") or {}).get("pages") or {}
    results = []

    for item in pages.values():
        info = (item.get("imageinfo") or [{}])[0]

        thumbnail = info.get("thumburl") or info.get("url")
        full = info.get("url") or thumbnail

        metadata = info.get("extmetadata") or {}

        def get_metadata(key: str, default: str) -> str:
            value = metadata.get(key) or {}
            return _clean_text(value.get("value") or default)

        result = _result(
            title=item.get("title") or "APJ Abdul Kalam",
            thumbnail=thumbnail,
            full=full,
            page_url=info.get("descriptionurl", ""),
            creator=get_metadata("Artist", "See Wikimedia source"),
            license_name=get_metadata(
                "LicenseShortName",
                "See source",
            ),
            provider="Wikimedia Commons",
        )

        if result:
            results.append(result)

    return results


def _is_apj_kalam_query(query: str) -> bool:
    normalized = " ".join(
        re.findall(r"[a-z]+", (query or "").lower())
    )

    return (
        "abdul kalam" in normalized
        or ("apj" in normalized and "kalam" in normalized)
    )


_PROVIDERS = {
    "openverse": _search_openverse,
    "pexels": _search_pexels,
    "unsplash": _search_unsplash,
    "pixabay": _search_pixabay,
}


def _thumbnail_loads(result: ImageResult) -> bool:
    """Check whether a thumbnail URL returns an image."""

    try:
        with requests.get(
            result.thumb_url,
            stream=True,
            timeout=8,
            headers={"User-Agent": "Mozilla/5.0"},
        ) as response:
            content_type = response.headers.get(
                "Content-Type", ""
            ).lower()

            return (
                response.status_code == 200
                and content_type.startswith("image/")
            )

    except requests.exceptions.RequestException:
        return False


def search_images(
    query: str,
    provider: str = "openverse",
    api_key: str = "",
    count: int = 8,
    verify: bool = True,
) -> List[ImageResult]:
    """Search for images across supported providers."""

    query = " ".join((query or "").split())
    query = extract_subject(query)

    if not query:
        raise ImageSearchError(
            "Please describe the image you want."
        )

    count = max(1, min(int(count), 30))

    # Keep the dedicated APJ Kalam image search.
    if _is_apj_kalam_query(query):
        candidates = _search_kalam_commons(count)
    else:
        provider_name = (provider or "openverse").strip().lower()
        handler = _PROVIDERS.get(provider_name)

        if handler is None:
            raise ImageSearchError(
                f"Unknown image provider '{provider_name}'. "
                "Choose openverse, unsplash, pexels or pixabay."
            )

        candidates = handler(query, count, api_key)

    # Remove duplicate image URLs.
    seen = set()
    unique = []

    for item in candidates:
        key = item.full_url or item.thumb_url

        if not key or key in seen:
            continue

        seen.add(key)
        unique.append(item)

    # Verify thumbnails, but do not reject all results if
    # the verification request is blocked by the image host.
    if verify and unique:
        with ThreadPoolExecutor(max_workers=8) as pool:
            checks = list(
                pool.map(_thumbnail_loads, unique)
            )

        verified = [
            item
            for item, good in zip(unique, checks)
            if good
        ]

        # Keep provider results as a fallback when hotlink
        # verification is blocked, so the UI can try loading them.
        if verified:
            unique = verified

    return unique[:count]


def generate_image(
    prompt: str,
    api_key: str,
    model: str = "gpt-image-1",
    base_url: str = "https://api.openai.com/v1",
    size: str = "1024x1024",
) -> bytes:
    """Generate an original image using an image generation API."""

    prompt = " ".join((prompt or "").split())

    if not prompt:
        raise ImageSearchError(
            "Please describe the image you want."
        )

    if not api_key:
        raise ImageSearchError(
            "Image generation is not configured. "
            "Set IMAGE_GEN_API_KEY in .env."
        )

    try:
        response = requests.post(
            f"{base_url.rstrip('/')}/images/generations",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "prompt": prompt,
                "size": size,
                "n": 1,
            },
            timeout=120,
        )

    except requests.exceptions.Timeout as exc:
        raise ImageSearchError(
            "Image generation timed out."
        ) from exc

    except requests.exceptions.RequestException as exc:
        raise ImageSearchError(
            "Image generation service could not be reached."
        ) from exc

    if response.status_code in (401, 403):
        raise ImageSearchError(
            "Image generation key was rejected."
        )

    if response.status_code == 429:
        raise ImageSearchError(
            "Image generation rate limit reached. Try again later."
        )

    if response.status_code >= 400:
        raise ImageSearchError(
            f"Image generation failed (HTTP {response.status_code})."
        )

    try:
        item = response.json()["data"][0]
    except (ValueError, KeyError, IndexError) as exc:
        raise ImageSearchError(
            "Image generation returned an invalid response."
        ) from exc

    if item.get("b64_json"):
        try:
            return base64.b64decode(item["b64_json"])
        except (ValueError, TypeError) as exc:
            raise ImageSearchError(
                "Generated image data was invalid."
            ) from exc

    if item.get("url"):
        try:
            download = requests.get(
                item["url"],
                timeout=60,
                headers={"User-Agent": USER_AGENT},
            )
            download.raise_for_status()

            if not download.headers.get(
                "Content-Type", ""
            ).lower().startswith("image/"):
                raise ImageSearchError(
                    "Generated image URL did not return an image."
                )

            return download.content

        except requests.exceptions.RequestException as exc:
            raise ImageSearchError(
                "Generated image could not be downloaded."
            ) from exc

    raise ImageSearchError(
        "Image generation returned no image."
    )
