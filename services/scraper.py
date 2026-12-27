"""Company context scraper powered by Jina Reader (https://r.jina.ai/)."""

from __future__ import annotations

import ipaddress
import re
from urllib.parse import urlparse

import requests

import config


def normalize_url(raw_url: str) -> str:
    """Validate and normalize a company URL to http(s)://..."""
    url = (raw_url or "").strip()
    if not url:
        raise ValueError("Company URL is required.")
    if "://" not in url:
        url = "https://" + url

    parsed = urlparse(url)
    if parsed.scheme.lower() not in ("http", "https"):
        raise ValueError("Only http and https URLs are supported.")
    if not parsed.hostname:
        raise ValueError("Invalid URL: missing hostname.")

    host = parsed.hostname.lower()
    if host in ("localhost", "localhost.localdomain") or host.endswith(".local"):
        raise ValueError("Localhost URLs are not allowed.")

    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None
    if ip and (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved):
        raise ValueError("Private or internal IP addresses are not allowed.")

    return url


def _extract_title(markdown_text: str, fallback_url: str) -> str:
    """Extract a readable page title from Jina Reader markdown output."""
    match = re.search(r"^Title:\s*(.+)$", markdown_text, flags=re.MULTILINE)
    if match:
        return match.group(1).strip()

    heading = re.search(r"^#\s+(.+)$", markdown_text, flags=re.MULTILINE)
    if heading:
        return heading.group(1).strip()[:120]

    parsed = urlparse(fallback_url)
    return parsed.hostname or fallback_url


def fetch_company_context(raw_url: str) -> dict:
    """Fetch clean markdown context for a company website via r.jina.ai."""
    try:
        url = normalize_url(raw_url)
    except ValueError as exc:
        return {
            "ok": False,
            "url": raw_url,
            "source_url": None,
            "title": "",
            "content": "",
            "char_count": 0,
            "truncated": False,
            "error": str(exc),
        }

    reader_url = f"{config.JINA_READER_BASE}{url}"
    headers = {
        "Accept": "text/markdown",
        "User-Agent": "RoleFit-Local-Assistant/1.0",
    }
    if config.JINA_API_KEY:
        headers["Authorization"] = f"Bearer {config.JINA_API_KEY}"

    try:
        resp = requests.get(reader_url, headers=headers, timeout=config.SCRAPE_TIMEOUT)
    except requests.Timeout:
        return {
            "ok": False,
            "url": url,
            "source_url": reader_url,
            "title": "",
            "content": "",
            "char_count": 0,
            "truncated": False,
            "error": f"Timed out after {config.SCRAPE_TIMEOUT}s while fetching via r.jina.ai.",
        }
    except requests.RequestException as exc:
        return {
            "ok": False,
            "url": url,
            "source_url": reader_url,
            "title": "",
            "content": "",
            "char_count": 0,
            "truncated": False,
            "error": f"Network error fetching company page: {exc}",
        }

    if resp.status_code != 200:
        snippet = (resp.text or "").strip()[:240]
        return {
            "ok": False,
            "url": url,
            "source_url": reader_url,
            "title": "",
            "content": "",
            "char_count": 0,
            "truncated": False,
            "error": f"r.jina.ai returned HTTP {resp.status_code}. {snippet}".strip(),
        }

    content = (resp.text or "").strip()
    if not content:
        return {
            "ok": False,
            "url": url,
            "source_url": reader_url,
            "title": "",
            "content": "",
            "char_count": 0,
            "truncated": False,
            "error": "No readable text was returned for this URL. Try pasting context manually.",
        }

    # Collapse excessive blank lines to save prompt tokens
    content = re.sub(r"\n{3,}", "\n\n", content)
    truncated = len(content) > config.SCRAPE_MAX_CHARS
    if truncated:
        content = content[: config.SCRAPE_MAX_CHARS].rstrip() + "\n\n[Truncated]"

    return {
        "ok": True,
        "url": url,
        "source_url": reader_url,
        "title": _extract_title(content, url),
        "content": content,
        "char_count": len(content),
        "truncated": truncated,
        "error": None,
    }
