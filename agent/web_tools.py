"""Small read-only public-web tools with bounded responses and URL checks."""

from html.parser import HTMLParser
import ipaddress
import socket
import xml.etree.ElementTree as ET
from urllib.parse import parse_qs, urljoin, urlsplit

import requests


USER_AGENT = "Mini19ResearchAgent/1.0 (read-only content retrieval)"
MAX_RESPONSE_BYTES = 2_000_000


class _TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.skip_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag.lower() in {"script", "style", "noscript", "svg", "iframe"}:
            self.skip_depth += 1
        elif tag.lower() in {"p", "div", "li", "h1", "h2", "h3", "br", "article"}:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag.lower() in {"script", "style", "noscript", "svg", "iframe"} and self.skip_depth:
            self.skip_depth -= 1
        elif tag.lower() in {"p", "div", "li", "h1", "h2", "h3", "article"}:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.skip_depth and data.strip():
            self.parts.append(data.strip())


class _SearchResults(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.items = []
        self.current = None
        self.capture = None
        self.snippet_tag = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        classes = set(attrs.get("class", "").split())
        if tag == "a" and classes.intersection({"result__a", "result-link"}):
            if self.current is not None:
                self.items.append(self.current)
            self.current = {"title": "", "url": attrs.get("href", "")}
            self.capture = "title"
        elif self.current is not None and classes.intersection(
            {"result__snippet", "result-snippet"}
        ):
            self.capture = "snippet"
            self.snippet_tag = tag

    def handle_endtag(self, tag):
        if tag == "a" and self.current is not None and self.capture == "title":
            self.capture = None
        elif self.current is not None and self.capture == "snippet" and tag == self.snippet_tag:
            self.items.append(self.current)
            self.current = None
            self.capture = None
            self.snippet_tag = None

    def close(self):
        super().close()
        if self.current is not None:
            self.items.append(self.current)
            self.current = None

    def handle_data(self, data):
        if self.current is not None and self.capture:
            self.current[self.capture] = (self.current.get(self.capture, "") + " " + data).strip()


def _validate_public_https_url(url):
    if not isinstance(url, str) or len(url) > 2048:
        raise ValueError("URL must be a string no longer than 2048 characters.")
    parts = urlsplit(url.strip())
    if parts.scheme != "https" or not parts.hostname or parts.username or parts.password:
        raise ValueError("Only public HTTPS URLs are supported.")
    if parts.port not in (None, 443):
        raise ValueError("Non-standard ports are not allowed.")
    hostname = parts.hostname.rstrip(".").lower()
    if hostname == "localhost" or hostname.endswith(".localhost") or hostname.endswith(".local"):
        raise ValueError("Local network URLs are not allowed.")
    try:
        addresses = {item[4][0] for item in socket.getaddrinfo(hostname, 443, type=socket.SOCK_STREAM)}
    except OSError as exc:
        raise ValueError("The website host could not be resolved.") from exc
    if not addresses or any(not ipaddress.ip_address(address).is_global for address in addresses):
        raise ValueError("Private or non-public network addresses are not allowed.")
    return parts


def _bounded_get(url, *, params=None, allow_pdf=False, allow_xml=False):
    current = url
    for _ in range(4):
        _validate_public_https_url(current)
        response = requests.get(
            current,
            params=params if current == url else None,
            headers={"User-Agent": USER_AGENT, "Accept": "text/html,text/plain,application/pdf;q=0.9"},
            timeout=(4, 8),
            stream=True,
            allow_redirects=False,
        )
        if response.is_redirect:
            location = response.headers.get("Location")
            response.close()
            if not location:
                raise ValueError("Website returned an invalid redirect.")
            current = urljoin(current, location)
            continue
        response.raise_for_status()
        content_type = response.headers.get("Content-Type", "").lower()
        is_pdf = "application/pdf" in content_type or current.lower().split("?", 1)[0].endswith(".pdf")
        is_xml = allow_xml and any(
            kind in content_type
            for kind in ("application/rss+xml", "application/xml", "text/xml")
        )
        if not ("text/html" in content_type or "text/plain" in content_type or is_xml or (allow_pdf and is_pdf)):
            response.close()
            raise ValueError("Only HTML, plain-text, or PDF pages can be read.")
        declared = response.headers.get("Content-Length")
        if declared and int(declared) > MAX_RESPONSE_BYTES:
            response.close()
            raise ValueError("The page is larger than the 2 MB safety limit.")
        body = bytearray()
        try:
            for chunk in response.iter_content(65536):
                body.extend(chunk)
                if len(body) > MAX_RESPONSE_BYTES:
                    raise ValueError("The page exceeded the 2 MB safety limit.")
        finally:
            response.close()
        encoding = response.encoding or "utf-8"
        return current, content_type, bytes(body), encoding
    raise ValueError("The page exceeded the redirect limit.")


def search_web(query, max_results=5):
    query = query.strip() if isinstance(query, str) else ""
    if not 2 <= len(query) <= 300:
        raise ValueError("Search query must be 2–300 characters.")
    if isinstance(max_results, bool) or not isinstance(max_results, int) or not 1 <= max_results <= 5:
        raise ValueError("max_results must be an integer from 1 to 5.")
    provider_errors = []
    for endpoint in (
        "https://html.duckduckgo.com/html/",
        "https://lite.duckduckgo.com/lite/",
    ):
        try:
            _, _, html_bytes, encoding = _bounded_get(endpoint, params={"q": query})
            parser = _SearchResults()
            parser.feed(html_bytes.decode(encoding, errors="replace"))
            parser.close()
            results = _normalize_search_results(parser.items, max_results)
            if results:
                return {"query": query, "results": results, "source": "DuckDuckGo search"}
            provider_errors.append("DuckDuckGo returned no parseable results")
        except (requests.RequestException, ValueError, OSError) as exc:
            provider_errors.append(type(exc).__name__)

    # RSS provides a simpler response format than the HTML result page and
    # acts as an independent fallback when DuckDuckGo changes its markup.
    try:
        _, _, rss_bytes, _ = _bounded_get(
            "https://www.bing.com/search",
            params={"format": "rss", "q": query},
            allow_xml=True,
        )
        root = ET.fromstring(rss_bytes)
        results = []
        for item in root.findall(".//item"):
            title = (item.findtext("title") or "").strip()
            target = (item.findtext("link") or "").strip()
            snippet = (item.findtext("description") or "").strip()
            if title and urlsplit(target).scheme == "https":
                results.append({"title": title[:240], "url": target[:2048], "snippet": snippet[:700]})
            if len(results) >= max_results:
                break
        if results:
            return {"query": query, "results": results, "source": "Bing RSS search"}
        provider_errors.append("Bing RSS returned no parseable results")
    except (requests.RequestException, ValueError, OSError, ET.ParseError) as exc:
        provider_errors.append(type(exc).__name__)

    raise RuntimeError(
        "Web search is unavailable: " + "; ".join(provider_errors)
    )


def _normalize_search_results(items, max_results):
    results = []
    for item in items:
        target = item.get("url", "")
        if target.startswith("//"):
            target = "https:" + target
        parsed_target = urlsplit(target)
        redirect = parse_qs(parsed_target.query).get("uddg")
        if redirect:
            target = redirect[0]
        if urlsplit(target).scheme == "https" and item.get("title"):
            results.append({
                "title": item["title"][:240],
                "url": target[:2048],
                "snippet": item.get("snippet", "")[:700],
            })
        if len(results) >= max_results:
            break
    return results


def fetch_webpage(url):
    final_url, content_type, raw_bytes, encoding = _bounded_get(url, allow_pdf=True)
    if "application/pdf" in content_type or final_url.lower().split("?", 1)[0].endswith(".pdf"):
        try:
            from pypdf import PdfReader
            import io
        except ImportError as exc:
            raise ValueError("Reading PDF links needs pypdf. Install it with: .\\.venv\\Scripts\\python.exe -m pip install pypdf") from exc
        try:
            reader = PdfReader(io.BytesIO(raw_bytes), strict=False)
            text = "\n".join((page.extract_text() or "") for page in reader.pages[:100])
        except Exception as exc:
            raise ValueError("The linked PDF could not be read or is encrypted.") from exc
        content_type = "application/pdf"
    else:
        raw = raw_bytes.decode(encoding, errors="replace")
        if "text/plain" in content_type:
            text = raw
        else:
            parser = _TextExtractor()
            parser.feed(raw)
            text = "\n".join(parser.parts)
    cleaned = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    return {
        "url": final_url,
        "content_type": content_type,
        "content": cleaned[:12000],
        "truncated": len(cleaned) > 12000,
    }
