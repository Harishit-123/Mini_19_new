import pytest

from agent import web_tools


def test_duckduckgo_html_result_markup_is_parsed():
    parser = web_tools._SearchResults()
    parser.feed(
        '<div class="result"><a class="result__a" '
        'href="https://example.com/story">A result</a>'
        '<a class="result__snippet">A short summary</a></div>'
    )
    parser.close()
    results = web_tools._normalize_search_results(parser.items, 3)
    assert results == [{
        "title": "A result",
        "url": "https://example.com/story",
        "snippet": "A short summary",
    }]


def test_duckduckgo_lite_result_markup_is_parsed():
    parser = web_tools._SearchResults()
    parser.feed(
        '<tr><td><a class="result-link" href="https://example.com/lite">'
        'Lite result</a></td></tr>'
        '<tr><td class="result-snippet">Lite summary</td></tr>'
    )
    parser.close()
    results = web_tools._normalize_search_results(parser.items, 3)
    assert results[0]["title"] == "Lite result"
    assert results[0]["url"] == "https://example.com/lite"


def test_search_uses_bing_rss_when_duckduckgo_has_no_results(monkeypatch):
    calls = []
    rss = b"""<?xml version='1.0'?>
    <rss><channel><item><title>Search result</title>
    <link>https://example.com/result</link><description>Useful summary</description>
    </item></channel></rss>"""

    def fake_get(url, *, params=None, allow_pdf=False, allow_xml=False):
        calls.append((url, allow_xml))
        if "bing.com" in url:
            return url, "application/rss+xml", rss, "utf-8"
        return url, "text/html", b"<html><body>No result markup</body></html>", "utf-8"

    monkeypatch.setattr(web_tools, "_bounded_get", fake_get)
    result = web_tools.search_web("a test query", 2)
    assert result["source"] == "Bing RSS search"
    assert result["results"][0]["title"] == "Search result"
    assert calls[-1] == ("https://www.bing.com/search", True)


def test_search_reports_provider_failure_if_all_providers_fail(monkeypatch):
    def fail(*args, **kwargs):
        raise ValueError("unavailable")

    monkeypatch.setattr(web_tools, "_bounded_get", fail)
    with pytest.raises(RuntimeError, match="Web search is unavailable"):
        web_tools.search_web("a test query", 2)
