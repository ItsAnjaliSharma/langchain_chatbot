"""Live DuckDuckGo web search helper for real-time knowledge."""

from __future__ import annotations

from dataclasses import dataclass

from ddgs import DDGS


@dataclass(frozen=True)
class WebSearchResult:
    """A single web search hit."""

    title: str
    href: str
    body: str


def search_web_ddg(query: str, max_results: int = 5) -> tuple[list[WebSearchResult], str | None]:
    """Search DuckDuckGo and return (results, optional_error_message)."""
    try:
        raw_results = DDGS().text(query, max_results=max_results)
        results = [
            WebSearchResult(
                title=str(item.get("title", "Web Result")),
                href=str(item.get("href", "")),
                body=str(item.get("body", "")),
            )
            for item in (raw_results or [])
        ]
        return results, None
    except Exception as exc:
        return [], f"Web search unavailable ({exc})"


def format_web_results(results: list[WebSearchResult]) -> tuple[str, list[str]]:
    """Format web search results into prompt context and markdown citations."""
    if not results:
        return "", []

    context_parts: list[str] = []
    citations: list[str] = []
    for idx, res in enumerate(results, start=1):
        tag = f"[W{idx}]"
        citations.append(f"{tag} [{res.title}]({res.href})")
        context_parts.append(
            f"Web Source {tag} ({res.title} - {res.href}):\n{res.body}"
        )

    return "\n\n---\n\n".join(context_parts), citations
