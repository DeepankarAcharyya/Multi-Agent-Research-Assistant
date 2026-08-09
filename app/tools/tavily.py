from typing import Any

from pydantic import BaseModel, Field


class SearchResult(BaseModel):
    title: str
    url: str
    content: str


class SearchOutcome(BaseModel):
    results: list[SearchResult] = Field(default_factory=list)
    degraded: bool = False
    error: str | None = None


class TavilySearch:
    """Web search with graceful degradation.

    Search is evidence, not infrastructure: a search failure must downgrade
    the advice, never end the session.
    """

    def __init__(self, api_key: str | None, client: Any | None = None) -> None:
        self.api_key = api_key
        self._client = client

    def _get_client(self) -> Any | None:
        """May raise: the import and the constructor are both fallible.
        `search` owns the guard so every failure becomes a degraded outcome."""
        if self._client is not None:
            return self._client
        if not self.api_key:
            return None
        from tavily import TavilyClient

        self._client = TavilyClient(api_key=self.api_key)
        return self._client

    def search(self, query: str, max_results: int = 5) -> SearchOutcome:
        try:
            client = self._get_client()
        except Exception as exc:
            # ImportError from the lazy import, or a constructor failure.
            return SearchOutcome(degraded=True, error=f"{type(exc).__name__}: {exc}")
        if client is None:
            return SearchOutcome(degraded=True, error="no TAVILY_API_KEY configured")
        try:
            payload = client.search(query, max_results=max_results)
        except Exception as exc:
            return SearchOutcome(degraded=True, error=f"{type(exc).__name__}: {exc}")

        results: list[SearchResult] = []
        for entry in (payload or {}).get("results", [])[:max_results]:
            try:
                results.append(
                    SearchResult(
                        title=str(entry["title"]),
                        url=str(entry["url"]),
                        content=str(entry.get("content", "")),
                    )
                )
            except (KeyError, TypeError):
                continue
        return SearchOutcome(results=results)
