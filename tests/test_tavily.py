from app.tools.tavily import SearchOutcome, TavilySearch


class FakeClient:
    def __init__(self, payload=None, raises=None):
        self.payload = payload or {"results": []}
        self.raises = raises
        self.calls = []

    def search(self, query, max_results, **kwargs):
        self.calls.append((query, max_results))
        if self.raises:
            raise self.raises
        return self.payload


def test_search_maps_results():
    client = FakeClient({"results": [
        {"title": "Rate limiting", "url": "https://example.com/a", "content": "token bucket"},
    ]})
    outcome = TavilySearch(api_key="k", client=client).search("rate limiting")
    assert outcome.degraded is False
    assert outcome.results[0].url == "https://example.com/a"


def test_search_caps_results_at_max_results():
    client = FakeClient({"results": [
        {"title": f"t{i}", "url": f"https://e/{i}", "content": "c"} for i in range(10)
    ]})
    outcome = TavilySearch(api_key="k", client=client).search("q", max_results=3)
    assert len(outcome.results) == 3
    assert client.calls == [("q", 3)]


def test_missing_api_key_degrades_rather_than_raising():
    outcome = TavilySearch(api_key=None).search("q")
    assert outcome == SearchOutcome(results=[], degraded=True, error="no TAVILY_API_KEY configured")


def test_client_exception_degrades_rather_than_raising():
    client = FakeClient(raises=RuntimeError("rate limited"))
    outcome = TavilySearch(api_key="k", client=client).search("q")
    assert outcome.degraded is True
    assert "rate limited" in (outcome.error or "")
    assert outcome.results == []


def test_malformed_result_entries_are_skipped_not_fatal():
    client = FakeClient({"results": [{"no": "url"}, {"title": "ok", "url": "https://e", "content": "c"}]})
    outcome = TavilySearch(api_key="k", client=client).search("q")
    assert [r.url for r in outcome.results] == ["https://e"]
    assert outcome.degraded is False


def test_client_construction_failure_degrades_rather_than_raising(monkeypatch):
    """Regression test: _get_client() failures (import or constructor) must be caught.

    Without the fix, an ImportError or constructor exception would propagate out of search(),
    ending the session. This test forces a failure in _get_client() and verifies it degrades.
    """
    search = TavilySearch(api_key="k")
    monkeypatch.setattr(
        TavilySearch, "_get_client", lambda self: (_ for _ in ()).throw(RuntimeError("bad key"))
    )
    outcome = search.search("q")
    assert outcome.degraded is True
    assert "bad key" in (outcome.error or "")
    assert outcome.results == []
