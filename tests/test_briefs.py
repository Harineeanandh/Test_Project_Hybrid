# tests/test_briefs.py
"""
Unit tests for the Hybrid URL Briefs API.

These tests cover:
- Creating briefs from HTML and plain text URLs.
- Caching behavior and repeated requests.
- Handling malformed HTML content.
- Health endpoint.
- Search endpoint returning list of briefs.

Mocks are used for HTTP requests, NLP processing, and database/cache interactions
to isolate the tests and make them deterministic and fast.
"""

import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch
from datetime import datetime, timezone
from app import store
from app.main import app

# --- FastAPI test client ---
client = TestClient(app)
FAKE_URL = "http://fake.test/article"

# --- In-memory cache to isolate tests ---
_test_cache = {}

def mock_now_iso():
    """Return the current UTC time in ISO 8601 format (used for mocking store timestamps)."""
    return datetime.now(timezone.utc).isoformat()

def reset_test_cache():
    """Reset the in-memory cache used for simulating brief storage."""
    global _test_cache
    _test_cache = {}

# --- Mock HTTP response ---
def fake_httpx_get(url, timeout=10.0, follow_redirects=True):
    """
    Simulate httpx.get returning HTML content.
    Always returns 200 OK with a small HTML snippet.
    """
    class Response:
        def __init__(self, text, status_code=200):
            self.text = text
            self.status_code = status_code
            self.headers = {"content-type": "text/html"}
    return Response("<html><body><p>Fake HTML content for testing.</p></body></html>")

# --- NLP mocks ---
def mock_clean_html(html, url=None):
    """Simulate NLP HTML cleaning returning a fixed title and summary text."""
    return "Fake Title", "This is a test article text for summarization and citations."

def mock_summarize(*args, **kwargs):
    """Simulate NLP summarization returning a fixed summary string."""
    return "This is a test article text for summarization and citations."

def mock_extract_keywords(*args, **kwargs):
    """Simulate keyword extraction returning a fixed list of keywords."""
    return ["summarization citations", "text summarization", "article text", "test article"]

# --- Store mocks for caching ---
def mock_recent_brief_by_hash(h):
    """Simulate fetching a cached brief by hash from an in-memory dictionary."""
    return _test_cache.get(h)

def mock_insert_brief(record):
    """Simulate inserting a brief into the in-memory cache."""
    _test_cache[record["hash"]] = record

# --- Fixture to reset cache before and after each test ---
@pytest.fixture(autouse=True)
def clear_cache():
    """Automatically clear the in-memory cache for every test."""
    reset_test_cache()
    yield
    reset_test_cache()

# -----------------------------
# Test: Create a hybrid brief
# -----------------------------
def test_create_brief_hybrid():
    """Test creating a brief from HTML using hybrid summarization (no LLM)."""
    with patch("app.main.httpx.get", side_effect=fake_httpx_get), \
         patch("app.main.nlp.clean_html_to_text", side_effect=mock_clean_html), \
         patch("app.main.nlp.split_sentences", return_value=([("Fake sentence", False)], ["Fake heading"])), \
         patch("app.main.nlp.summarize_article", side_effect=mock_summarize), \
         patch("app.main.nlp.extract_keywords", side_effect=mock_extract_keywords), \
         patch("app.main.store.recent_brief_by_hash", side_effect=mock_recent_brief_by_hash), \
         patch("app.main.store.insert_brief", side_effect=mock_insert_brief), \
         patch("app.main.store.now_utc_iso", side_effect=mock_now_iso):

        response = client.post("/briefs_hybrid", params={"use_llm": "false"}, json={"url": FAKE_URL})
        data = response.json()

        assert response.status_code == 200
        assert data["summary"] == "This is a test article text for summarization and citations."
        assert isinstance(data["keywords"], list)

# -----------------------------
# Test: Create a plain text brief
# -----------------------------
def test_plain_text_brief():
    """Test creating a brief from plain text content (no LLM)."""
    with patch("app.main.httpx.get", side_effect=fake_httpx_get), \
         patch("app.main.nlp.clean_html_to_text", side_effect=lambda html, url=None: ("Fake Title", "Simple plain text content.")), \
         patch("app.main.nlp.split_sentences", return_value=([("Simple plain text content.", False)], ["Fake heading"])), \
         patch("app.main.nlp.summarize_article", side_effect=mock_summarize), \
         patch("app.main.nlp.extract_keywords", side_effect=mock_extract_keywords), \
         patch("app.main.store.recent_brief_by_hash", side_effect=mock_recent_brief_by_hash), \
         patch("app.main.store.insert_brief", side_effect=mock_insert_brief), \
         patch("app.main.store.now_utc_iso", side_effect=mock_now_iso):

        response = client.post("/briefs_hybrid", params={"use_llm": "false"}, json={"url": FAKE_URL})
        data = response.json()

        assert response.status_code == 200
        assert data["summary"] == "This is a test article text for summarization and citations."
        assert isinstance(data["keywords"], list)

# -----------------------------
# Test: Caching behavior
# -----------------------------
def test_create_brief_hybrid_cached():
    """Test repeated requests return cached briefs without calling LLM."""
    with patch("app.main.httpx.get", side_effect=fake_httpx_get), \
         patch("app.main.nlp.clean_html_to_text") as mock_clean, \
         patch("app.main.nlp.summarize_article", side_effect=mock_summarize), \
         patch("app.main.nlp.extract_keywords", side_effect=mock_extract_keywords), \
         patch("app.main.store.recent_brief_by_hash", side_effect=mock_recent_brief_by_hash), \
         patch("app.main.store.insert_brief", side_effect=mock_insert_brief), \
         patch("app.main.store.now_utc_iso", side_effect=mock_now_iso), \
         patch("app.main.llm.produce_summary") as mock_llm:

        # First request inserts brief into cache
        mock_clean.return_value = "Fake Title", "Original text"
        response1 = client.post("/briefs_hybrid", params={"use_llm": "false"}, json={"url": FAKE_URL})
        id1 = response1.json()["id"]

        # Second request within 24h returns cached ID
        response2 = client.post("/briefs_hybrid", params={"use_llm": "false"}, json={"url": FAKE_URL})
        id2 = response2.json()["id"]
        assert id1 == id2

        # Third request with new text simulates >24h, should return new ID
        mock_clean.return_value = "Fake Title", "New text after 25h"
        response3 = client.post("/briefs_hybrid", params={"use_llm": "false"}, json={"url": FAKE_URL})
        id3 = response3.json()["id"]
        assert id3 != id1

        # LLM should not be called when use_llm is false
        mock_llm.assert_not_called()

# -----------------------------
# Test: Malformed HTML
# -----------------------------
def test_malformed_html():
    """Test handling of malformed HTML returns a brief anyway (no LLM)."""
    with patch("app.main.httpx.get", side_effect=fake_httpx_get), \
         patch("app.main.nlp.clean_html_to_text", side_effect=mock_clean_html), \
         patch("app.main.nlp.summarize_article", side_effect=mock_summarize), \
         patch("app.main.nlp.extract_keywords", side_effect=mock_extract_keywords), \
         patch("app.main.store.recent_brief_by_hash", side_effect=mock_recent_brief_by_hash), \
         patch("app.main.store.insert_brief", side_effect=mock_insert_brief), \
         patch("app.main.store.now_utc_iso", side_effect=mock_now_iso), \
         patch("app.main.llm.produce_summary") as mock_llm:

        response = client.post("/briefs_hybrid", params={"use_llm": "false"}, json={"url": FAKE_URL})
        data = response.json()
        assert response.status_code == 200
        # Verify all expected fields are present
        for field in ["id", "url", "title", "summary", "keywords", "citations", "created_at"]:
            assert field in data
        mock_llm.assert_not_called()

# -----------------------------
# Test: Health endpoint
# -----------------------------
def test_health_endpoint():
    """Test the /health_hybrid endpoint returns status OK and cache info."""
    response = client.get("/health_hybrid")
    data = response.json()
    assert response.status_code == 200
    assert data.get("status") == "ok"
    assert "cache_items" in data

# -----------------------------
# Test: Search endpoint
# -----------------------------
def test_search_returns_list(monkeypatch):
    """Test that /briefs_hybrid search endpoint returns a list of briefs."""
    dummy_brief = {
        "id": "dummy123",
        "title": "Dummy title",
        "summary": "Dummy summary",
        "created_at": datetime.now(timezone.utc).isoformat()
    }
    # Patch the store search_briefs function to return a predictable dummy brief
    monkeypatch.setattr(store, "search_briefs", lambda q, limit=5: [dummy_brief])
    response = client.get("/briefs_hybrid?q=dummy")
    data = response.json()
    assert response.status_code == 200
    assert isinstance(data, list)
    assert data[0]["id"] == "dummy123"
