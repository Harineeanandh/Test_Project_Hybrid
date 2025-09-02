import os
import sqlite3
import json
from contextlib import contextmanager
from datetime import datetime, timezone
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

# Path to the SQLite database file; defaults to 'briefs_hybrid.db' if not set in environment
DB_PATH = os.getenv("DB_PATH", "briefs_hybrid.db")


def init_db():
    """
    Initialize the database and create the 'briefs_hybrid' table if it does not exist.
    Columns:
        - id: Primary key, unique identifier for each brief
        - url: Original URL of the article
        - title: Article title
        - article_text: Full cleaned article text
        - summary: Generated summary (non-LLM or LLM refined)
        - keywords: JSON-encoded list of keywords
        - citations: JSON-encoded list of citations
        - created_at: Timestamp of when the brief was created (UTC)
        - hash: Hash of URL + article text for caching
    """
    with get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS briefs_hybrid (
                id TEXT PRIMARY KEY,
                url TEXT,
                title TEXT,
                article_text TEXT,
                summary TEXT,
                keywords TEXT,
                citations TEXT,
                created_at TEXT,
                hash TEXT
            )
            """
        )
        conn.commit()


@contextmanager
def get_conn():
    """
    Context manager for SQLite connection.
    Ensures the connection is properly closed after use.
    Returns a sqlite3.Connection with row_factory set to sqlite3.Row for dict-like access.
    """
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def now_utc_iso() -> str:
    """
    Returns the current UTC datetime as an ISO 8601 string.
    Useful for consistent timestamps in the database.
    """
    return datetime.now(timezone.utc).isoformat()


def insert_brief(record: dict):
    """
    Inserts a new brief record into the database.
    
    Parameters:
        record (dict): Must contain keys 'id', 'url', 'title', 'article_text', 'summary',
                       'keywords', 'citations', 'created_at', 'hash'.
    Notes:
        - 'keywords' and 'citations' are stored as JSON strings.
    """
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO briefs_hybrid
            (id, url, title, article_text, summary, keywords, citations, created_at, hash)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["id"],
                record["url"],
                record["title"],
                record["article_text"],
                record["summary"],
                json.dumps(record["keywords"]),
                json.dumps(record["citations"]),
                record["created_at"],
                record["hash"],
            ),
        )
        conn.commit()


def recent_brief_by_hash(h: str):
    """
    Fetch the most recent brief with the given hash.
    Useful for caching to avoid reprocessing identical content.
    
    Parameters:
        h (str): Hash string of URL + article text.
        
    Returns:
        dict: Brief record with JSON-decoded 'keywords' and 'citations', or None if not found.
    """
    with get_conn() as conn:
        cur = conn.execute(
            "SELECT * FROM briefs_hybrid WHERE hash = ? ORDER BY created_at DESC LIMIT 1", (h,)
        )
        row = cur.fetchone()
        if row:
            return dict(row) | {
                "keywords": json.loads(row["keywords"]),
                "citations": json.loads(row["citations"]),
            }
    return None


def get_brief_by_id(brief_id: str):
    """
    Fetch a brief by its unique ID.
    
    Parameters:
        brief_id (str): The 'id' field of the brief.
        
    Returns:
        dict: Brief record with JSON-decoded 'keywords' and 'citations', or None if not found.
    """
    with get_conn() as conn:
        cur = conn.execute("SELECT * FROM briefs_hybrid WHERE id = ?", (brief_id,))
        row = cur.fetchone()
        if row:
            return dict(row) | {
                "keywords": json.loads(row["keywords"]),
                "citations": json.loads(row["citations"]),
            }
    return None


def search_briefs(q: str, limit: int = 5):
    """
    Perform a simple TF-IDF search over all briefs in the database using 'title', 'summary', and 'keywords'.
    
    Parameters:
        q (str): Search query string.
        limit (int): Maximum number of results to return (default: 5).
        
    Returns:
        list[dict]: List of top matching briefs, each containing 'id', 'title', 'summary', 'created_at'.
    """
    # Fetch all briefs
    with get_conn() as conn:
        cur = conn.execute("SELECT id, title, summary, keywords, created_at FROM briefs_hybrid")
        rows = [dict(r) for r in cur.fetchall()]

    if not rows:
        return []

    # Build corpus: combine title, summary, and keywords for TF-IDF
    corpus = [
        f"{r['title']} {r['summary']} {' '.join(json.loads(r['keywords']))}" for r in rows
    ]
    
    # Compute TF-IDF vectors
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(corpus)
    query_vec = vectorizer.transform([q])
    
    # Compute cosine similarity scores
    scores = (tfidf_matrix @ query_vec.T).toarray().flatten()

    # Get top matches
    top_idx = np.argsort(scores)[::-1][:limit]
    result = []
    for i in top_idx:
        if scores[i] > 0:
            r = rows[i]
            result.append(
                {
                    "id": r["id"],
                    "title": r["title"],
                    "summary": r["summary"],
                    "created_at": r["created_at"],
                }
            )
    return result
