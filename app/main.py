import os
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, HttpUrl
import httpx
from datetime import datetime, timezone
from fastapi import Query

from app import store, llm
from app import nlp

app = FastAPI(title="URL Briefs API (Hybrid)", debug=bool(os.getenv("DEBUG", False)))
store.init_db()


class BriefCreate(BaseModel):
    url: HttpUrl


class BriefOut(BaseModel):
    id: str
    url: str
    title: str
    summary: str
    keywords: List[str]
    citations: List[dict]
    created_at: str


@app.get("/health_hybrid")
def health():
    with store.get_conn() as c:
        try:
            cur = c.execute("SELECT COUNT(1) FROM briefs_hybrid")
            n = cur.fetchone()[0]
        except Exception:
            n = 0
    return {"status": "ok", "cache_items": n, "llm": bool(os.getenv("LLM_API_KEY"))}


@app.post("/briefs_hybrid", response_model=BriefOut)
def create_brief(body: BriefCreate, use_llm: bool = Query(True, description="Use LLM for summary if True")):
    url = str(body.url).strip()
    if not url:
        raise HTTPException(status_code=400, detail="Empty URL")

    # --- fetch raw HTML ---
    try:
        resp = httpx.get(url, timeout=10.0, follow_redirects=True)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Fetch error: {e}")
    if resp.status_code >= 400:
        raise HTTPException(status_code=422, detail=f"HTTP {resp.status_code} error")
    content_type = resp.headers.get("content-type", "").lower()
    if "text/html" not in content_type and "text/plain" not in content_type:
        raise HTTPException(status_code=422, detail="Empty or non-HTML content")

    # --- extract text ---
    try:
        if "text/html" in content_type:
            title, text = nlp.clean_html_to_text(resp.text, url)

        else:
            title, text = nlp.handle_plain_text(resp.text, url)
    except Exception:
        title, text = nlp.clean_html_to_text(resp.text, url)

    # --- DEBUG: print raw HTML and cleaned text ---
    print("\n--- CLEANED TEXT ---\n")
    print(text[:100000])
    print("\n--- END CLEANED TEXT ---\n")

    if not text.strip():
        reason = nlp.detect_non_article(resp.text)
        detail_msg = "No text extracted"
        if reason:
            detail_msg += f": {reason}"
        raise HTTPException(status_code=422, detail=detail_msg)

    # --- compute hash for caching ---
    h = nlp.sha256_str(url + "|" + text)

    # --- cache check ---
    cached = store.recent_brief_by_hash(h)
    if cached:
        try:
            created_dt = datetime.fromisoformat(cached["created_at"])
            if (datetime.now(timezone.utc) - created_dt).total_seconds() < 86400:
                return {
                    "id": cached["id"],
                    "url": cached["url"],
                    "title": cached["title"],
                    "summary": cached["summary"],
                    "keywords": cached["keywords"],
                    "citations": cached["citations"],
                    "created_at": cached["created_at"],
                }
        except Exception:
            pass

    # --- split cleaned text into paragraph-wise sentences ---
    # Treat each newline-block as a paragraph
    items = [(p, False) for p in text.split("\n") if p.strip()]
    paragraphs_sentences, paragraph_headings = nlp.split_sentences(items)

    # --- summarize article using paragraph-wise sentences ---
    summary = nlp.summarize_article(paragraphs_sentences, paragraph_headings)

    # --- extract keywords & citations from full cleaned text ---
    keywords = nlp.extract_keywords([text], top_k=10)
    citations = nlp.find_citations(summary.split(". "), text, max_cites=3)

    # --- optional LLM refinement ---
    if use_llm:
       llm_key = os.getenv("LLM_API_KEY")
       if llm_key:
         try:
            llm_summary = llm.produce_summary(full_text=text, title=title)
            if llm_summary and llm_summary.strip():
                summary = llm_summary.strip()
                print("[LLM] Summary refinement applied")
         except Exception as e:
            print("LLM summary failed, falling back to non-LLM:", e)

    # --- store in DB ---
    doc_id = h[:16]
    record = {
        "id": doc_id,
        "url": url,
        "title": title or url,
        "article_text": text,
        "summary": summary,
        "keywords": keywords,
        "citations": citations,
        "created_at": store.now_utc_iso(),
        "hash": h,
    }
    store.insert_brief(record)

    return {
        "id": doc_id,
        "url": url,
        "title": title,
        "summary": summary,
        "keywords": keywords,
        "citations": citations,
        "created_at": record["created_at"],
    }

@app.get("/briefs_hybrid/{brief_id}")
def get_brief(brief_id: str):
    doc = store.get_brief_by_id(brief_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Not found")
    return doc


@app.get("/briefs_hybrid")
def search(q: Optional[str] = None):
    if not q:
        return []
    hits = store.search_briefs(q, limit=5)
    return [
        {
            "id": h["id"],
            "title": h["title"],
            "summary": h["summary"],
            "created_at": h["created_at"],
        }
        for h in hits
    ]
