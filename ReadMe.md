# URL Briefs API (FastAPI)

A small service that fetches an article URL, cleans it, builds a 3–5 sentence **summary**, returns **keywords**, and includes **citations** (character offsets) from the cleaned article text. Results are cached in SQLite for 24 hours.

The solution relies on **both non-LLM and LLM approaches**:  
- A **rule-based NLP pipeline** (7 steps) ensures summaries are always available.  
- An **LLM refinement step** can be optionally applied (`use_llm=true`).  
- If the LLM fails, the **non-LLM fallback pipeline** still guarantees a coherent summary.  

---

## Quickstart

```bash
make setup   # create venv, install deps, download NLTK punkt
make run     # start uvicorn on http://127.0.0.1:9000
```

Run directly (without Makefile):

```bash
uvicorn app.main:app --host 0.0.0.0 --port 9000 --reload
```

---

## Endpoints

### Create a new brief
```bash
curl -X POST "http://localhost:9000/briefs_hybrid?use_llm=false" \
  -H "Content-Type: application/json" \
  -d '{"url":"URL"}'
```

### Get a brief by ID
```bash
curl -X GET "http://localhost:9000/briefs_hybrid/{id}"
```

### Search briefs
```bash
curl -X GET "http://localhost:9000/briefs_hybrid?q=keyword"
```

### Health check
```bash
curl -X GET "http://localhost:9000/health_hybrid"
```

---

## Hybrid Summarization Design

### 🔹 Non-LLM Pipeline (Always Active)

The rule-based summarizer follows **7 structured steps**:

1. **Extract and Clean Content**  
   - Pull title + paragraphs from HTML.  
   - Split into sentences.  

2. **Score Sentences**  
   ```
   score = 0.7 * tfidf_sum + 0.2 * position_bias + 0.1 * title_overlap
   ```
   - `tfidf_sum`: importance of words  
   - `position_bias`: early sentences favored  
   - `title_overlap`: matches with title words  

3. **Intro–Body–Conclusion Structure**  
   - Intro (20%): pick 1  
   - Body (60%): pick 2–3  
   - Conclusion (20%): pick 1  

4. **Context Awareness**  
   - If sentence has pronouns (“it”, “they”), include previous sentence.  

5. **Remove Redundancy**  
   - Skip sentences with high token overlap.  

6. **Preserve Original Order**  
   - Restore natural flow.  

7. **Assemble Final Summary**  
   - 3–5 coherent, concise sentences.  

### 🔹 LLM Pipeline (Optional, `use_llm=true`)

Instead of passing raw text, only **candidate sentences** (selected + scored) are sent.  

**Selection strategy** (based on article length):  
- ≤ 25 sentences → keep 85%  
- 26–60 → keep 75%  
- 61–100 → keep 70%  
- 100+ → keep 65%  

This balances **context richness** and **token cost**.  

**Fallback:**  
If the LLM call fails, the API automatically falls back to the **non-LLM pipeline summary**.

---

## 🧪 Testing

Run all tests:
```bash
pytest -q
```

Run only integration tests (LLM required):
```bash
python -m pytest -m "integration"
```

LLM tests require `LLM_API_KEY` in `.env`.

---

## 🔍 How to Compare Non-LLM vs LLM Summaries

1. Delete database before each test run:  
   ```bash
   sqlite3 briefs_hybrid.db
   ```
2. Call with `use_llm=false` → non-LLM summary.  
3. Call with `use_llm=true` → LLM-refined summary.  
4. Compare outputs.  

---

## 🛠️ Extra Tools Used

- **trafilatura** → HTML text extraction  
- **keybert** → keyword extraction  
- **sqlite3** → lightweight caching  

---

## Useful Commands

Start API:
```bash
uvicorn app.main:app --host 0.0.0.0 --port 9000 --reload
```

Inspect database:
```bash
sqlite3 briefs_hybrid.db
```

Check what’s running:
```bash
sudo lsof -i :9000
```

Run all tests:

PYTHONPATH=$PWD pytest -q

---

## 🧪 .env.example
```env
DB_PATH = your_db_name.db
LLM_API_KEY=your_api_key_here
```

---

## Deliverables Checklist

- [x] Summaries (3–5 sentences, structured, context-aware)  
- [x] Keywords extraction (KeyBERT)  
- [x] Citations with offsets  
- [x] SQLite caching (24h)  
- [x] Search endpoint (TF-IDF over title/summary/keywords)  
- [x] Hybrid mode: non-LLM pipeline + optional LLM refinement  
- [x] Fallback: non-LLM summary if LLM fails  
- [x] Tests: unit + integration  
- [x] README with all instructions  


