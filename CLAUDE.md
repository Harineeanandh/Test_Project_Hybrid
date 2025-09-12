# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

URL Briefs API is a FastAPI service that fetches article URLs, cleans content, and generates summaries with keywords and citations. It uses a hybrid approach combining rule-based NLP (always available) with optional LLM refinement.

## Commands

### Development
```bash
# Setup environment and dependencies
make setup   # Creates venv, installs deps, downloads NLTK punkt

# Run development server  
make run     # Starts uvicorn at http://127.0.0.1:8000
# OR directly:
uvicorn app.main:app --host 0.0.0.0 --port 9000 --reload

# Format code
make fmt     # Runs ruff check with auto-fix
```

### Testing
```bash
# Run all tests
make test           # Equivalent to: pytest -q
PYTHONPATH=$PWD pytest -q   # Alternative with explicit PYTHONPATH

# Run only integration tests (requires LLM_API_KEY)
python -m pytest -m "integration"
```

### Database Operations
```bash
# Inspect SQLite database
sqlite3 briefs_hybrid.db

# Check running processes
sudo lsof -i :9000
```

## Architecture

### Core Components

**app/main.py** - FastAPI application with endpoints:
- `POST /briefs_hybrid?use_llm=bool` - Create brief with optional LLM enhancement
- `GET /briefs_hybrid/{id}` - Retrieve brief by ID  
- `GET /briefs_hybrid?q=query` - Search briefs using TF-IDF
- `GET /health_hybrid` - Health check with cache stats

**app/nlp.py** - Non-LLM processing pipeline (7-step rule-based summarization):
1. Extract/clean content using trafilatura
2. Score sentences (TF-IDF + position bias + title overlap)
3. Apply intro-body-conclusion structure (20%-60%-20%)
4. Add context awareness (pronoun handling)
5. Remove redundancy
6. Preserve original order
7. Assemble final 3-5 sentence summary

**app/llm.py** - Optional LLM refinement using OpenAI API with intelligent sentence selection based on article length

**app/store.py** - SQLite operations with 24-hour caching, TF-IDF search

### Processing Flow

1. Fetch URL content → Clean HTML → Extract text
2. Apply rule-based NLP pipeline (guaranteed fallback)
3. Optionally refine with LLM (if `use_llm=true` and API key present)
4. Extract keywords (KeyBERT) and citations with character offsets
5. Cache results in SQLite with hash-based deduplication

### Key Dependencies
- FastAPI + uvicorn (web framework)
- trafilatura (HTML cleaning)
- keybert + sentence-transformers (keyword extraction)
- scikit-learn (TF-IDF scoring/search)  
- nltk (sentence tokenization)
- OpenAI API (optional LLM enhancement)

## Environment Setup

Create `.env` file:
```env
DB_PATH=briefs_hybrid.db
LLM_API_KEY=your_openai_api_key_here  # Optional, for LLM features
```

## Testing Notes

- Integration tests marked with `@pytest.mark.integration` require `LLM_API_KEY`
- Delete database between test runs for clean comparisons
- Use `use_llm=false` vs `use_llm=true` to compare approaches

## Database Schema

SQLite table `briefs_hybrid`:
- `id` (TEXT PRIMARY KEY) - Hash-based identifier
- `url`, `title`, `article_text`, `summary` (TEXT)
- `keywords`, `citations` (TEXT, JSON-encoded lists)  
- `created_at` (TEXT, ISO format), `hash` (TEXT)