import re
from typing import List, Dict, Tuple, Any, Optional
from bs4 import BeautifulSoup
from readability import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from nltk.tokenize import sent_tokenize
from sentence_transformers import SentenceTransformer
import numpy as np
from collections import Counter
import hashlib
import trafilatura
from keybert import KeyBERT

# -------------------------------
# Globals and Constants
# -------------------------------

# Common stopwords for TF-IDF and keyword extraction
STOPWORDS = set([
    "the","and","a","an","of","in","on","for","with","is","to","at","by",
    "this","that","from","or","as","it","be","are","was","were","but","if",
    "then","so","not","no","can","will","just","into","about","up","out"
])

# Pronouns for context detection
PRONOUNS = {"he","she","it","they","this","that","these","those","his","her","its","their"}

# Regex to detect generic boilerplate text (login, signup, cookie notices, etc.)
BOILERPLATE_REGEX = re.compile(
    r"(subscribe|welcome|by clicking|user agreement|privacy policy|cookie policy|"
    r"create your free account|join|sign in|log in|Getty Images|Reuters|AP Photo|"
    r"Instagram content|Accept and continue)",
    re.I
)

# Regex for junk text in articles (recommendations, social links, etc.)
JUNK_REGEX = re.compile(
    r"(recommended by|others also viewed|more articles|see all|"
    r"like comment|share|copy|follow|followers|login|sign in)",
    re.I
)

# Regex for junk sentences containing calls to action or external links
JUNK_SENTENCE_RE = re.compile(
    r"(\b(click here|subscribe|listen on|apple podcasts|spotify|read more|learn more|"
    r"sign in|sign up|create account|follow|share|comment|recommended by|others also viewed|"
    r"see all|more articles|privacy policy|cookie policy|terms)\b|https?://|\blnkd\.in\b)",
    re.I
)

# Sentence embedding model for redundancy checks
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

# Keyword extraction model
topic_model = KeyBERT()


# -------------------------------
# Non-article Detection
# -------------------------------
def detect_non_article(html: str) -> str | None:
    """
    Determines if the HTML content is likely not a news/article page.
    Returns a string explaining why it was rejected, or None if it's valid.
    """
    soup = BeautifulSoup(html, "html.parser")

    # Check if the page is mostly JSON/API-like (not human-readable article)
    json_like_ratio = len(re.findall(r"[{}]", html)) / max(len(html), 1)
    if json_like_ratio > 0.2:
        return "Page looks JSON-like (possibly navigation / API response)"

    # Check if almost all content is inside <script> or <nav> (not useful)
    script_nav_len = sum(len(tag.get_text()) for tag in soup.find_all(["script", "nav"]))
    body_text_len = len(soup.get_text())
    if body_text_len > 0 and (script_nav_len / body_text_len) > 0.95:
        return "Most content is inside <script> or <nav>, may not be article text"

    # Otherwise, treat it as a valid article
    return None


# -------------------------------
# STEP 1: HTML extraction with headings and paragraphs
# -------------------------------
def clean_html_to_text(html_content: str, url: Optional[str] = None) -> Tuple[str, str]:
    """
    Extract the main article text and a robust page title.
    
    Returns:
        - title: Best possible title (OG, Twitter, H1, <title>, or URL fallback)
        - cleaned: Cleaned article text with boilerplate removed
    """
    soup = BeautifulSoup(html_content, "html.parser")

    # Helper: fetch first meta tag with content from selectors
    def _first_meta(*selectors):
        for sel in selectors:
            tag = soup.select_one(sel)
            if tag and tag.get("content"):
                t = tag.get("content").strip()
                if t:
                    return t
        return None

    # Determine title using multiple fallbacks
    title = (
        _first_meta("meta[property='og:title']", "meta[name='twitter:title']")
        or (soup.find("h1").get_text(" ", strip=True) if soup.find("h1") else None)
        or (soup.title.string.strip() if soup.title and soup.title.string else None)
        or (url or "No Title")
    )

    # --- Body text extraction via Trafilatura ---
    extracted = trafilatura.extract(
        html_content,
        include_comments=False,
        include_tables=False,
        include_images=False,
        favor_recall=True
    )

    if extracted and extracted.strip():
        cleaned = extracted.strip()

        # Remove duplicated title if Trafilatura includes it as the first line
        lines = cleaned.splitlines()
        if lines and lines[0].strip().lower() == title.strip().lower():
            cleaned = "\n".join(lines[1:]).lstrip()

        return title, cleaned

    # --- Fallback: manual extraction using BeautifulSoup ---
    for tag in soup(["script", "style", "aside", "nav", "footer", "header", "form", "button"]):
        tag.decompose()

    container = soup.find("article") or soup.find("div", {"role": "main"}) or soup.body

    text_items, seen = [], set()
    for el in container.find_all(["h1", "h2", "h3", "p"]):
        txt = el.get_text(" ", strip=True)
        if not txt:
            continue
        if BOILERPLATE_REGEX.search(txt) or JUNK_REGEX.search(txt):
            continue
        if txt in seen:
            continue
        seen.add(txt)
        txt = re.sub(r"\s+", " ", txt)
        text_items.append(txt)

    cleaned = "\n\n".join(text_items)

    # Remove duplicate title if present
    lines = cleaned.splitlines()
    if lines and lines[0].strip().lower() == title.strip().lower():
        cleaned = "\n".join(lines[1:]).lstrip()

    return title, cleaned


# -------------------------------
# STEP 2: Sentence splitting (handles bullets/lists/headings)
# -------------------------------
def split_sentences(items: List[Tuple[str, bool]]) -> Tuple[List[List[str]], List[Optional[str]]]:
    """
    Split paragraphs and headings into sentences.
    
    Returns:
        - paragraphs_sentences: List of sentences grouped per paragraph
        - paragraph_headings: List of heading associated with each paragraph
    
    Notes:
        - Headings are used as anchors, not included as sentences.
        - Bullets/short lines without punctuation are treated as full sentences.
    """
    paragraphs_sentences: List[List[str]] = []
    paragraph_headings: List[Optional[str]] = []
    current_paragraph: List[str] = []
    current_heading: Optional[str] = None

    for text, is_heading in items:
        if is_heading:
            if current_paragraph:
                paragraphs_sentences.append(current_paragraph)
                paragraph_headings.append(current_heading)
                current_paragraph = []
            current_heading = text.strip() if text.strip() else None
            continue

        # Split lines and tokenize sentences
        text = re.sub(r'[\r]+', '\n', text)
        for line in text.split("\n"):
            line = line.strip()
            if not line:
                continue
            if re.search(r'[.!?]', line):
                parts = [s.strip() for s in sent_tokenize(line) if s.strip()]
                current_paragraph.extend(parts)
            else:
                current_paragraph.append(line)

    if current_paragraph:
        paragraphs_sentences.append(current_paragraph)
        paragraph_headings.append(current_heading)

    return paragraphs_sentences, paragraph_headings


# -------------------------------
# STEP 3: TF-IDF scoring
# -------------------------------
def compute_tfidf_weights(sentences: List[str]) -> Dict[str, float]:
    """
    Compute normalized TF-IDF per sentence.
    Each sentence score is average TF-IDF per token to allow fair comparison of short/long sentences.
    """
    if not sentences:
        return {}
    vectorizer = TfidfVectorizer(stop_words=list(STOPWORDS))
    tfidf_matrix = vectorizer.fit_transform(sentences)
    feature_names = vectorizer.get_feature_names_out().tolist()
    scores: Dict[str, float] = {}

    for i, sent in enumerate(sentences):
        tfidf_vector = tfidf_matrix[i].toarray()[0]
        words = re.findall(r"\w+", sent.lower())
        token_scores = []
        for w in words:
            if w in feature_names:
                idx = feature_names.index(w)
                token_scores.append(tfidf_vector[idx])
        avg = sum(token_scores) / (len(token_scores) + 1e-9) if token_scores else 0.0
        scores[sent] = avg
    return scores


def jaccard_overlap(a: str, b: str) -> float:
    """
    Simple Jaccard overlap between two sentences (ignoring stopwords)
    """
    set_a = set(re.findall(r"\w+", a.lower())) - STOPWORDS
    set_b = set(re.findall(r"\w+", b.lower())) - STOPWORDS
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def score_sentences(title: str, sentences: List[str], is_under_heading: List[bool]) -> Dict[str, float]:
    """
    Score sentences using weighted formula:
        0.7 * TF-IDF + 0.2 * position_bias + 0.1 * title_overlap
    Sentences immediately under headings get a small boost inside TF-IDF.
    """
    tfidf_scores = compute_tfidf_weights(sentences)
    scores: Dict[str, float] = {}
    for idx, sent in enumerate(sentences):
        tfidf_val = tfidf_scores.get(sent, 0.0)
        if idx < len(is_under_heading) and is_under_heading[idx]:
            tfidf_val += 0.05  # heading anchor boost
        position_bias = 1.0 / (1.0 + idx)
        title_overlap = jaccard_overlap(title, sent)
        scores[sent] = 0.7 * tfidf_val + 0.2 * position_bias + 0.1 * title_overlap
    return scores


# -------------------------------
# STEP 4: Context awareness
# -------------------------------
def needs_context(sentence: str) -> bool:
    """Returns True if sentence contains pronouns (may require previous sentence for context)"""
    tokens = re.findall(r"\w+", sentence.lower())
    return any(p in tokens for p in PRONOUNS)


def add_context(selected: List[str], all_sentences: List[str]) -> List[str]:
    """Prepend previous sentence if selected sentence requires context."""
    final: List[str] = []
    for sent in selected:
        if sent not in all_sentences:
            if sent not in final:
                final.append(sent)
            continue
        idx = all_sentences.index(sent)
        if needs_context(sent) and idx > 0:
            prev = all_sentences[idx - 1]
            if prev not in final:
                final.append(prev)
        if sent not in final:
            final.append(sent)
    return final


# -------------------------------
# STEP 5: Remove redundancy
# -------------------------------
def remove_redundant(sentences: List[str], threshold: float = 0.8) -> List[str]:
    """
    Remove semantically redundant sentences using cosine similarity of embeddings.
    Keeps first occurrence; skips sentences too similar to any kept sentence.
    """
    if not sentences:
        return []
    embeddings = embed_model.encode(sentences, normalize_embeddings=True)
    kept: List[str] = []
    for i, s in enumerate(sentences):
        if all(np.dot(embeddings[i], embeddings[j]) < threshold for j in range(len(kept))):
            kept.append(s)
    return kept


# -------------------------------
# STEP 3,6,7: Main summary selection pipeline
# -------------------------------
def summarize_article(
    paragraphs_sentences: List[List[str]],
    paragraph_headings: List[Optional[str]],
    title: Optional[str] = None,
    max_sentences: int = 5
) -> str:
    """
    Select top sentences from article text to form a human-readable summary.
    Steps:
        1. Flatten paragraphs
        2. Remove junk sentences
        3. Split zones (intro, body, conclusion)
        4. Score sentences
        5. Select top candidates per zone
        6. Add context sentences
        7. Remove redundant sentences & restore order
    """
    # Flatten paragraphs
    all_sentences: List[str] = []
    is_under_heading: List[bool] = []
    for para_sents, heading in zip(paragraphs_sentences, paragraph_headings):
        all_sentences.extend(para_sents)
        is_under_heading.extend([bool(heading)] * len(para_sents))

    if not all_sentences:
        return ""

    # Filter junk early
    def is_junk(s: str) -> bool:
        if not s or len(s.split()) < 6:
            return True
        if title and s.strip() == title.strip():
            return True
        if BOILERPLATE_REGEX.search(s) or JUNK_REGEX.search(s) or JUNK_SENTENCE_RE.search(s):
            return True
        return False

    candidates = [s for s in all_sentences if not is_junk(s)]
    if not candidates:
        return ""

    # Split intro/body/conclusion zones
    n = len(candidates)
    intro_zone = candidates[:min(2, n)]
    body_zone  = candidates[2:max(n-2, 2)]
    concl_zone = candidates[max(n-2, 0):]

    # Score candidates
    scores = score_sentences(title or "", candidates, [False]*len(candidates))

    selected = []
    if intro_zone:
        selected.append(max(intro_zone, key=lambda s: scores.get(s, -1e9)))
    if body_zone:
        selected.append(max(body_zone, key=lambda s: scores.get(s, -1e9)))
    if concl_zone:
        selected.append(max(concl_zone, key=lambda s: scores.get(s, -1e9)))

    # Add context for pronouns
    selected = add_context(selected, candidates)
    # Remove semantically redundant sentences
    selected = remove_redundant(selected)
    # Restore original order
    selected.sort(key=lambda s: candidates.index(s))

    # Ensure sentences have proper punctuation
    def punct(s: str) -> str:
        s = s.strip()
        return s if s.endswith((".", "!", "?")) else s + "."

    return " ".join(punct(s) for s in selected[:max_sentences])


# -------------------------------
# STEP 7: Keyword extraction
# -------------------------------
def extract_keywords(sentences: List[str], top_k: int = 10) -> List[str]:
    """
    Extract top keywords using KeyBERT.
    - Over-generate candidates (top_k*3) then deduplicate.
    - Normalize keywords to lowercase alphanumeric.
    """
    text = " ".join(sentences)
    if not text.strip():
        return []

    raw = topic_model.extract_keywords(
        text,
        keyphrase_ngram_range=(1, 2),
        stop_words=list(STOPWORDS),
        top_n=top_k * 3
    )

    def norm(kw: str) -> str:
        return re.sub(r"[^a-z0-9 ]+", "", kw.lower()).strip()

    selected: List[str] = []
    seen_norm: List[str] = []

    for kw, _score in raw:
        kwn = norm(kw)
        if not kwn or kwn in STOPWORDS:
            continue
        if any(kwn in prev or prev in kwn for prev in seen_norm):
            continue
        seen_norm.append(kwn)
        selected.append(kw.strip())
        if len(selected) >= top_k:
            break

    return selected


# -------------------------------
# Citations and utility functions
# -------------------------------
def find_citations(summary_sents: List[str], full_text: str, max_cites: int = 3) -> List[Dict]:
    """
    Locate character positions of summary sentences in the original article.
    Returns list of dicts: {'text', 'char_start', 'char_end'}
    """
    citations = []
    used_sentences = set()
    for sent in summary_sents:
        if len(citations) >= max_cites:
            break
        if sent in used_sentences:
            continue
        idx = full_text.find(sent)
        if idx != -1:
            citations.append({
                "text": sent,
                "char_start": idx,
                "char_end": idx + len(sent)
            })
            used_sentences.add(sent)
    return citations


def sha256_str(s: str) -> str:
    """Return SHA256 hash of a string"""
    return hashlib.sha256(s.encode("utf-8")).hexdigest()
