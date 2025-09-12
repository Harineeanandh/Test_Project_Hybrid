"""
Keyword extraction functionality.
"""
import re
from typing import List
from keybert import KeyBERT

from .constants import STOPWORDS


class KeywordExtractor:
    """Lazy loading wrapper for KeyBERT model."""
    
    def __init__(self):
        self._model = None
    
    @property
    def model(self) -> KeyBERT:
        """Get KeyBERT model (loaded on first access)."""
        if self._model is None:
            self._model = KeyBERT()
        return self._model


# Global keyword extractor instance
_keyword_extractor = KeywordExtractor()


def _normalize_keyword(keyword: str) -> str:
    """
    Normalize keyword to lowercase alphanumeric.
    
    Args:
        keyword: Raw keyword string
        
    Returns:
        Normalized keyword
    """
    return re.sub(r"[^a-z0-9 ]+", "", keyword.lower()).strip()


def _is_valid_keyword(keyword: str, normalized: str) -> bool:
    """
    Check if keyword meets quality criteria.
    
    Args:
        keyword: Original keyword
        normalized: Normalized keyword
        
    Returns:
        True if keyword is valid
    """
    if not normalized or normalized in STOPWORDS:
        return False
        
    if len(normalized) < 2:  # Too short
        return False
        
    return True


def _deduplicate_keywords(keywords: List[str], normalized_keywords: List[str]) -> List[str]:
    """
    Remove duplicate and overlapping keywords.
    
    Args:
        keywords: Original keyword list
        normalized_keywords: Normalized keyword list
        
    Returns:
        Deduplicated keyword list
    """
    selected = []
    seen_normalized = []
    
    for original, normalized in zip(keywords, normalized_keywords):
        # Skip if overlaps with any previously selected keyword
        has_overlap = any(
            normalized in prev or prev in normalized 
            for prev in seen_normalized
        )
        
        if not has_overlap:
            seen_normalized.append(normalized)
            selected.append(original.strip())
            
    return selected


def extract_keywords(text_segments: List[str], top_k: int = 10) -> List[str]:
    """
    Extract top keywords using KeyBERT with deduplication.
    
    Strategy:
    1. Over-generate candidates (top_k * 3) 
    2. Normalize and filter invalid keywords
    3. Deduplicate overlapping keywords
    4. Return top_k results
    
    Args:
        text_segments: List of text segments to extract keywords from
        top_k: Number of keywords to return
        
    Returns:
        List of extracted keywords
    """
    combined_text = " ".join(text_segments)
    if not combined_text.strip():
        return []

    try:
        # Extract more candidates than needed for better selection
        raw_keywords = _keyword_extractor.model.extract_keywords(
            combined_text,
            keyphrase_ngram_range=(1, 2),
            stop_words=list(STOPWORDS),
            top_n=top_k * 3  # Over-generate for better filtering
        )
    except Exception:
        return []

    # Process and filter keywords
    valid_keywords = []
    valid_normalized = []
    
    for keyword, _score in raw_keywords:
        normalized = _normalize_keyword(keyword)
        
        if _is_valid_keyword(keyword, normalized):
            valid_keywords.append(keyword)
            valid_normalized.append(normalized)

    # Deduplicate and limit results
    deduplicated = _deduplicate_keywords(valid_keywords, valid_normalized)
    return deduplicated[:top_k]