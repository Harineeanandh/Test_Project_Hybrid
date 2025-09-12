"""
NLP module for text processing and summarization.

This module provides a modular approach to natural language processing
for article summarization, including text extraction, sentence processing,
scoring, and keyword extraction.
"""

# Re-export main functions for backward compatibility
from .extractor import clean_html_to_text, handle_plain_text, detect_non_article
from .processor import split_sentences, summarize_article
from .scorer import score_sentences
from .keywords import extract_keywords
from .citations import find_citations
from .utils import sha256_str

__all__ = [
    'clean_html_to_text',
    'handle_plain_text', 
    'detect_non_article',
    'split_sentences',
    'summarize_article',
    'score_sentences',
    'extract_keywords',
    'find_citations',
    'sha256_str'
]