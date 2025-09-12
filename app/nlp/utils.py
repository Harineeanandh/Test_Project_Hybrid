"""
Utility functions for NLP processing.
"""
import hashlib
import re
from typing import Set
from .constants import STOPWORDS


def sha256_str(text: str) -> str:
    """
    Generate SHA256 hash of a string.
    
    Args:
        text: Input string to hash
        
    Returns:
        Hexadecimal string representation of the hash
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def jaccard_overlap(text_a: str, text_b: str) -> float:
    """
    Calculate Jaccard overlap between two sentences (ignoring stopwords).
    
    Args:
        text_a: First sentence
        text_b: Second sentence
        
    Returns:
        Jaccard similarity score (0.0 to 1.0)
    """
    set_a = set(re.findall(r"\w+", text_a.lower())) - STOPWORDS
    set_b = set(re.findall(r"\w+", text_b.lower())) - STOPWORDS
    
    if not set_a or not set_b:
        return 0.0
        
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    
    return intersection / union if union > 0 else 0.0


def clean_whitespace(text: str) -> str:
    """
    Normalize whitespace in text.
    
    Args:
        text: Input text
        
    Returns:
        Text with normalized whitespace
    """
    return re.sub(r"\s+", " ", text).strip()


def ensure_punctuation(sentence: str) -> str:
    """
    Ensure sentence ends with proper punctuation.
    
    Args:
        sentence: Input sentence
        
    Returns:
        Sentence with proper ending punctuation
    """
    sentence = sentence.strip()
    if not sentence.endswith((".", "!", "?")):
        sentence += "."
    return sentence