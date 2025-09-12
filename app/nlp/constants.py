"""
Constants and configuration values for NLP processing.
"""
import re
from typing import Set

# Common stopwords for TF-IDF and keyword extraction
STOPWORDS: Set[str] = {
    "the", "and", "a", "an", "of", "in", "on", "for", "with", "is", "to", "at", "by",
    "this", "that", "from", "or", "as", "it", "be", "are", "was", "were", "but", "if",
    "then", "so", "not", "no", "can", "will", "just", "into", "about", "up", "out"
}

# Pronouns for context detection
PRONOUNS: Set[str] = {
    "he", "she", "it", "they", "this", "that", "these", "those", 
    "his", "her", "its", "their"
}

# Scoring weights for sentence importance
SCORING_WEIGHTS = {
    "tfidf": 0.7,
    "position": 0.2,
    "title_overlap": 0.1
}

# Content zone distribution for summary selection
CONTENT_ZONES = {
    "intro_pct": 0.20,
    "body_pct": 0.60,
    "conclusion_pct": 0.20
}

# Regex patterns for content filtering
BOILERPLATE_REGEX = re.compile(
    r"(subscribe|welcome|by clicking|user agreement|privacy policy|cookie policy|"
    r"create your free account|join|sign in|log in|Getty Images|Reuters|AP Photo|"
    r"Instagram content|Accept and continue)",
    re.I
)

JUNK_REGEX = re.compile(
    r"(recommended by|others also viewed|more articles|see all|"
    r"like comment|share|copy|follow|followers|login|sign in)",
    re.I
)

JUNK_SENTENCE_REGEX = re.compile(
    r"(\b(click here|subscribe|listen on|apple podcasts|spotify|read more|learn more|"
    r"sign in|sign up|create account|follow|share|comment|recommended by|others also viewed|"
    r"see all|more articles|privacy policy|cookie policy|terms)\b|https?://|\blnkd\.in\b)",
    re.I
)

# Processing parameters
DEFAULT_MAX_SENTENCES = 5
MIN_SENTENCE_WORDS = 6
REDUNDANCY_THRESHOLD = 0.8
HEADING_BOOST = 0.05