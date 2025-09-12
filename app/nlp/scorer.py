"""
Sentence scoring and ranking functionality.
"""
import re
from typing import Dict, List
from sklearn.feature_extraction.text import TfidfVectorizer

from .constants import STOPWORDS, SCORING_WEIGHTS, HEADING_BOOST
from .utils import jaccard_overlap


def compute_tfidf_weights(sentences: List[str]) -> Dict[str, float]:
    """
    Compute normalized TF-IDF scores per sentence.
    
    Args:
        sentences: List of sentences to score
        
    Returns:
        Dictionary mapping sentences to their average TF-IDF scores
    """
    if not sentences:
        return {}
        
    vectorizer = TfidfVectorizer(stop_words=list(STOPWORDS))
    try:
        tfidf_matrix = vectorizer.fit_transform(sentences)
        feature_names = vectorizer.get_feature_names_out().tolist()
    except ValueError:
        # Handle case where all sentences are stopwords
        return {sent: 0.0 for sent in sentences}

    scores = {}
    for i, sentence in enumerate(sentences):
        tfidf_vector = tfidf_matrix[i].toarray()[0]
        words = re.findall(r"\w+", sentence.lower())
        
        token_scores = []
        for word in words:
            if word in feature_names:
                idx = feature_names.index(word)
                token_scores.append(tfidf_vector[idx])
        
        # Average TF-IDF per token for fair comparison across sentence lengths
        avg_score = sum(token_scores) / (len(token_scores) + 1e-9) if token_scores else 0.0
        scores[sentence] = avg_score
        
    return scores


def calculate_position_bias(sentence_index: int) -> float:
    """
    Calculate position bias score (earlier sentences get higher scores).
    
    Args:
        sentence_index: 0-based index of sentence in document
        
    Returns:
        Position bias score (higher for earlier positions)
    """
    return 1.0 / (1.0 + sentence_index)


def score_sentences(
    title: str, 
    sentences: List[str], 
    is_under_heading: List[bool]
) -> Dict[str, float]:
    """
    Score sentences using weighted combination of multiple factors.
    
    Formula: 0.7 * TF-IDF + 0.2 * position_bias + 0.1 * title_overlap
    Sentences under headings get a small boost.
    
    Args:
        title: Article title for computing overlap scores
        sentences: List of sentences to score
        is_under_heading: Boolean flags for sentences following headings
        
    Returns:
        Dictionary mapping sentences to their final scores
    """
    if not sentences:
        return {}
        
    tfidf_scores = compute_tfidf_weights(sentences)
    final_scores = {}
    
    for idx, sentence in enumerate(sentences):
        # Base TF-IDF score
        tfidf_score = tfidf_scores.get(sentence, 0.0)
        
        # Add heading boost if applicable
        if idx < len(is_under_heading) and is_under_heading[idx]:
            tfidf_score += HEADING_BOOST
            
        # Position bias (earlier sentences preferred)
        position_score = calculate_position_bias(idx)
        
        # Title overlap score
        title_overlap_score = jaccard_overlap(title, sentence)
        
        # Weighted combination
        final_score = (
            SCORING_WEIGHTS["tfidf"] * tfidf_score +
            SCORING_WEIGHTS["position"] * position_score +
            SCORING_WEIGHTS["title_overlap"] * title_overlap_score
        )
        
        final_scores[sentence] = final_score
        
    return final_scores