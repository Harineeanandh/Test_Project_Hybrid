"""
Text processing and sentence manipulation functionality.
"""
import re
from typing import List, Optional, Tuple
from nltk.tokenize import sent_tokenize
import numpy as np
from sentence_transformers import SentenceTransformer

from .constants import (
    PRONOUNS, BOILERPLATE_REGEX, JUNK_REGEX, JUNK_SENTENCE_REGEX,
    MIN_SENTENCE_WORDS, REDUNDANCY_THRESHOLD, CONTENT_ZONES, DEFAULT_MAX_SENTENCES
)
from .scorer import score_sentences
from .utils import ensure_punctuation


class ModelManager:
    """Lazy loading manager for heavy ML models."""
    
    def __init__(self):
        self._embed_model = None
    
    @property
    def embed_model(self) -> SentenceTransformer:
        """Get sentence embedding model (loaded on first access)."""
        if self._embed_model is None:
            self._embed_model = SentenceTransformer("all-MiniLM-L6-v2")
        return self._embed_model


# Global model manager instance
_model_manager = ModelManager()


def split_sentences(items: List[Tuple[str, bool]]) -> Tuple[List[List[str]], List[Optional[str]]]:
    """
    Split paragraphs and headings into sentences.
    
    Args:
        items: List of (text, is_heading) tuples
        
    Returns:
        Tuple of:
            - List of sentence lists (one per paragraph)
            - List of heading strings associated with each paragraph
    """
    paragraphs_sentences: List[List[str]] = []
    paragraph_headings: List[Optional[str]] = []
    current_paragraph: List[str] = []
    current_heading: Optional[str] = None

    for text, is_heading in items:
        if is_heading:
            # Save current paragraph if exists
            if current_paragraph:
                paragraphs_sentences.append(current_paragraph)
                paragraph_headings.append(current_heading)
                current_paragraph = []
            current_heading = text.strip() if text.strip() else None
            continue

        # Process regular text
        text = re.sub(r'[\r]+', '\n', text)
        for line in text.split("\n"):
            line = line.strip()
            if not line:
                continue
                
            # Split into sentences if punctuated, otherwise treat as single sentence
            if re.search(r'[.!?]', line):
                sentence_parts = [s.strip() for s in sent_tokenize(line) if s.strip()]
                current_paragraph.extend(sentence_parts)
            else:
                current_paragraph.append(line)

    # Add final paragraph
    if current_paragraph:
        paragraphs_sentences.append(current_paragraph)
        paragraph_headings.append(current_heading)

    return paragraphs_sentences, paragraph_headings


def _is_junk_sentence(sentence: str, title: Optional[str] = None) -> bool:
    """
    Determine if a sentence should be filtered out as junk.
    
    Args:
        sentence: Sentence to evaluate
        title: Article title for duplicate checking
        
    Returns:
        True if sentence should be filtered out
    """
    if not sentence or len(sentence.split()) < MIN_SENTENCE_WORDS:
        return True
        
    if title and sentence.strip() == title.strip():
        return True
        
    if (BOILERPLATE_REGEX.search(sentence) or 
        JUNK_REGEX.search(sentence) or 
        JUNK_SENTENCE_REGEX.search(sentence)):
        return True
        
    return False


def _needs_context(sentence: str) -> bool:
    """
    Check if sentence contains pronouns and may need previous sentence for context.
    
    Args:
        sentence: Sentence to check
        
    Returns:
        True if sentence likely needs context
    """
    tokens = set(re.findall(r"\w+", sentence.lower()))
    return bool(tokens & PRONOUNS)


def _add_context_sentences(selected: List[str], all_sentences: List[str]) -> List[str]:
    """
    Add previous sentences for context when selected sentences contain pronouns.
    
    Args:
        selected: List of selected sentences
        all_sentences: Complete list of candidate sentences
        
    Returns:
        Expanded list including context sentences
    """
    final_sentences = []
    
    for sentence in selected:
        if sentence not in all_sentences:
            if sentence not in final_sentences:
                final_sentences.append(sentence)
            continue
            
        sentence_index = all_sentences.index(sentence)
        
        # Add previous sentence if current sentence needs context
        if _needs_context(sentence) and sentence_index > 0:
            previous_sentence = all_sentences[sentence_index - 1]
            if previous_sentence not in final_sentences:
                final_sentences.append(previous_sentence)
                
        # Add current sentence
        if sentence not in final_sentences:
            final_sentences.append(sentence)
            
    return final_sentences


def _remove_redundant_sentences(sentences: List[str], threshold: float = REDUNDANCY_THRESHOLD) -> List[str]:
    """
    Remove semantically redundant sentences using cosine similarity.
    
    Args:
        sentences: List of sentences to deduplicate
        threshold: Similarity threshold for considering sentences redundant
        
    Returns:
        List with redundant sentences removed
    """
    if not sentences:
        return []
        
    embeddings = _model_manager.embed_model.encode(sentences, normalize_embeddings=True)
    kept_sentences = []
    kept_indices = []
    
    for i, sentence in enumerate(sentences):
        # Check similarity with all kept sentences
        is_redundant = False
        for kept_idx in kept_indices:
            similarity = np.dot(embeddings[i], embeddings[kept_idx])
            if similarity >= threshold:
                is_redundant = True
                break
                
        if not is_redundant:
            kept_sentences.append(sentence)
            kept_indices.append(i)
            
    return kept_sentences


def _split_content_zones(candidates: List[str]) -> Tuple[List[str], List[str], List[str]]:
    """
    Split candidates into intro, body, and conclusion zones.
    
    Args:
        candidates: List of candidate sentences
        
    Returns:
        Tuple of (intro_sentences, body_sentences, conclusion_sentences)
    """
    n = len(candidates)
    if n == 0:
        return [], [], []
        
    # Calculate zone boundaries
    intro_end = min(2, n)
    body_start = 2
    body_end = max(n - 2, 2)
    
    intro_zone = candidates[:intro_end]
    body_zone = candidates[body_start:body_end] if body_start < body_end else []
    conclusion_zone = candidates[max(n - 2, 0):]
    
    return intro_zone, body_zone, conclusion_zone


def _select_top_from_zones(
    intro_zone: List[str], 
    body_zone: List[str], 
    conclusion_zone: List[str], 
    scores: Dict[str, float]
) -> List[str]:
    """
    Select top sentences from each content zone.
    
    Args:
        intro_zone: Introduction sentences
        body_zone: Body sentences  
        conclusion_zone: Conclusion sentences
        scores: Sentence scores dictionary
        
    Returns:
        List of selected sentences
    """
    selected = []
    
    # Select best from each zone
    if intro_zone:
        best_intro = max(intro_zone, key=lambda s: scores.get(s, -1e9))
        selected.append(best_intro)
        
    if body_zone:
        best_body = max(body_zone, key=lambda s: scores.get(s, -1e9))
        selected.append(best_body)
        
    if conclusion_zone:
        best_conclusion = max(conclusion_zone, key=lambda s: scores.get(s, -1e9))
        selected.append(best_conclusion)
        
    return selected


def summarize_article(
    paragraphs_sentences: List[List[str]],
    paragraph_headings: List[Optional[str]],
    title: Optional[str] = None,
    max_sentences: int = DEFAULT_MAX_SENTENCES
) -> str:
    """
    Generate article summary using multi-step selection and refinement process.
    
    Processing steps:
    1. Flatten paragraphs and track heading context
    2. Filter junk sentences
    3. Split into content zones (intro/body/conclusion)
    4. Score all candidate sentences
    5. Select top sentence from each zone
    6. Add context sentences for pronouns
    7. Remove redundant sentences
    8. Restore original order and format
    
    Args:
        paragraphs_sentences: Sentences grouped by paragraph
        paragraph_headings: Heading associated with each paragraph
        title: Article title for scoring
        max_sentences: Maximum sentences in final summary
        
    Returns:
        Generated summary string
    """
    # Step 1: Flatten paragraphs and track heading context
    all_sentences = []
    is_under_heading = []
    
    for paragraph_sentences, heading in zip(paragraphs_sentences, paragraph_headings):
        all_sentences.extend(paragraph_sentences)
        is_under_heading.extend([bool(heading)] * len(paragraph_sentences))

    if not all_sentences:
        return ""

    # Step 2: Filter junk sentences
    candidates = [s for s in all_sentences if not _is_junk_sentence(s, title)]
    if not candidates:
        return ""

    # Step 3: Split into content zones
    intro_zone, body_zone, conclusion_zone = _split_content_zones(candidates)

    # Step 4: Score all candidates
    scores = score_sentences(title or "", candidates, [False] * len(candidates))

    # Step 5: Select top sentences from each zone
    selected = _select_top_from_zones(intro_zone, body_zone, conclusion_zone, scores)

    # Step 6: Add context sentences
    selected = _add_context_sentences(selected, candidates)

    # Step 7: Remove redundant sentences
    selected = _remove_redundant_sentences(selected)

    # Step 8: Restore original order and format
    selected.sort(key=lambda s: candidates.index(s) if s in candidates else len(candidates))
    
    # Limit to max sentences and ensure proper punctuation
    final_sentences = selected[:max_sentences]
    formatted_sentences = [ensure_punctuation(s) for s in final_sentences]
    
    return " ".join(formatted_sentences)