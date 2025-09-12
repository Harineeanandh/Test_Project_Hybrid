"""
Citation and source tracking functionality.
"""
from typing import Dict, List


def find_citations(summary_sentences: List[str], full_text: str, max_cites: int = 3) -> List[Dict]:
    """
    Locate character positions of summary sentences in the original article.
    
    This enables tracing summary content back to specific locations in the source
    text for attribution and verification purposes.
    
    Args:
        summary_sentences: List of sentences from the generated summary
        full_text: Original article text to search within
        max_cites: Maximum number of citations to generate
        
    Returns:
        List of citation dictionaries with format:
        {
            'text': str,        # The sentence text
            'char_start': int,  # Starting character position
            'char_end': int     # Ending character position
        }
    """
    citations = []
    used_sentences = set()
    
    for sentence in summary_sentences:
        if len(citations) >= max_cites:
            break
            
        # Skip if already cited
        if sentence in used_sentences:
            continue
            
        # Find sentence position in original text
        char_start = full_text.find(sentence)
        
        if char_start != -1:
            char_end = char_start + len(sentence)
            
            citations.append({
                "text": sentence,
                "char_start": char_start,
                "char_end": char_end
            })
            
            used_sentences.add(sentence)
    
    return citations


def validate_citations(citations: List[Dict], full_text: str) -> List[Dict]:
    """
    Validate that citations accurately point to text in the source.
    
    Args:
        citations: List of citation dictionaries
        full_text: Original source text
        
    Returns:
        List of validated citations (invalid ones removed)
    """
    validated = []
    
    for citation in citations:
        try:
            start = citation['char_start']
            end = citation['char_end']
            expected_text = citation['text']
            
            # Extract text at specified position
            actual_text = full_text[start:end]
            
            # Verify text matches
            if actual_text == expected_text:
                validated.append(citation)
                
        except (KeyError, IndexError, TypeError):
            # Skip invalid citation format
            continue
    
    return validated