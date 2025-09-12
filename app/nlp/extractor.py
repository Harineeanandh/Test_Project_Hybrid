"""
Text extraction and content cleaning functionality.
"""
import re
from typing import Optional, Tuple
from bs4 import BeautifulSoup
import trafilatura

from .constants import BOILERPLATE_REGEX, JUNK_REGEX
from .utils import clean_whitespace


def detect_non_article(html: str) -> Optional[str]:
    """
    Determine if HTML content is likely not a news/article page.
    
    Args:
        html: Raw HTML content
        
    Returns:
        String explaining why content was rejected, or None if valid
    """
    soup = BeautifulSoup(html, "html.parser")

    # Check if page is JSON-like (API response)
    json_like_ratio = len(re.findall(r"[{}]", html)) / max(len(html), 1)
    if json_like_ratio > 0.2:
        return "Page looks JSON-like (possibly navigation / API response)"

    # Check if content is mostly scripts/navigation
    script_nav_content = soup.find_all(["script", "nav"])
    script_nav_len = sum(len(tag.get_text()) for tag in script_nav_content)
    body_text_len = len(soup.get_text())
    
    if body_text_len > 0 and (script_nav_len / body_text_len) > 0.95:
        return "Most content is inside <script> or <nav>, may not be article text"

    return None


def _extract_title(soup: BeautifulSoup, url: Optional[str] = None) -> str:
    """
    Extract the best possible title from HTML.
    
    Args:
        soup: BeautifulSoup parsed HTML
        url: Original URL as fallback
        
    Returns:
        Best available title
    """
    def _first_meta(*selectors):
        for selector in selectors:
            tag = soup.select_one(selector)
            if tag and tag.get("content"):
                content = tag.get("content").strip()
                if content:
                    return content
        return None

    # Try multiple sources in order of preference
    title = (
        _first_meta("meta[property='og:title']", "meta[name='twitter:title']") or
        (soup.find("h1").get_text(" ", strip=True) if soup.find("h1") else None) or
        (soup.title.string.strip() if soup.title and soup.title.string else None) or
        (url or "No Title")
    )
    
    return title


def _extract_with_trafilatura(html_content: str) -> Optional[str]:
    """
    Extract text using Trafilatura library.
    
    Args:
        html_content: Raw HTML content
        
    Returns:
        Extracted text or None if extraction failed
    """
    try:
        extracted = trafilatura.extract(
            html_content,
            include_comments=False,
            include_tables=False,
            include_images=False,
            favor_recall=True
        )
        return extracted.strip() if extracted else None
    except Exception:
        return None


def _extract_with_beautifulsoup(soup: BeautifulSoup) -> str:
    """
    Fallback extraction using BeautifulSoup.
    
    Args:
        soup: BeautifulSoup parsed HTML
        
    Returns:
        Extracted and cleaned text
    """
    # Remove unwanted elements
    for tag in soup(["script", "style", "aside", "nav", "footer", "header", "form", "button"]):
        tag.decompose()

    # Find main content container
    container = (
        soup.find("article") or 
        soup.find("div", {"role": "main"}) or 
        soup.body
    )

    if not container:
        return ""

    text_items = []
    seen_text = set()
    
    # Extract text from content elements
    for element in container.find_all(["h1", "h2", "h3", "p"]):
        text = element.get_text(" ", strip=True)
        
        if not text:
            continue
            
        if BOILERPLATE_REGEX.search(text) or JUNK_REGEX.search(text):
            continue
            
        if text in seen_text:
            continue
            
        seen_text.add(text)
        text_items.append(clean_whitespace(text))

    return "\n\n".join(text_items)


def clean_html_to_text(html_content: str, url: Optional[str] = None) -> Tuple[str, str]:
    """
    Extract main article text and title from HTML content.
    
    Args:
        html_content: Raw HTML content
        url: Original URL for fallback title
        
    Returns:
        Tuple of (title, cleaned_text)
    """
    soup = BeautifulSoup(html_content, "html.parser")
    title = _extract_title(soup, url)

    # Try Trafilatura first
    cleaned_text = _extract_with_trafilatura(html_content)
    
    # Fallback to BeautifulSoup if Trafilatura fails
    if not cleaned_text:
        cleaned_text = _extract_with_beautifulsoup(soup)

    # Remove duplicate title if present at start
    if cleaned_text:
        lines = cleaned_text.splitlines()
        if lines and lines[0].strip().lower() == title.strip().lower():
            cleaned_text = "\n".join(lines[1:]).lstrip()

    return title, cleaned_text


def handle_plain_text(text_content: str, url: Optional[str] = None) -> Tuple[str, str]:
    """
    Handle plain text content (non-HTML).
    
    Args:
        text_content: Plain text content
        url: Original URL for title
        
    Returns:
        Tuple of (title, cleaned_text)
    """
    title = url or "Plain Text Content"
    cleaned_text = clean_whitespace(text_content)
    
    return title, cleaned_text