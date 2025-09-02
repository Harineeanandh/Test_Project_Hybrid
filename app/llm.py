import os
from dotenv import load_dotenv
from openai import OpenAI
import numpy as np
from nltk.tokenize import sent_tokenize
from app import nlp  

# Load .env file
load_dotenv()
print(os.getenv("LLM_API_KEY"))

# Initialize OpenAI client once
client = OpenAI(api_key=os.getenv("LLM_API_KEY"))


# --- Extract sentences from cleaned text ---
def extract_sentences(text):
    """
    Splits cleaned text into sentences.
    Returns a list of sentences in the order they appear.
    """
    lines = text.split("\n")
    sentences = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        # Split line into sentences using NLTK
        line_sents = sent_tokenize(line)
        sentences.extend([s for s in line_sents if s])
    return sentences


# --- Select candidate sentences ---
def select_summary_sentences(sentences, scores):
    """
    Selects all important sentences based on dynamic thresholds and minimum guarantees.
    Returns sentences in their original order in the text.
    """

    sentence_count = len(sentences)
    scores = np.array(scores)

    # --- Determine thresholds and minimum guarantees based on article length ---
    if sentence_count <= 25:  # short
        min_pct = 0.85
        rel_threshold = 0.3
    elif 26 <= sentence_count <= 60:  # short-medium
        min_pct = 0.75
        rel_threshold = 0.4
    elif 61 <= sentence_count <= 100:  # long-medium
        min_pct = 0.7
        rel_threshold = 0.5
    else:  # >100 sentences, long
        min_pct = 0.65
        rel_threshold = 0.5

    # Relative threshold: score >= max(rel_threshold, mean_score)
    mean_score = np.mean(scores)
    threshold = max(rel_threshold, mean_score)

    # Select sentences above threshold
    selected_indices = [i for i, sc in enumerate(scores) if sc >= threshold]

    # Ensure minimum guarantee
    min_count = int(min_pct * sentence_count)
    if len(selected_indices) < min_count:
        remaining_indices = sorted(
            [(i, sc) for i, sc in enumerate(scores) if i not in selected_indices],
            key=lambda x: x[1],
            reverse=True
        )
        for idx, _ in remaining_indices:
            selected_indices.append(idx)
            if len(selected_indices) >= min_count:
                break

    # Sort by original order
    selected_indices = sorted(selected_indices)
    candidate_sentences = [sentences[i] for i in selected_indices]

    return candidate_sentences


# --- Full pipeline: produce summary using LLM ---
def produce_summary(full_text, title=""):
    """
    Extracts sentences from cleaned text, scores them, selects candidate sentences,
    and produces a human-like summary using the LLM.
    """

    # 1. Extract all sentences from the cleaned text
    sentences = extract_sentences(full_text)

    # 2. Compute scores for all sentences
    is_under_heading = [False] * len(sentences)  # cleaned text has no headings
    score_dict = nlp.score_sentences(title, sentences, is_under_heading)
    scores = [score_dict[sent] for sent in sentences]

    # 3. Select candidate sentences
    candidate_sents = select_summary_sentences(sentences, scores)

    # 4. Decide summary length based on number of candidate sentences
    sentence_count = len(candidate_sents)
    if sentence_count <= 25:
        summary_len = 3
    elif 26 <= sentence_count <= 60:
        summary_len = 4
    elif 61 <= sentence_count <= 100:
        summary_len = 4
    else:
        summary_len = 5

    # 5. LLM prompt
    prompt = f"""
You are an assistant that summarizes articles.

Here are the important sentences extracted from the article (in order of relevance):
{chr(10).join(candidate_sents)}

Task:
- Write a human-like summary using exactly {summary_len} sentences.
- Preserve the logical order of relevance.
- Do not introduce unrelated details.
"""

    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
    )

    return resp.choices[0].message.content.strip()
