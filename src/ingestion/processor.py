"""
Data Processing and Feature Engineering 

This module provides utility functions for cleaning raw text data and enriching
document nodes with semantic metadata. It handles:
1. Text Sanitization: Removal of non-ASCII characters and whitespace normalization.
2. Feature Engineering: Sentiment analysis using TextBlob and keyword-based topic classification.
"""

import re
import logging
from typing import Optional

from textblob import TextBlob
from llama_index.core.schema import TextNode

# Initialize module-level logger
# Note: In a full production app, you might import a central logger configuration.
logger = logging.getLogger("Processor")

# --- Runtime Dependency Check ---
# Ensures necessary NLTK corpora are available for TextBlob functionality.
try:
    _ = TextBlob("test").sentiment
except LookupError:
    logger.warning("TextBlob corpora not found. Initiating automatic download of NLTK dependencies.")
    try:
        import nltk
        nltk.download('punkt', quiet=True)
        nltk.download('brown', quiet=True)
        nltk.download('averaged_perceptron_tagger', quiet=True)
        logger.info("NLTK dependencies downloaded successfully.")
    except Exception as e:
        logger.error(f"Failed to download NLTK dependencies: {e}")

def clean_text(text: Optional[str]) -> str:
    """
    Sanitizes raw text by removing non-ASCII characters and normalizing whitespace.

    Args:
        text (Optional[str]): The raw input text string to clean.

    Returns:
        str: The sanitized, ASCII-only string. Returns an empty string if input is None.
    """
    if not text:
        return ""
    
    # Remove non-ASCII characters (e.g., special formatting, emojis)
    text = re.sub(r'[^\x00-\x7F]+', ' ', text)
    
    # Collapse multiple spaces/newlines into a single space and strip leading/trailing whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

def engineer_features(node: TextNode) -> TextNode:
    """
    Enriches a document node with calculated metadata features.

    This function adds the following metadata fields to the node:
    - 'sentiment_score': Float range [-1.0, 1.0] indicating text polarity.
    - 'topic': String classification based on keyword heuristics (ESG, Financials, Risk, General).

    Args:
        node (TextNode): The source document node to enrich.

    Returns:
        TextNode: The modified node with populated metadata.
    """
    text = node.get_content()
    
    # 1. Financial Sentiment Analysis
    try:
        blob = TextBlob(text)
        # Polarity: -1.0 (Negative) to 1.0 (Positive)
        node.metadata["sentiment_score"] = blob.sentiment.polarity
    except Exception as e:
        logger.error(f"Sentiment analysis failed for node {node.node_id[:8]}: {e}")
        # Default to neutral sentiment on failure
        node.metadata["sentiment_score"] = 0.0
    
    # 2. Heuristic Topic Classification
    # Classifies content based on the presence of domain-specific keywords.
    text_lower = text.lower()
    
    if any(term in text_lower for term in ["climate", "emission", "carbon", "sustainability"]):
        node.metadata["topic"] = "ESG"
    elif any(term in text_lower for term in ["revenue", "profit", "ebitda", "margin", "fiscal"]):
        node.metadata["topic"] = "Financials"
    elif any(term in text_lower for term in ["risk", "threat", "uncertainty", "compliance"]):
        node.metadata["topic"] = "Risk"
    else:
        node.metadata["topic"] = "General"
        
    return node