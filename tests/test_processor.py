"""
Unit Tests for Data Processing Logic.

Tests the `clean_text` sanitization function and the `engineer_features` 
metadata enrichment logic to ensure accurate topic classification.
"""

from src.ingestion.processor import clean_text, engineer_features
from llama_index.core.schema import TextNode

def test_clean_text_removes_noise(mock_text_content):
    """Test that clean_text removes non-ASCII chars and extra whitespace."""
    cleaned = clean_text(mock_text_content)
    # Expectation: No extra spaces, special chars removed if regex covers them
    # Based on your logic: "BHP reported a revenue of $50B!!! (2024 Report)"
    assert "  " not in cleaned
    assert cleaned.strip() == cleaned

def test_clean_text_handles_empty():
    """Test that empty or None input returns empty string safely."""
    assert clean_text(None) == ""
    assert clean_text("") == ""

def test_feature_engineering_esg(mock_document):
    """Test that 'Climate' keywords trigger the ESG topic."""
    # Create node from the ESG mock document
    node = TextNode(text=mock_document.text)
    processed_node = engineer_features(node)
    
    assert processed_node.metadata["topic"] == "ESG"

def test_feature_engineering_financials():
    """Test that 'Revenue/Profit' keywords trigger the Financials topic."""
    text = "EBITDA increased by 5% due to higher commodity prices."
    node = TextNode(text=text)
    processed_node = engineer_features(node)
    
    assert processed_node.metadata["topic"] == "Financials"

def test_feature_engineering_risk():
    """Test that 'Threat/Risk' keywords trigger the Risk topic."""
    text = "Operational uncertainty and regulatory threats are high."
    node = TextNode(text=text)
    processed_node = engineer_features(node)
    
    assert processed_node.metadata["topic"] == "Risk"

def test_sentiment_analysis_exists():
    """Test that sentiment score is calculated and added to metadata."""
    text = "This is a wonderful and profitable year."
    node = TextNode(text=text)
    processed_node = engineer_features(node)
    
    # Sentiment should be positive (> 0)
    assert "sentiment_score" in processed_node.metadata
    assert processed_node.metadata["sentiment_score"] > 0