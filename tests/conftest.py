"""
Pytest Configuration and Fixtures.

This module defines shared fixtures for unit and integration tests.
It provides mock documents and nodes to simulate real data without
needing to connect to external services (like Neo4j) during basic testing.
"""

import pytest
from llama_index.core import Document
from llama_index.core.schema import TextNode

@pytest.fixture
def mock_text_content() -> str:
    """Returns a sample text string with noise for cleaning tests."""
    return "  BHP reported a revenue of $50B!!!  \n  (2024 Report)  "

@pytest.fixture
def mock_document() -> Document:
    """Returns a LlamaIndex Document object with financial content."""
    text = (
        "Climate change poses a significant risk to our operations. "
        "We are committed to reducing carbon emissions by 2030."
    )
    return Document(text=text, metadata={"filename": "test_report.pdf"})

@pytest.fixture
def mock_node() -> TextNode:
    """Returns a LlamaIndex TextNode for feature engineering tests."""
    text = "Liquidity risk remains a threat to our balance sheet stability."
    return TextNode(text=text, id_="node-123")