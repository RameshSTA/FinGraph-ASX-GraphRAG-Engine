"""
Integration Tests for Ingestion Pipeline.

Uses mocking to simulate Neo4j connections and overrides LlamaIndex global settings
to prevent default OpenAI model initialization failures.
"""

import pytest
from unittest.mock import MagicMock, patch
from src.ingestion.pipeline import IngestionPipeline

@pytest.fixture
def mock_settings():
    """Mocks the project config settings to avoid missing env var errors."""
    with patch("src.ingestion.pipeline.settings") as mock:
        mock.NEO4J_URI = "bolt://localhost:7687"
        mock.NEO4J_USERNAME = "neo4j"
        mock.NEO4J_PASSWORD = "password"
        mock.CHUNK_SIZE = 512
        mock.CHUNK_OVERLAP = 20
        yield mock

@pytest.fixture
def mock_components():
    """
    Mocks the external LlamaIndex components.
    
    Crucially, this patches 'LlamaSettings' to prevent the pipeline from 
    auto-initializing the default OpenAI embedding model, which causes crashes 
    when no API key is present.
    """
    with patch("src.ingestion.pipeline.Neo4jPropertyGraphStore") as mock_store, \
         patch("src.ingestion.pipeline.PropertyGraphIndex") as mock_index, \
         patch("src.ingestion.pipeline.SentenceSplitter") as mock_splitter, \
         patch("src.ingestion.pipeline.LlamaSettings") as mock_llama_settings:
        
        # Setup the mock index to return a mock object
        index_instance = MagicMock()
        mock_index.from_existing.return_value = index_instance
        
        # --- CRITICAL FIX ---
        # Mock the embed_model and llm so LlamaIndex doesn't try to load OpenAI defaults
        mock_llama_settings.embed_model = MagicMock()
        mock_llama_settings.llm = MagicMock()
        
        yield {
            "store": mock_store,
            "index": mock_index,
            "index_instance": index_instance,
            "splitter": mock_splitter,
            "settings": mock_llama_settings
        }

def test_pipeline_initialization(mock_settings, mock_components):
    """Test that the pipeline initializes its components correctly."""
    pipeline = IngestionPipeline()
    
    # Check if Neo4j Store was initialized
    mock_components["store"].assert_called_once()
    # Check if Index was loaded
    mock_components["index"].from_existing.assert_called_once()

def test_pipeline_run_empty(mock_settings, mock_components):
    """Test that running with empty documents handles gracefully."""
    pipeline = IngestionPipeline()
    pipeline.run([])
    
    # Ensure insert_nodes was NEVER called (optimization check)
    mock_components["index_instance"].insert_nodes.assert_not_called()