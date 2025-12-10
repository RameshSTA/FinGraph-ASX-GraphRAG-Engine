"""
Enterprise ETL Pipeline 

This module defines the core ingestion logic for processing unstructured financial
documents into a structured Knowledge Graph. It handles:
1. Document Parsing: Splitting raw text into semantic chunks.
2. Feature Engineering: Enriching chunks with metadata (Sentiment, Topics).
3. Graph Insertion: Loading nodes into Neo4j with rate-limiting for stability.
"""

import os
import sys
import time
import asyncio
from typing import List

# --- Path Configuration ---
# Ensure project root is in sys.path to allow absolute imports
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../"))
if project_root not in sys.path:
    sys.path.append(project_root)

from llama_index.core import SimpleDirectoryReader, Document
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core import Settings as LlamaSettings
from llama_index.graph_stores.neo4j import Neo4jPropertyGraphStore
from llama_index.core import PropertyGraphIndex

from src.config import settings
from src.utils.logger import get_logger
from src.ingestion.processor import clean_text, engineer_features

# Initialize structured logger
logger = get_logger("IngestionPipeline")

class IngestionPipeline:
    """
    Orchestrates the transformation and loading of document data into Neo4j.
    """

    def __init__(self) -> None:
        """
        Initializes the pipeline by setting up the Graph Store connection
        and configuring the semantic chunking strategy.
        """
        self._setup_store()
        self.splitter = SentenceSplitter(
            chunk_size=settings.CHUNK_SIZE, 
            chunk_overlap=settings.CHUNK_OVERLAP
        )

    def _setup_store(self) -> None:
        """
        Establishes the connection to the Neo4j Property Graph.
        
        Raises:
            Exception: If the connection to the Neo4j database fails.
        """
        try:
            self.graph_store = Neo4jPropertyGraphStore(
                username=settings.NEO4J_USERNAME,
                password=settings.NEO4J_PASSWORD,
                url=settings.NEO4J_URI,
            )
            self.index = PropertyGraphIndex.from_existing(
                property_graph_store=self.graph_store,
                embed_model=LlamaSettings.embed_model,
                llm=LlamaSettings.llm
            )
        except Exception as e:
            logger.critical(f"Failed to connect to Neo4j Graph Store: {e}")
            raise e

    def run(self, documents: List[Document]) -> None:
        """
        Executes the full ingestion lifecycle for a list of documents.

        Phase 1 (Processing): Cleans text, splits into chunks, and applies feature engineering.
        Phase 2 (Insertion): Batches nodes and inserts them into Neo4j with rate limiting.

        Args:
            documents (List[Document]): The raw documents to ingest.
        """
        logger.info(f"Starting ingestion pipeline for {len(documents)} documents.")
        
        nodes_to_insert = []
        
        # --- Phase 1: Processing & Enrichment ---
        for doc in documents:
            original_text = doc.get_content()
            cleaned_text = clean_text(original_text)
            
            if not cleaned_text:
                continue
                
            doc.set_content(cleaned_text)
            
            # Split document into smaller semantic chunks
            raw_nodes = self.splitter.get_nodes_from_documents([doc])
            
            # Enrich each chunk with metadata (Sentiment, Topics, etc.)
            for node in raw_nodes:
                enriched_node = engineer_features(node)
                nodes_to_insert.append(enriched_node)

        total_nodes = len(nodes_to_insert)
        if total_nodes == 0:
            logger.warning("No valid nodes generated from input documents. Aborting insertion.")
            return

        logger.info(f"Processing complete. Prepared {total_nodes} nodes for database insertion.")

        # --- Phase 2: Batch Insertion with Rate Limiting ---
        # We batch requests to respect API limits (Groq) and database throughput.
        BATCH_SIZE = 5
        SLEEP_TIME = 2  # Seconds to pause between batches
        
        for i in range(0, total_nodes, BATCH_SIZE):
            batch = nodes_to_insert[i : i + BATCH_SIZE]
            try:
                self.index.insert_nodes(batch)
                
                # Calculate progress for logging
                current_batch = (i // BATCH_SIZE) + 1
                total_batches = (total_nodes + BATCH_SIZE - 1) // BATCH_SIZE
                logger.info(f"Committed batch {current_batch}/{total_batches} to Knowledge Graph.")
                
                time.sleep(SLEEP_TIME) 
            except Exception as e:
                logger.error(f"Failed to insert batch starting at index {i}: {e}")
                time.sleep(10) # Extended backoff for error recovery

        logger.info("Ingestion pipeline completed successfully.")

def main() -> None:
    """
    CLI Entry point for running the Ingestion Pipeline directly.
    """
    logger.info("Initializing Enterprise ETL Pipeline CLI.")
    
    raw_data_path = os.path.join(project_root, "data/raw")
    
    # Validation: Ensure source data exists
    if not os.path.exists(raw_data_path) or not os.listdir(raw_data_path):
        logger.error(f"No data found in {raw_data_path}. Please execute the scraper first.")
        sys.exit(1)

    # Load raw documents
    documents = SimpleDirectoryReader(input_dir=raw_data_path, recursive=True).load_data()
    logger.info(f"Loaded {len(documents)} raw document pages from source.")

    # Apply Dev Mode Limits if configured
    if settings.DEBUG and len(documents) > 20:
        logger.info("DEBUG mode enabled. Trimming input to first 20 pages for testing.")
        documents = documents[:20]

    # Run Pipeline
    pipeline = IngestionPipeline()
    pipeline.run(documents)

if __name__ == "__main__":
    # Ensure AsyncIO event loop is active for LlamaIndex operations
    try:
        asyncio.get_event_loop()
    except RuntimeError:
        asyncio.set_event_loop(asyncio.new_event_loop())
    main()