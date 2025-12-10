"""

This module orchestrates the extraction, transformation, and loading (ETL) of raw
financial documents into the Knowledge Graph. It serves as the entry point for
the data ingestion pipeline.

Process Flow:
1. Validates the existence of raw data (Bronze Layer).
2. Loads documents using LlamaIndex SimpleDirectoryReader.
3. Applies safety limits for development environments.
4. Initializes and executes the IngestionPipeline.
"""

import os
import sys
import asyncio
import logging

# --- Path Configuration ---
# Ensure project root is in sys.path to allow absolute imports
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../"))
if project_root not in sys.path:
    sys.path.append(project_root)

from llama_index.core import SimpleDirectoryReader
from src.ingestion.pipeline import IngestionPipeline
from src.utils.logger import get_logger

# Initialize structured logger
logger = get_logger("IngestionScript")

def main() -> None:
    """
    Main execution entry point for the ETL pipeline.
    
    Raises:
        SystemExit: If no data is found in the source directory.
        Exception: Propagates any critical errors during pipeline execution.
    """
    logger.info("Starting Enterprise ETL Pipeline initialization.")
    
    # 1. Define Data Source (Bronze Layer)
    raw_data_path = os.path.join(project_root, "data/raw")
    
    if not os.path.exists(raw_data_path) or not os.listdir(raw_data_path):
        logger.error(f"No data found in {raw_data_path}. Ensure the scraper has been executed.")
        sys.exit(1)

    # 2. Load Documents
    logger.info("Loading raw PDF documents from source directory.")
    try:
        documents = SimpleDirectoryReader(
            input_dir=raw_data_path,
            recursive=True
        ).load_data()
    except Exception as e:
        logger.critical(f"Failed to load documents: {e}")
        raise e
    
    logger.info(f"Successfully loaded {len(documents)} raw pages.")

    # --- Dev Mode Limiter ---
    # Limits processing to the first 20 pages to prevent API rate limit exhaustion.
    # This acts as a safeguard for free-tier usage.
    MAX_DEV_PAGES = 20
    if len(documents) > MAX_DEV_PAGES:
        logger.warning(
            f"Dev Mode Active: Trimming input from {len(documents)} to {MAX_DEV_PAGES} pages "
            "to conserve API credits."
        )
        documents = documents[:MAX_DEV_PAGES]
    # ------------------------

    # 3. Initialize Pipeline
    logger.info("Initializing Ingestion Pipeline components.")
    pipeline = IngestionPipeline()

    # 4. Execute Pipeline
    try:
        logger.info("Beginning pipeline execution.")
        pipeline.run(documents)
        logger.info("ETL Cycle completed successfully. Knowledge Graph has been updated.")
    except Exception as e:
        logger.error(f"Pipeline execution failed: {e}")
        raise e

if __name__ == "__main__":
    # Ensure a valid AsyncIO event loop exists for LlamaIndex operations
    try:
        asyncio.get_event_loop()
    except RuntimeError:
        asyncio.set_event_loop(asyncio.new_event_loop())
        
    main()