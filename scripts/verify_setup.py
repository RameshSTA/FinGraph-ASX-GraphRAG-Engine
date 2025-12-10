"""
System Integrity Smoke Test.

This script validates the connectivity and operational status of the core
external services: the Intelligence Engine (Groq API) and the Knowledge Graph
Store (Neo4j). It is intended to be run prior to starting the main application
to ensure the environment is correctly configured.
"""

import os
import sys
import logging
from dotenv import load_dotenv
from neo4j import GraphDatabase
from groq import Groq

# Configure logging format for clarity
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] [%(levelname)s] %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger("SmokeTest")

# 1. Load Environment Variables
load_dotenv()

def smoke_test() -> None:
    """
    Executes connection tests for external dependencies.
    
    Performs the following checks:
    1. Groq API: Sends a minimal inference request to verify API key and model access.
    2. Neo4j: Verifies TCP connectivity and authentication to the graph database.
    """
    logger.info("Initiating System Smoke Test sequence...")
    
    # --- TEST 1: INTELLIGENCE LAYER (GROQ) ---
    logger.info("Step 1/2: Testing Intelligence Service (Groq)...")
    try:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not found in environment variables.")

        client = Groq(api_key=api_key)
        
        # Send a deterministic prompt to verify logic availability
        chat_completion = client.chat.completions.create(
            messages=[{"role": "user", "content": "Return the word 'OPERATIONAL' only."}],
            model=os.getenv("GROQ_MODEL_FAST", "llama-3.1-8b-instant"),
        )
        
        result = chat_completion.choices[0].message.content
        
        if "OPERATIONAL" in result:
             logger.info("Groq Service status: PASS")
        else:
             logger.warning(f"Groq Service replied with unexpected output: '{result}'")

    except Exception as e:
        logger.error(f"Groq Service Connection Failed: {e}")

    # --- TEST 2: MEMORY LAYER (NEO4J) ---
    logger.info("Step 2/2: Testing Knowledge Graph (Neo4j)...")
    try:
        uri = os.getenv("NEO4J_URI")
        username = os.getenv("NEO4J_USERNAME")
        password = os.getenv("NEO4J_PASSWORD")

        if not all([uri, username, password]):
            raise ValueError("Neo4j credentials incomplete in environment variables.")

        auth = (username, password)
        driver = GraphDatabase.driver(uri, auth=auth)
        
        # Verify connectivity to the AuraDB instance
        driver.verify_connectivity()
        logger.info("Neo4j Service status: PASS")
        
        # Close driver to release resources
        driver.close()

    except Exception as e:
        logger.error(f"Neo4j Service Connection Failed: {e}")

    logger.info("Smoke Test sequence complete.")

if __name__ == "__main__":
    smoke_test()