"""
Graph Query Engine

This module implements the core Retrieval-Augmented Generation (RAG) engine,
managing the lifecycle of the Large Language Model (LLM), Embedding models,
and the Neo4j Knowledge Graph connection.

It implements the Singleton pattern to ensure that expensive resources (database
connections and model initializations) are instantiated only once during the
application's runtime.
"""

from typing import Any, Optional

from llama_index.core import PropertyGraphIndex, Settings
from llama_index.llms.groq import Groq
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.graph_stores.neo4j import Neo4jPropertyGraphStore

from src.config import settings
from src.utils.logger import get_logger

# Initialize module-level logger
logger = get_logger(__name__)

class GraphEngine:
    """
    Singleton manager for the Knowledge Graph Query Engine.
    
    This class handles the initialization of the LlamaIndex components, including
    the Groq LLM, HuggingFace embeddings, and the Neo4j graph store connection.
    It provides a unified interface for querying the knowledge graph.
    """
    
    _instance: Optional[Any] = None

    @classmethod
    def get_instance(cls) -> Any:
        """
        Retrieves the singleton instance of the query engine.
        
        If the instance does not exist, it triggers the initialization process.
        
        Returns:
            Any: The initialized LlamaIndex QueryEngine instance.
        """
        if cls._instance is None:
            cls._instance = cls._load_engine()
        return cls._instance

    @staticmethod
    def _load_engine() -> Any:
        """
        Initializes the graph engine components and establishes database connections.
        
        This method performs the following critical steps:
        1. Configures the Groq LLM and HuggingFace Embedding models.
        2. Overrides global LlamaIndex settings to prevent default OpenAI lookups.
        3. Connects to the Neo4j Property Graph Store.
        4. Loads the existing graph index and creates a query engine.
        
        Returns:
            Any: A configured query engine ready for inference.
        """
        logger.info("Initializing Graph Engine and configuring global model settings.")
        
        # 1. Initialize Models
        llm = Groq(
            model=settings.GROQ_MODEL, 
            api_key=settings.GROQ_API_KEY
        )
        embed_model = HuggingFaceEmbedding(
            model_name=settings.EMBEDDING_MODEL
        )
        
        # --- Configuration Override ---
        # Explicitly set the global Settings to use Groq and HuggingFace.
        # This prevents LlamaIndex from attempting to initialize default OpenAI models,
        # which would fail without an OPENAI_API_KEY.
        Settings.llm = llm
        Settings.embed_model = embed_model
        # ------------------------------
        
        # 2. Connect to Neo4j Graph Store
        try:
            graph_store = Neo4jPropertyGraphStore(
                username=settings.NEO4J_USERNAME,
                password=settings.NEO4J_PASSWORD,
                url=settings.NEO4J_URI,
            )
        except Exception as e:
            logger.critical(f"Failed to connect to Neo4j Graph Store: {e}")
            raise e
        
        # 3. Load Index from Storage
        # Loads the property graph index using the pre-configured store and models.
        index = PropertyGraphIndex.from_existing(
            property_graph_store=graph_store,
            embed_model=embed_model,
            llm=llm
        )
        
        # 4. Create and Return Retriever
        # Configures the engine to include source text in responses and retrieve top-k results.
        return index.as_query_engine(
            include_text=True,
            similarity_top_k=5
        )