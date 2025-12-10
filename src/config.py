"""
Application Configuration Management.

This module handles the centralized loading of application settings. It implements a
hybrid configuration strategy:
1. Static Defaults: Loaded from a `settings.yaml` file (for non-sensitive defaults).
2. Environment Secrets: Loaded from a `.env` file (for API keys and credentials).
3. Runtime Validation: Uses Pydantic to strictly validate types and required fields.
"""

import os
import yaml
from typing import Any, Dict
from pydantic_settings import BaseSettings, SettingsConfigDict

def load_yaml_config() -> Dict[str, Any]:
    """
    Loads static configuration defaults from the YAML file.

    Returns:
        Dict[str, Any]: A dictionary containing the parsed YAML configuration,
        or an empty dictionary if the file is not found.
    """
    # Resolve the absolute path to the config/settings.yaml file
    current_dir = os.path.dirname(os.path.abspath(__file__))
    yaml_path = os.path.join(current_dir, "../config/settings.yaml")
    
    if os.path.exists(yaml_path):
        try:
            with open(yaml_path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        except Exception as e:
            # Fallback to empty dict if YAML is malformed
            print(f"Warning: Failed to load settings.yaml: {e}")
            return {}
            
    return {}

# Load YAML configuration once at module level
yaml_config = load_yaml_config()

class Settings(BaseSettings):
    """
    Application Settings Schema.

    Defines the configuration structure and validation rules for the application.
    Fields are populated in the following precedence order:
    1. Environment Variables (Highest priority)
    2. .env file
    3. YAML file defaults (via `yaml_config`)
    4. Pydantic field defaults (Lowest priority)
    """

    # --- 1. Application Metadata ---
    APP_NAME: str = yaml_config.get("app", {}).get("name", "FinGraph AI")
    DEBUG: bool = yaml_config.get("app", {}).get("debug", False)
    
    # --- 2. Database Connections (Secrets) ---
    # These fields are required and must be present in the environment or .env file
    NEO4J_URI: str
    NEO4J_USERNAME: str
    NEO4J_PASSWORD: str
    
    # --- 3. AI Model Configuration ---
    GROQ_API_KEY: str
    HF_TOKEN: str = ""  # Optional: Only needed for gated HuggingFace models
    
    # Model Identifiers (Loaded from YAML with safe defaults)
    GROQ_MODEL: str = yaml_config.get("llm", {}).get("default_model", "llama-3.1-8b-instant")
    GROQ_MODEL_SMART: str = yaml_config.get("llm", {}).get("smart_model", "llama-3.3-70b-versatile")
    EMBEDDING_MODEL: str = yaml_config.get("llm", {}).get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2")
    
    # --- 4. Data Ingestion Pipeline ---
    CHUNK_SIZE: int = yaml_config.get("ingestion", {}).get("chunk_size", 512)
    CHUNK_OVERLAP: int = yaml_config.get("ingestion", {}).get("chunk_overlap", 20)

    # --- 5. Pydantic Configuration ---
    model_config = SettingsConfigDict(
        env_file=".env", 
        env_file_encoding="utf-8",
        extra="ignore"  # Ignore extra fields in .env not defined here
    )

# Instantiate Singleton
settings = Settings()