import os
from dotenv import load_dotenv
from typing import Dict, Any

# Load settings from environment
load_dotenv()

class Config:
    """
    Central configuration for the application.
    Handles all settings and supports overrides from environment variables.
    """
    # API Keys
    GOOGLE_API_KEY = os.getenv("GEMINI_API_KEY")
    
    # Text segmentation settings
    TEXT_SEGMENT_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
    TEXT_SEGMENT_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))
    
    # Model settings
    MODEL_NAME = os.getenv("MODEL_NAME", "gemma-3-27b-it")
    VECTOR_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    
    # Search settings
    TOP_K = int(os.getenv("TOP_K", "4"))
    
    # LLM settings
    LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.7"))
    MAX_TOKENS = int(os.getenv("MAX_TOKENS", "2048"))
    
    # Memory settings
    MAX_HISTORY_TOKENS = int(os.getenv("MAX_HISTORY_TOKENS", "2000"))
    
    @classmethod
    def get_llm_params(cls) -> Dict[str, Any]:
        """
        Collect LLM settings into a dictionary for easy use.
        
        Returns:
            Dict[str, Any]: Dictionary containing LLM configuration
        """
        return {
            "temperature": cls.LLM_TEMPERATURE,
            "max_output_tokens": cls.MAX_TOKENS,
        }
    
    @classmethod
    def is_valid(cls) -> bool:
        """
        Verify that all required settings are present.
        
        Returns:
            bool: True if configuration is complete, False otherwise
        """
        return bool(cls.GOOGLE_API_KEY)