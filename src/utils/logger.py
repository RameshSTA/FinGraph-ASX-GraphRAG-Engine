"""
Application Logging Utility.

This module provides a centralized logging configuration to ensure consistent
output formatting across all application components. It implements a standard
factory pattern for retrieving configured logger instances.

Output Format:
    [YYYY-MM-DD HH:MM:SS] [LEVEL] [LOGGER_NAME]: Message
"""

import logging
import sys

def get_logger(name: str) -> logging.Logger:
    """
    Retrieves a configured logger instance with standardized formatting.

    This function follows the Singleton-like pattern of the logging module,
    ensuring that handlers are attached only once to avoid duplicate log entries.
    It defaults to streaming logs to stdout, which is standard for containerized
    applications (Docker/Kubernetes).

    Args:
        name (str): The name of the logger, typically `__name__` or a service identifier.

    Returns:
        logging.Logger: A configured logger instance ready for use.
    """
    logger = logging.getLogger(name)
    
    # Check if handlers already exist to prevent duplicate logging
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        
        # Configure StreamHandler for standard output
        handler = logging.StreamHandler(sys.stdout)
        
        # Define the enterprise standard format
        formatter = logging.Formatter(
            fmt='[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        
    return logger