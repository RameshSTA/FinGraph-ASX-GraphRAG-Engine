"""
ASX Financial Report Scraper.

This module is responsible for fetching annual financial reports (PDFs) for targeted
ASX companies. It utilizes a hybrid scraping approach using Playwright (WebKit engine)
to handle dynamic content and potential anti-bot measures.

Key Features:
- WebKit Browser Engine (Safari) for reduced bot detection.
- Dual-mode download handling (Event listener vs. Direct buffer write).
- Automatic file validation to reject corrupted or incomplete downloads.
"""

import os
import sys
import time
from typing import Dict
from playwright.sync_api import sync_playwright

# --- Path Configuration ---
# Ensure project root is in sys.path to allow absolute imports from src
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../"))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.utils.logger import get_logger

# Initialize structured logger
logger = get_logger("ScraperScript")

# Configuration Constants
SAVE_DIR = os.path.join(project_root, "data/raw")
ASX_TARGETS: Dict[str, str] = {
    "BHP": "https://www.bhp.com/-/media/documents/investors/annual-reports/2024/240827_bhpannualreport2024.pdf",
    "RIO": "https://www.riotinto.com/-/media/Content/Documents/Invest/Financial-news-and-performance/Annual-reports/2023/Rio-Tinto-Annual-Report-2023.pdf",
    "CBA": "https://www.commbank.com.au/content/dam/commbank/about-us/shareholders/us-investors/docs/2024-US-Financial-Report.pdf"
}

def ensure_dir(path: str) -> None:
    """
    Ensures that the specified directory exists, creating it if necessary.

    Args:
        path (str): The directory path to validate or create.
    """
    if not os.path.exists(path):
        os.makedirs(path)
        logger.info(f"Created directory: {path}")

def validate_pdf(path: str) -> bool:
    """
    Validates the integrity of a downloaded PDF based on file size.

    This function acts as a safeguard against broken downloads, WAF blocking pages,
    or empty files. A file size threshold of 0.1 MB (100KB) is used.

    Args:
        path (str): The file path to the PDF.

    Returns:
        bool: True if valid, False if invalid (file is then removed).
    """
    if not os.path.exists(path):
        return False
    
    size_mb = os.path.getsize(path) / (1024 * 1024)
    if size_mb < 0.1: 
        logger.warning(f"File validation failed: {path} is too small ({size_mb:.2f} MB). Removing file.")
        os.remove(path)
        return False
    
    return True

def run_scraper() -> None:
    """
    Executes the main scraping workflow.

    Iterates through the ASX_TARGETS list, attempting to download each report
    using a headless WebKit browser. Implements a fallback mechanism if standard
    download events are not triggered.
    """
    ensure_dir(SAVE_DIR)
    logger.info("Starting Hybrid Scraper using Playwright engine.")

    with sync_playwright() as p:
        # Using WebKit (Safari engine) often bypasses anti-bot checks more effectively than Chromium
        browser = p.webkit.launch(headless=True)
        context = browser.new_context(
            user_agent="Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Safari/605.1.15",
            accept_downloads=True
        )

        for ticker, url in ASX_TARGETS.items():
            filename = f"{ticker}_2024.pdf"
            save_path = os.path.join(SAVE_DIR, filename)

            # Skip if file already exists and is valid
            if os.path.exists(save_path) and validate_pdf(save_path):
                logger.info(f"Target {ticker} already exists and is valid. Skipping.")
                continue

            logger.info(f"Initiating download for {ticker}...")

            try:
                page = context.new_page()
                
                # Method 1: Expect Download Event
                # Best for sites that trigger a file download attachment
                try:
                    with page.expect_download(timeout=60000) as download_info:
                        try:
                            page.goto(url, wait_until="domcontentloaded", timeout=60000)
                        except Exception:
                            # Ignore navigation timeouts if the download has successfully started
                            pass 
                    
                    download = download_info.value
                    download.save_as(save_path)
                    
                    if validate_pdf(save_path):
                        logger.info(f"Successfully captured: {filename}")
                    else:
                        logger.error(f"Validation failed for {ticker} after download event.")

                except Exception:
                    # Method 2: Fallback to Direct Buffer Download
                    # Useful if the URL renders the PDF in-browser instead of triggering a download
                    logger.warning(f"Download event not detected for {ticker}. Attempting direct buffer read.")
                    response = page.goto(url, timeout=60000)
                    
                    if response.status == 200:
                        with open(save_path, "wb") as f:
                            f.write(response.body())
                        logger.info(f"Successfully saved via buffer write: {filename}")
                    else:
                        logger.error(f"Failed to fetch {ticker}: HTTP {response.status}")

                page.close()
                time.sleep(2) # Politeness delay to prevent rate limiting

            except Exception as e:
                logger.error(f"Critical error processing {ticker}: {e}")

        browser.close()
        logger.info("Scraping workflow completed.")

if __name__ == "__main__":
    # Note: Ensure Playwright browsers are installed using `playwright install webkit`
    run_scraper()