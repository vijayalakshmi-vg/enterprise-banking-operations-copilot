
import os
from pathlib import Path
from dotenv import load_dotenv


# --------------------------------------------------
# Project configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
ENV_FILE = PROJECT_ROOT / ".env"

load_dotenv(dotenv_path=ENV_FILE)


# --------------------------------------------------
# Gemini configuration
# --------------------------------------------------

def get_gemini_api_key() -> str:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()

    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is missing or empty. "
            "Please configure it in the project .env file."
        )

    return api_key


# --------------------------------------------------
# Configuration validation
# --------------------------------------------------

def validate_config() -> None:
    """
    Validate required application configuration.
    Raises RuntimeError if required settings are missing.
    """
    get_gemini_api_key()

# --------------------------------------------------
# Database configuration
# --------------------------------------------------

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "sqlite+aiosqlite:///./banking_sessions.db"
)


def get_database_url() -> str:
    return DATABASE_URL