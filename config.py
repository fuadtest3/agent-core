"""
Agent Core Configuration
Centralized settings using pydantic-settings with .env support.
"""

from pydantic_settings import BaseSettings
from typing import Optional, List
import os


class Settings(BaseSettings):
    # Application
    APP_NAME: str = "Agent Core"
    VERSION: str = "1.0.0"
    DEBUG: bool = False
    LOG_LEVEL: str = "INFO"

    # API Server
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    API_KEY: str = "agent-core-secret-key-change-in-production"
    API_KEY_NAME: str = "X-API-Key"
    CORS_ORIGINS: List[str] = ["*"]

    # DeepSeek LLM
    DEEPSEEK_API_KEY: str = ""
    DEEPSEEK_BASE_URL: str = "https://api.deepseek.com/v1"
    DEEPSEEK_MODEL: str = "deepseek-chat"
    DEEPSEEK_MAX_TOKENS: int = 4096
    DEEPSEEK_TEMPERATURE: float = 0.7

    # Memory - ChromaDB
    CHROMA_PERSIST_DIR: str = "./data/chromadb"
    CHROMA_COLLECTION_NAME: str = "agent_memory"
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"

    # Memory - SQLite (Episodic)
    SQLITE_DB_PATH: str = "./data/episodic.db"

    # Agent Settings
    MAX_RETRIES: int = 10
    MAX_CONTEXT_MESSAGES: int = 20
    AGENT_TEMPERATURE: float = 0.3
    AGENT_MAX_TOKENS: int = 2048

    # Tools
    N8N_WEBHOOK_URL: str = ""
    N8N_API_KEY: str = ""
    WEB_SEARCH_TIMEOUT: int = 30
    CODE_EXECUTION_TIMEOUT: int = 30
    SHELL_TIMEOUT: int = 60

    # Security
    ALLOWED_COMMANDS: List[str] = [
        "ls", "cat", "head", "tail", "echo", "pwd", "whoami",
        "date", "df", "du", "ps", "top", "free", "uname",
        "git", "pip", "npm", "node", "python3", "python",
        "mkdir", "cp", "mv", "rm", "touch", "chmod",
        "curl", "wget", "which", "type", "command",
        "xdg-open", "open", "grep", "sort", "wc", "tee",
        "ping", "nslookup", "dig", "host",
    ]
    BLOCKED_COMMANDS: List[str] = [
        "rm -rf /", "sudo", "su", "passwd", "dd",
        "mkfs", "fdisk", "reboot", "shutdown", "init",
    ]
    ALLOWED_PATHS: List[str] = [
        "/home", "/tmp", "/var/tmp", "./",
    ]

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = True


settings = Settings()

# Ensure data directories exist
os.makedirs(os.path.dirname(settings.CHROMA_PERSIST_DIR) or ".", exist_ok=True)
os.makedirs(os.path.dirname(settings.SQLITE_DB_PATH) or ".", exist_ok=True)
