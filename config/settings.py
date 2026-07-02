"""Application settings loaded from environment variables."""

import os
from dotenv import load_dotenv

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), ".env"))


class Settings:
    anthropic_api_key: str = os.getenv("ANTHROPIC_API_KEY", "")
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    sendgrid_api_key: str = os.getenv("SENDGRID_API_KEY", "")
    from_email: str = os.getenv("FROM_EMAIL", "noreply@redrob.ai")
    interviewer_email: str = os.getenv("INTERVIEWER_EMAIL", "hr@company.com")
    pinecone_api_key: str = os.getenv("PINECONE_API_KEY", "")
    pinecone_index: str = os.getenv("PINECONE_INDEX", "resume-embeddings")
    database_url: str = os.getenv("DATABASE_URL", "postgresql://user:pass@localhost/screening")
    redis_url: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    top_n: int = int(os.getenv("TOP_N", "10"))
    debug: bool = os.getenv("DEBUG", "false").lower() == "true"