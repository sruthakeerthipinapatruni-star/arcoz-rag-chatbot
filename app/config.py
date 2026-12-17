from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path

class Settings(BaseSettings):
    GROK_API_KEY: str
    GROK_BASE_URL: str = "https://api.x.ai/v1"
    GROK_MODEL: str = "grok-beta"
    
    AWS_REGION: str = "us-east-1"
    AWS_ACCESS_KEY_ID: str = ""
    AWS_SECRET_ACCESS_KEY: str = ""
    S3_BUCKET_NAME: str = "arcoz-rag-poc-bucket"
    
    CHROMA_PERSIST_DIR: str = "./data/chroma_db"
    LOCAL_TEMP_DIR: str = "./data/temp_docs"
    RULES_DOC_PATH: str = "./data/rules/bank_master_rules.pdf"

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

settings = Settings()

# Ensure directories exist
Path(settings.CHROMA_PERSIST_DIR).mkdir(parents=True, exist_ok=True)
Path(settings.LOCAL_TEMP_DIR).mkdir(parents=True, exist_ok=True)
Path(settings.RULES_DOC_PATH).parent.mkdir(parents=True, exist_ok=True)