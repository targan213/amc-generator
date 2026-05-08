from pathlib import Path
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    anthropic_api_key: str = ""
    model: str = "claude-opus-4-7"
    embed_model: str = "all-MiniLM-L6-v2"
    chroma_path: str = "chroma_db"
    n_retrieve: int = 5

    base_dir: Path = Path(__file__).resolve().parents[2]
    data_raw: Path = base_dir / "data" / "raw"
    data_processed: Path = base_dir / "data" / "processed"
    data_generated: Path = base_dir / "data" / "generated"
    data_rejected: Path = base_dir / "data" / "rejected"

    class Config:
        env_file = ".env"


settings = Settings()
