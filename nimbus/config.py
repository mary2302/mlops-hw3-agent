import os
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from pydantic import AnyHttpUrl, BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt
from sqlalchemy import URL


class EmbeddingSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str
    base_url: AnyHttpUrl
    dimensions: PositiveInt
    batch_size: PositiveInt
    timeout_seconds: PositiveFloat


class RetrievalSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    top_k: PositiveInt
    score_threshold: float | None = Field(ge=-1, le=1)
    context_min_score: float = Field(ge=-1, le=1)
    timeout_seconds: PositiveFloat


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    embeddings: EmbeddingSettings
    retrieval: RetrievalSettings
    domain_url: AnyHttpUrl
    qdrant_url: AnyHttpUrl
    knowledge_collection: str = Field(pattern=r"^knowledge(?:_[a-z0-9_]+)?$")
    health_timeout_seconds: PositiveFloat


def load_settings() -> Settings:
    directory = Path(__file__).resolve().parents[1] / "conf"
    with initialize_config_dir(config_dir=str(directory), version_base="1.3"):
        config = compose(config_name="config")
    return Settings.model_validate(OmegaConf.to_container(config, resolve=True))


def database_url() -> URL:
    return URL.create(
        "postgresql+psycopg",
        host="postgres",
        database=os.environ["POSTGRES_DB"],
        username=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
    )
