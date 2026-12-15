import os
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from pydantic import AnyHttpUrl, BaseModel, ConfigDict, PositiveFloat
from sqlalchemy import URL


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    domain_url: AnyHttpUrl
    qdrant_url: AnyHttpUrl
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
