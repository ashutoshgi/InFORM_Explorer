"""Application settings loaded from environment / .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

EXPLORER_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INFORM_ROOT = EXPLORER_ROOT.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(EXPLORER_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    inform_root: Path = Field(default=DEFAULT_INFORM_ROOT, alias="INFORM_ROOT")
    data_root: Path = Field(default=DEFAULT_INFORM_ROOT / "Data", alias="DATA_ROOT")
    embeddings_root: Path | None = Field(default=None, alias="EMBEDDINGS_ROOT")
    inventory_csv: Path | None = Field(default=None, alias="INVENTORY_CSV")
    footprints_geojson: Path = Field(
        default=DEFAULT_INFORM_ROOT
        / "Data"
        / "Dataset_extent_geojson_v2"
        / "01_training_footprints.geojson",
        alias="FOOTPRINTS_GEOJSON",
    )
    derived_dir: Path = Field(
        default=EXPLORER_ROOT / "data" / "derived",
        alias="DERIVED_DIR",
    )
    corpora_config: Path = Field(
        default=EXPLORER_ROOT / "configs" / "corpora.yaml",
        alias="CORPORA_CONFIG",
    )
    api_host: str = Field(default="127.0.0.1", alias="API_HOST")
    api_port: int = Field(default=8000, alias="API_PORT")
    cors_origins: str = Field(
        default="http://localhost:5173,http://127.0.0.1:5173",
        alias="CORS_ORIGINS",
    )
    sample_points_per_product: int = Field(default=200, alias="SAMPLE_POINTS_PER_PRODUCT")
    sample_seed: int = Field(default=42, alias="SAMPLE_SEED")

    @field_validator("embeddings_root", "inventory_csv", mode="before")
    @classmethod
    def _empty_path_to_none(cls, value):
        if value is None:
            return None
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @property
    def cors_origin_list(self) -> List[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def catalog_path(self) -> Path:
        return self.derived_dir / "catalog.json"

    @property
    def footprints_derived_path(self) -> Path:
        return self.derived_dir / "training_footprints.geojson"

    @property
    def sample_points_path(self) -> Path:
        return self.derived_dir / "sample_points.geojson"

    @property
    def summary_path(self) -> Path:
        return self.derived_dir / "summary.json"

    @property
    def centers_path(self) -> Path:
        return self.derived_dir / "product_centers.geojson"

    @property
    def domain_aggregates_path(self) -> Path:
        return self.derived_dir / "domain_aggregates.geojson"

    @property
    def embedding_index_path(self) -> Path:
        return self.derived_dir / "embedding_index.json"

    @property
    def embedding_pca_path(self) -> Path:
        return self.derived_dir / "pca_global_v1.npz"

    @property
    def embedding_grid_coarse_path(self) -> Path:
        return self.derived_dir / "embedding_grid_1deg.geojson"

    @property
    def embedding_grid_fine_path(self) -> Path:
        return self.derived_dir / "embedding_grid_0p25deg.geojson"

    @property
    def embedding_product_pca_path(self) -> Path:
        return self.derived_dir / "embedding_product_pca.geojson"

    @property
    def embedding_samples_path(self) -> Path:
        return self.derived_dir / "embedding_point_samples.geojson"

    @property
    def analysis_dir(self) -> Path:
        return self.derived_dir / "analysis"

    @property
    def analysis_sample_path(self) -> Path:
        return self.analysis_dir / "analysis_sample.npz"

    @property
    def analysis_meta_path(self) -> Path:
        return self.analysis_dir / "analysis_meta.json"

    @property
    def cluster_model_path(self) -> Path:
        return self.analysis_dir / "cluster_model.npz"

    @property
    def cluster_summaries_path(self) -> Path:
        return self.analysis_dir / "cluster_summaries.json"

    @property
    def cluster_map_path(self) -> Path:
        return self.analysis_dir / "cluster_map.geojson"

    @property
    def unusual_map_path(self) -> Path:
        return self.analysis_dir / "unusual_map.geojson"

    @property
    def nn_index_path(self) -> Path:
        return self.analysis_dir / "nn_index.joblib"


@lru_cache
def get_settings() -> Settings:
    return Settings()


def clear_settings_cache() -> None:
    get_settings.cache_clear()
