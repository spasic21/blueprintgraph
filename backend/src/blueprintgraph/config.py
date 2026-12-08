from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="BPG_", env_file=".env")

    canonical_dpi: float = 300.0
    min_wall_thickness_mm: float = 50.0
    max_wall_thickness_mm: float = 500.0
    min_room_area_m2: float = 1.0
    min_door_width_mm: float = 600.0

    default_floor_height_mm: float = 2700.0
    default_door_height_mm: float = 2100.0

    review_confidence_threshold: float = 0.7


settings = Settings()
