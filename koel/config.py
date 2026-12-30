from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="KOEL_", env_file=".env", extra="ignore")

    models_dir: str = str(Path.home() / ".koel" / "models")
    jobs_dir: str = str(Path.home() / ".koel" / "jobs")
    host: str = "0.0.0.0"
    port: int = 8880
    default_output_format: str = "wav"
    default_pause_ms: int = 500
    # Comma-separated list of model names to load at startup, e.g. "piper,veena"
    preload_models: str = ""
    # Seconds of inactivity before a model is automatically unloaded (0 = disabled)
    model_idle_timeout_s: int = 300
    # Python executable for the indic-parler sidecar venv (see scripts/setup_parler_venv.sh)
    parler_python: str = str(Path.home() / ".koel" / "parler_venv" / "bin" / "python")
    # Python executable for the chatterbox sidecar venv (see scripts/setup_chatterbox_venv.sh)
    chatterbox_python: str = str(Path.home() / ".koel" / "chatterbox_venv" / "bin" / "python")
    # Directory holding the prebuilt audio.cpp server used by drama3 (see scripts/setup_drama3.sh)
    audiocpp_dir: str = str(Path.home() / ".koel" / "audiocpp")

    def preload_model_list(self) -> list[str]:
        return [m.strip() for m in self.preload_models.split(",") if m.strip()]

    def model_dir(self, model_name: str) -> str:
        return str(Path(self.models_dir) / model_name)


settings = Settings()
