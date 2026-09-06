from pathlib import Path

from pydantic import PositiveInt
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    whisper_cli: str = str(ROOT / ".runtime/whisper.cpp/build/bin/whisper-cli")
    whisper_model: Path = ROOT / "models/ggml-base.bin"
    ffmpeg_bin: str = "ffmpeg"
    whisper_threads: PositiveInt = 4
    whisper_use_gpu: bool = True
    max_upload_bytes: PositiveInt = 50 * 1024 * 1024
    max_audio_seconds: PositiveInt = 1800
    conversion_timeout_seconds: PositiveInt = 60
    transcription_timeout_seconds: PositiveInt = 600
    max_concurrent_transcriptions: PositiveInt = 1
    video_ffmpeg_bin: str | None = None
    max_video_upload_bytes: PositiveInt = 500 * 1024 * 1024
    max_srt_upload_bytes: PositiveInt = 2 * 1024 * 1024
    max_video_output_bytes: PositiveInt = 1024 * 1024 * 1024
    video_timeout_seconds: PositiveInt = 600
    video_threads: PositiveInt = 4
    max_concurrent_video_jobs: PositiveInt = 1
