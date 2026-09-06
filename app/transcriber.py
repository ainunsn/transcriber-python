import json
import logging
import math
import shutil
import subprocess
import wave
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from threading import BoundedSemaphore

from fastapi import UploadFile
from pydantic import BaseModel, Field, ValidationError

from app.config import Settings

logger = logging.getLogger(__name__)

# whisper.cpp language codes; names and CLI flags are never accepted as input.
LANGUAGES = frozenset(
    "auto en zh de es ru ko fr ja pt tr pl ca nl ar sv it id hi fi vi he uk el ms cs ro da hu "
    "ta no th ur hr bg lt la mi ml cy sk te fa lv bn sr az sl kn et mk br eu is hy ne mn bs "
    "kk sq sw gl mr pa si km sn yo so af oc ka be tg sd gu am yi lo uz fo ht ps tk nn mt sa "
    "lb my bo tl mg as tt haw ln ha ba jw su yue".split()
)


class TranscriptionError(Exception):
    def __init__(self, status_code: int, detail: str):
        self.status_code = status_code
        self.detail = detail
        super().__init__(detail)


class Segment(BaseModel):
    start: float = Field(ge=0, description="Start time in seconds")
    end: float = Field(ge=0, description="End time in seconds")
    text: str


class Transcript(BaseModel):
    text: str
    language: str
    duration: float = Field(ge=0, description="Transcribed audio-track duration in seconds")
    segments: list[Segment]


class Transcriber:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.slots = BoundedSemaphore(settings.max_concurrent_transcriptions)

    def readiness(self) -> dict[str, bool]:
        return {
            "whisper_cli": shutil.which(self.settings.whisper_cli) is not None,
            "ffmpeg": shutil.which(self.settings.ffmpeg_bin) is not None,
            "model": self.settings.whisper_model.is_file()
            and self.settings.whisper_model.stat().st_size > 0,
        }

    def transcribe(
        self, upload: UploadFile, language: str, segment_seconds: int | None = None
    ) -> Transcript:
        if language not in LANGUAGES:
            raise TranscriptionError(422, "Unsupported language; use a Whisper code or 'auto'.")
        if upload.size is not None and upload.size > self.settings.max_upload_bytes:
            raise TranscriptionError(413, "Media upload exceeds the size limit.")
        if upload.size == 0:
            raise TranscriptionError(400, "The uploaded media file is empty.")
        if not all(self.readiness().values()):
            raise TranscriptionError(503, "Transcription is not configured; check GET /health.")
        if not self.slots.acquire(blocking=False):
            raise TranscriptionError(503, "Transcription is busy; retry later.")
        try:
            with TemporaryDirectory(prefix="transcriber-") as directory:
                work = Path(directory)
                source = work / "upload"
                self._save_upload(upload, source)
                audio = work / "audio.wav"
                duration = self._convert(source, audio)
                output = work / "transcript"
                command = [
                    self.settings.whisper_cli,
                    "--model",
                    str(self.settings.whisper_model.resolve()),
                    "--file",
                    str(audio),
                    "--language",
                    language,
                    "--threads",
                    str(self.settings.whisper_threads),
                    "--output-json-full" if segment_seconds is not None else "--output-json",
                    "--output-file",
                    str(output),
                ]
                if not self.settings.whisper_use_gpu:
                    command.append("--no-gpu")
                self._run(
                    command,
                    timeout=self.settings.transcription_timeout_seconds,
                    failure_status=500,
                    failure_message="Audio transcription failed.",
                )
                return self._read_transcript(output.with_suffix(".json"), duration, segment_seconds)
        finally:
            self.slots.release()

    def _save_upload(self, upload: UploadFile, destination: Path) -> None:
        size = 0
        with destination.open("wb") as target:
            while chunk := upload.file.read(1024 * 1024):
                size += len(chunk)
                if size > self.settings.max_upload_bytes:
                    raise TranscriptionError(413, "Media upload exceeds the size limit.")
                target.write(chunk)
        if size == 0:
            raise TranscriptionError(400, "The uploaded media file is empty.")

    def _convert(self, source: Path, destination: Path) -> float:
        # Decode the first audio track from media containers, excluding external playlists.
        self._run(
            [
                self.settings.ffmpeg_bin,
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-protocol_whitelist",
                "file,pipe",
                "-format_whitelist",
                "wav,mp3,flac,ogg,mov,matroska,webm,aac,aiff,avi,mpeg,mpegts,flv,m4v",
                "-i",
                str(source),
                "-map",
                "0:a:0",
                "-vn",
                "-t",
                str(self.settings.max_audio_seconds + 1),
                "-ar",
                "16000",
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                "-y",
                str(destination),
            ],
            timeout=self.settings.conversion_timeout_seconds,
            failure_status=415,
            failure_message="The file has no decodable audio track or is unsupported/corrupt media.",
        )
        try:
            with wave.open(str(destination), "rb") as audio:
                duration = audio.getnframes() / audio.getframerate()
        except (OSError, EOFError, wave.Error) as error:
            raise TranscriptionError(415, "The audio could not be decoded.") from error
        if duration <= 0:
            raise TranscriptionError(400, "The file contains no audio samples.")
        if duration > self.settings.max_audio_seconds:
            raise TranscriptionError(413, "Audio duration exceeds the limit.")
        return duration

    @staticmethod
    def _run(
        command: list[str], *, timeout: int, failure_status: int, failure_message: str
    ) -> None:
        # subprocess.run kills and waits for the process on timeout. Never invoke a shell.
        with TemporaryFile() as diagnostics:
            try:
                result = subprocess.run(
                    command,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=diagnostics,
                    timeout=timeout,
                    check=False,
                )
            except subprocess.TimeoutExpired as error:
                raise TranscriptionError(504, "Audio processing timed out.") from error
            except OSError as error:
                logger.exception("Could not start audio processor")
                raise TranscriptionError(503, "The audio processor is unavailable.") from error
            if result.returncode != 0:
                diagnostics.seek(max(0, diagnostics.tell() - 2000))
                logger.error(
                    "Audio processor exited with code %s: %s",
                    result.returncode,
                    diagnostics.read().decode(errors="replace"),
                )
                raise TranscriptionError(failure_status, failure_message)

    @staticmethod
    def _read_transcript(
        path: Path, duration: float, segment_seconds: int | None = None
    ) -> Transcript:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if segment_seconds is None:
                segments = [
                    Segment(
                        start=entry["offsets"]["from"] / 1000,
                        end=entry["offsets"]["to"] / 1000,
                        text=entry["text"].strip(),
                    )
                    for entry in payload["transcription"]
                ]
            else:
                segments = Transcriber._group_segments(
                    payload["transcription"],
                    duration,
                    segment_seconds,
                    payload["result"]["language"],
                )
            return Transcript(
                text="".join(entry["text"] for entry in payload["transcription"]).strip(),
                language=payload["result"]["language"],
                duration=duration,
                segments=segments,
            )
        except (OSError, ValueError, KeyError, TypeError, AttributeError, ValidationError) as error:
            logger.exception("Invalid whisper.cpp output")
            raise TranscriptionError(
                500, "The transcription engine returned invalid output."
            ) from error

    @staticmethod
    def _group_segments(
        entries: list[dict], duration: float, segment_seconds: int, language: str
    ) -> list[Segment]:
        # Full JSON supplies token timestamps without splitting the audio or losing context.
        # Join subword tokens before assigning words to fixed windows by their start time.
        words: list[tuple[float, str]] = []
        last_time = 0.0
        unspaced_language = language in {"zh", "yue", "ja", "th", "lo", "my", "km"}
        for entry in entries:
            cursor = 0
            for token in entry["tokens"]:
                piece = token["text"]
                # Native output also includes control tokens, absent from the transcript text.
                if not piece or not entry["text"].startswith(piece, cursor):
                    continue
                cursor += len(piece)
                timestamp = token.get("offsets", entry["offsets"])["from"] / 1000
                if not math.isfinite(timestamp):
                    raise ValueError("Non-finite token timestamp")
                last_time = min(duration, max(last_time, timestamp))
                new_word = piece[0].isspace() or (
                    unspaced_language and any(character.isalnum() for character in piece)
                )
                if words and not new_word:
                    start, text = words[-1]
                    words[-1] = (start, text + piece)
                else:
                    words.append((last_time, piece))
            if cursor != len(entry["text"]):
                raise ValueError("Token text does not match the transcript")

        buckets: dict[int, list[str]] = {}
        last_bucket = max(0, math.ceil(duration / segment_seconds) - 1)
        for start, text in words:
            index = min(int(start // segment_seconds), last_bucket)
            buckets.setdefault(index, []).append(text)
        return [
            Segment(
                start=index * segment_seconds,
                end=min((index + 1) * segment_seconds, duration),
                text="".join(pieces).strip(),
            )
            for index, pieces in buckets.items()
            if "".join(pieces).strip()
        ]
