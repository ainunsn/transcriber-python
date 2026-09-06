import logging
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from threading import BoundedSemaphore

import anyio
import imageio_ffmpeg
import srt
from fastapi import UploadFile
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool
from starlette.types import Receive, Scope, Send

from app.config import Settings

logger = logging.getLogger(__name__)


class VideoError(Exception):
    def __init__(self, status_code: int, detail: str):
        self.status_code = status_code
        self.detail = detail
        super().__init__(detail)


@dataclass
class RenderedVideo:
    path: Path
    directory: TemporaryDirectory


class VideoDownloadResponse(FileResponse):
    def __init__(self, result: RenderedVideo):
        super().__init__(result.path, media_type="video/mp4", filename="subtitled.mp4")
        self.directory = result.directory

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            # Background tasks alone do not run on every failed or interrupted download.
            with anyio.CancelScope(shield=True):
                await run_in_threadpool(self.directory.cleanup)


class VideoCombiner:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.slots = BoundedSemaphore(settings.max_concurrent_video_jobs)

    def combine(self, video: UploadFile, subtitles: UploadFile) -> RenderedVideo:
        self._check_size(video, self.settings.max_video_upload_bytes, "Video")
        self._check_size(subtitles, self.settings.max_srt_upload_bytes, "SRT")
        if not self.slots.acquire(blocking=False):
            raise VideoError(503, "Video processing is busy; retry later.")
        directory = None
        try:
            directory = TemporaryDirectory(prefix="subtitled-video-")
            work = Path(directory.name)
            # Client filenames never become filesystem paths or filter expressions.
            self._save(video, work / "video", self.settings.max_video_upload_bytes, "Video")
            subtitle_path = work / "subtitles.srt"
            self._save(subtitles, subtitle_path, self.settings.max_srt_upload_bytes, "SRT")
            self._validate_srt(subtitle_path)
            try:
                binary = self.settings.video_ffmpeg_bin or imageio_ffmpeg.get_ffmpeg_exe()
            except RuntimeError as error:
                raise VideoError(503, "FFmpeg for video processing is unavailable.") from error
            executable = shutil.which(binary)
            if executable is None:
                raise VideoError(503, "FFmpeg for video processing is unavailable.")
            output = work / "subtitled.mp4"
            self._render(str(Path(executable).resolve()), work, output)
            if not output.is_file() or output.stat().st_size == 0:
                raise VideoError(500, "Video processing produced no output.")
            if output.stat().st_size >= self.settings.max_video_output_bytes:
                raise VideoError(413, "The rendered video exceeds the output size limit.")
            return RenderedVideo(output, directory)
        except BaseException:
            if directory is not None:
                directory.cleanup()
            raise
        finally:
            self.slots.release()

    @staticmethod
    def _check_size(upload: UploadFile, limit: int, label: str) -> None:
        if upload.size == 0:
            raise VideoError(400, f"The uploaded {label} file is empty.")
        if upload.size is not None and upload.size > limit:
            raise VideoError(413, f"{label} upload exceeds the size limit.")

    @staticmethod
    def _save(upload: UploadFile, destination: Path, limit: int, label: str) -> None:
        size = 0
        with destination.open("wb") as target:
            while chunk := upload.file.read(1024 * 1024):
                size += len(chunk)
                if size > limit:
                    raise VideoError(413, f"{label} upload exceeds the size limit.")
                target.write(chunk)
        if size == 0:
            raise VideoError(400, f"The uploaded {label} file is empty.")

    @staticmethod
    def _validate_srt(path: Path) -> None:
        try:
            text = path.read_text(encoding="utf-8-sig")
            cues = list(srt.parse(text))
            if not cues or any(
                cue.start.total_seconds() < 0 or cue.end <= cue.start or not cue.content.strip()
                for cue in cues
            ):
                raise ValueError("Empty subtitles or invalid cue timing")
            path.write_text(srt.compose(cues), encoding="utf-8")
        except (UnicodeError, ValueError, srt.SRTParseError) as error:
            raise VideoError(
                415, "Upload a valid UTF-8 SRT file with nonempty, timed cues."
            ) from error

    def _render(self, binary: str, work: Path, output: Path) -> None:
        command = [
            binary,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-protocol_whitelist",
            "file,pipe",
            "-format_whitelist",
            "mov,matroska,webm,avi,mpeg,mpegts,flv,ogg,m4v",
            "-i",
            "video",
            "-map",
            "0:v:0",
            "-map",
            "0:a:0?",
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2,subtitles=filename=subtitles.srt:charenc=UTF-8",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-threads",
            str(self.settings.video_threads),
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            "-fs",
            str(self.settings.max_video_output_bytes),
            "-y",
            str(output),
        ]
        with TemporaryFile() as diagnostics:
            try:
                result = subprocess.run(
                    command,
                    cwd=work,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=diagnostics,
                    check=False,
                    timeout=self.settings.video_timeout_seconds,
                )
            except subprocess.TimeoutExpired as error:
                raise VideoError(504, "Video processing timed out.") from error
            except OSError as error:
                logger.exception("Could not start the video processor")
                raise VideoError(503, "The video processor is unavailable.") from error
            if result.returncode:
                diagnostics.seek(max(0, diagnostics.tell() - 4000))
                message = diagnostics.read().decode(errors="replace")
                logger.error("Video processor exited with code %s: %s", result.returncode, message)
                if "No such filter" in message or "Unknown encoder" in message:
                    raise VideoError(
                        503, "VIDEO_FFMPEG_BIN must support subtitles (libass) and libx264."
                    )
                raise VideoError(
                    415, "The video could not be decoded or rendered with these subtitles."
                )
