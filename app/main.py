from typing import Annotated

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse, Response

from app.config import Settings
from app.subtitles import to_srt
from app.transcriber import Transcriber, Transcript, TranscriptionError
from app.video import VideoCombiner, VideoDownloadResponse, VideoError


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    transcriber = Transcriber(settings)
    video_combiner = VideoCombiner(settings)
    api = FastAPI(title="Audio Transcriber", version="0.1.0")
    api.state.transcriber = transcriber
    api.state.video_combiner = video_combiner
    error_responses = {
        400: {"description": "Empty media upload or audio track"},
        413: {"description": "Upload exceeds the configured size or duration limit"},
        415: {"description": "Unsupported or corrupt media, or no decodable audio track"},
        500: {"description": "Transcription failed"},
        503: {"description": "Engine unavailable or busy"},
        504: {"description": "Processing timed out"},
    }

    @api.get("/health", summary="Check transcription dependencies")
    def health() -> JSONResponse:
        checks = transcriber.readiness()
        ready = all(checks.values())
        return JSONResponse(
            status_code=200 if ready else 503,
            content={"status": "ready" if ready else "unavailable", "checks": checks},
        )

    @api.post(
        "/transcribe",
        response_model=Transcript,
        summary="Upload audio or video and transcribe it with whisper.cpp",
        description=(
            "Transcribes the first audio track. Uses native segments unless segment_seconds is set."
        ),
        responses=error_responses,
    )
    def transcribe(
        file: Annotated[
            UploadFile, File(description="Audio or video file, e.g. WAV, MP3, MP4, MOV, WebM, or AVI")
        ],
        language: Annotated[str, Form(description="Whisper language code or 'auto'")] = "auto",
        segment_seconds: Annotated[
            int | None,
            Form(
                ge=1, le=1800, description="Optional fixed segment length; omit for native segments"
            ),
        ] = None,
    ) -> Transcript:
        # A synchronous endpoint runs blocking conversion/inference in FastAPI's thread pool.
        try:
            return transcriber.transcribe(file, language, segment_seconds)
        except TranscriptionError as error:
            headers = {"Retry-After": "5"} if error.status_code == 503 else None
            raise HTTPException(error.status_code, error.detail, headers=headers) from error
        finally:
            file.file.close()

    @api.post(
        "/transcribe/srt",
        response_class=Response,
        summary="Upload audio or video and download its transcription as an SRT file",
        description="Transcribes the first audio track with the same language and segment parameters.",
        responses={
            **error_responses,
            200: {
                "description": "UTF-8 SubRip subtitle file",
                "content": {
                    "application/x-subrip": {"schema": {"type": "string", "format": "binary"}}
                },
            },
        },
    )
    def transcribe_srt(transcript: Annotated[Transcript, Depends(transcribe)]) -> Response:
        return Response(
            content=to_srt(transcript),
            media_type="application/x-subrip; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="transcript.srt"'},
        )

    @api.post(
        "/video/subtitles",
        response_class=Response,
        summary="Upload a video and SRT file to download a video with burned-in subtitles",
        responses={
            200: {
                "description": "MP4 with visible subtitles and the first audio track retained",
                "content": {"video/mp4": {"schema": {"type": "string", "format": "binary"}}},
            },
            400: {"description": "Empty upload"},
            413: {"description": "Upload or output size limit exceeded"},
            415: {"description": "Invalid video or SRT"},
            500: {"description": "Video processing failed"},
            503: {"description": "Video processor unavailable or busy"},
            504: {"description": "Video processing timed out"},
        },
    )
    def combine_video_subtitles(
        video: Annotated[UploadFile, File(description="Video file, e.g. MP4, MOV, or WebM")],
        srt: Annotated[UploadFile, File(description="UTF-8 .srt subtitle file")],
    ) -> Response:
        try:
            return VideoDownloadResponse(video_combiner.combine(video, srt))
        except VideoError as error:
            headers = {"Retry-After": "5"} if error.status_code == 503 else None
            raise HTTPException(error.status_code, error.detail, headers=headers) from error
        finally:
            video.file.close()
            srt.file.close()

    return api


app = create_app()
