# Audio transcriber

A FastAPI service that transcribes audio and video with local **whisper.cpp**, returns JSON or SRT subtitles, and burns uploaded SRT captions into video. No API key or external transcription service is needed.

## Setup

Requires Python 3.11+, [uv](https://docs.astral.sh/uv/), Git, curl, FFmpeg, and a C++ compiler (on macOS, Xcode Command Line Tools). CMake is used if installed; otherwise the setup script runs it through uv.

```sh
brew install uv ffmpeg # macOS, if needed
uv sync
bash scripts/setup-whisper.sh
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
```

The setup script builds whisper.cpp at release `b4938` and downloads the multilingual `base` model (about 148 MB). Downloads/builds stay in `.runtime/` and `models/`. Repeat runs reuse them. For a smaller model, run `bash scripts/setup-whisper.sh tiny`, then set `WHISPER_MODEL=models/ggml-tiny.bin` when starting the app.

Open [interactive API docs](http://127.0.0.1:8000/docs) to upload a file, or use curl:

```sh
curl --fail-with-body http://127.0.0.1:8000/transcribe \
  -F 'file=@/path/to/recording.m4a' \
  -F 'language=auto'
```

`file` is required and accepts either an audio or video upload. `language` defaults to `auto`; use a Whisper language code such as `en` or `id` to specify it. The response keeps the original language; it does not translate. English-only `.en` models should be used with English audio.

For video, use the same `file` field:

```sh
curl --fail-with-body http://127.0.0.1:8000/transcribe \
  -F 'file=@/path/to/video.mp4'
```

The **full recording** is transcribed. By default, Whisper's original segments and timestamps are returned. Omit the optional multipart field `segment_seconds` to preserve those native boundaries in both JSON and SRT responses.

To request fixed intervals, add `-F 'segment_seconds=5'` to the request. The field accepts whole seconds from 1 to 1800; invalid values return 422. For example, `segment_seconds=5` groups text into `0–5`, `5–10`, `10–15`, … second intervals. The final interval is shortened to the recording duration, and intervals with no transcribed text are omitted.

When a segment length is supplied, Whisper processes the full audio once and provides token timestamps to assign words to intervals by their start time, keeping subword pieces and punctuation together. A word crossing a boundary stays in the interval where it started. For languages without spaces, token units are used. These are fixed display intervals based on estimated speech timing.

Example response with `segment_seconds=5` (timestamps and full recording duration are in seconds):

```json
{
  "text": "Hello world. Another sentence. Goodbye.",
  "language": "en",
  "duration": 12.5,
  "segments": [
    {"start": 0.0, "end": 5.0, "text": "Hello world."},
    {"start": 5.0, "end": 10.0, "text": "Another sentence."},
    {"start": 10.0, "end": 12.5, "text": "Goodbye."}
  ]
}
```

Audio formats include WAV, MP3, FLAC, OGG/Opus, M4A, AAC, and AIFF. Video containers include MP4, MOV, MKV, WebM, AVI, MPEG, MPEG-TS, and FLV. FFmpeg extracts the first audio track into 16 kHz, mono, 16-bit PCM WAV; video frames are ignored. Actual file contents are decoded; filename extensions and MIME types are not trusted. Videos without a decodable audio track return 415. The response duration is the extracted audio-track duration. Uploads and generated files are removed after processing, including failures. Each request loads the model in a separate CLI process.

## SRT download

`POST /transcribe/srt` accepts the same audio or video `file` upload, optional `language` (default `auto`), and optional `segment_seconds`. Without `segment_seconds`, subtitle cues preserve Whisper's original timing. Supply it for fixed intervals, as in the five-second example below. The endpoint transcribes the full audio track and returns a UTF-8 file named `transcript.srt` with content type `application/x-subrip` and an attachment download header.

```sh
curl --fail http://127.0.0.1:8000/transcribe/srt \
  -F 'file=@/path/to/recording.m4a' \
  -F 'language=auto' \
  -F 'segment_seconds=5' \
  --output transcript.srt
```

Each segment becomes a numbered subtitle cue with `HH:MM:SS,mmm` timestamps:

```srt
1
00:00:00,000 --> 00:00:05,000
Hello world.

2
00:00:05,000 --> 00:00:10,000
Another sentence.

3
00:00:10,000 --> 00:00:12,500
Goodbye.
```

Errors use the same JSON responses as `/transcribe`. If no text is recognized, the download is an empty SRT file.

## Combine video and subtitles

`POST /video/subtitles` accepts two required multipart uploads:

| Field | Contents |
| --- | --- |
| `video` | Video file such as MP4, MOV, WebM, AVI, MPEG, or FLV |
| `srt` | Valid UTF-8 SRT file with at least one nonempty cue |

```sh
curl --fail http://127.0.0.1:8000/video/subtitles \
  -F 'video=@/path/to/video.mp4' \
  -F 'srt=@/path/to/transcript.srt' \
  --output subtitled.mp4
```

The response is a downloadable `subtitled.mp4` (`video/mp4`). Captions are permanently rendered into the picture using the SRT timestamps, so they are visible without a player subtitle setting. The full video is encoded as H.264; its first audio track, when present, is retained and encoded as AAC. Videos without audio are supported. The subtitle end time does not shorten the video. Odd frame dimensions are padded by at most one pixel for H.264 compatibility.

This endpoint uses the project-local FFmpeg executable supplied by `imageio-ffmpeg`, installed by `uv sync`. It includes the subtitle renderer on the verified macOS build. You can set `VIDEO_FFMPEG_BIN` to another FFmpeg executable with `libass` subtitle rendering and the `libx264` encoder. On macOS, [Homebrew's ffmpeg-full](https://formulae.brew.sh/formula/ffmpeg-full) provides subtitle rendering support; the regular FFmpeg package may omit it. The endpoint works independently of Whisper and its model.

Video uploads default to 500 MiB, SRT uploads to 2 MiB, and output video to 1 GiB. UTF-8 with a BOM and Windows line endings are accepted. Empty files return 400, oversized uploads/output return 413, invalid video/SRT return 415, missing fields return 422, missing encoding support or a busy processor return 503, and a processing timeout returns 504. Errors are JSON. Temporary files are removed on failure and after the download completes, including interrupted downloads.

`GET /health` returns 200 when the executable, FFmpeg, and a nonempty model file exist; otherwise it returns 503 with individual checks. This is a dependency check, not an inference test.

## Configuration

Copy `.env.example` to `.env` or set environment variables. Start the server from the project directory when configuring relative paths.

| Variable | Default | Purpose |
| --- | --- | --- |
| `WHISPER_CLI` | `.runtime/whisper.cpp/build/bin/whisper-cli` | CLI executable path or command |
| `WHISPER_MODEL` | `models/ggml-base.bin` | Local GGML model |
| `FFMPEG_BIN` | `ffmpeg` | FFmpeg executable |
| `WHISPER_THREADS` | `4` | Threads per inference |
| `WHISPER_USE_GPU` | `true` | Set false to pass `--no-gpu` |
| `MAX_UPLOAD_BYTES` | `52428800` | 50 MiB per audio/video upload to either transcription endpoint |
| `MAX_AUDIO_SECONDS` | `1800` | Maximum upload duration; longer recordings are rejected in full |
| `CONVERSION_TIMEOUT_SECONDS` | `60` | FFmpeg timeout |
| `TRANSCRIPTION_TIMEOUT_SECONDS` | `600` | Whisper timeout |
| `MAX_CONCURRENT_TRANSCRIPTIONS` | `1` | Simultaneous jobs per server worker |
| `VIDEO_FFMPEG_BIN` | Bundled FFmpeg | Optional video encoder override; requires libass and libx264 |
| `MAX_VIDEO_UPLOAD_BYTES` | `524288000` | 500 MiB per video upload to `/video/subtitles` |
| `MAX_SRT_UPLOAD_BYTES` | `2097152` | 2 MiB per subtitle upload |
| `MAX_VIDEO_OUTPUT_BYTES` | `1073741824` | 1 GiB per rendered video |
| `VIDEO_TIMEOUT_SECONDS` | `600` | Video encoding timeout |
| `VIDEO_THREADS` | `4` | Video encoder threads |
| `MAX_CONCURRENT_VIDEO_JOBS` | `1` | Simultaneous video renders per server worker |

Errors are JSON `{"detail": "..."}`: 400 empty media/audio track, 413 upload size/duration limit, 415 unsupported/corrupt media or no decodable audio track, 422 missing file/invalid language or segment length, 500 inference/output failure, 503 missing dependencies/busy, and 504 timeout. Busy requests return `Retry-After: 5`. Processing does not block the event loop, and requests beyond the concurrency limit are rejected without queuing.

The file-size check runs after multipart parsing, which can spool uploads to disk. When exposing the service, enforce a total request-body limit at your reverse proxy (allow a little overhead above the file limit). This service has no authentication and binds to localhost in the example. Set a proxy timeout sufficient for conversion plus inference. Multiple Uvicorn workers each have their own concurrency allowance.

## Verification

```sh
uv sync --group dev
uv run pytest
uv run ruff check .
uv run ruff format --check .

# After setup: actual transcription and subtitle rendering (with and without audio)
uv run pytest -m integration
```

Implementation references: [whisper.cpp CLI options](https://github.com/ggml-org/whisper.cpp/blob/b4938/examples/cli/README.md) and [upstream quick start](https://github.com/ggml-org/whisper.cpp/tree/b4938#quick-start).
