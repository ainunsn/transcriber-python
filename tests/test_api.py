import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest

from app.main import create_app
from app.transcriber import Transcriber, TranscriptionError


def upload(client, content=b"audio", **kwargs):
    return client.post("/transcribe", files={"file": ("recording.mp3", content)}, **kwargs)


def test_upload_returns_transcript_and_cleans_files(client, settings, tmp_path):
    response = client.post(
        "/transcribe",
        files={"file": ("../../untrusted;$(command).mp3", b"audio", "application/octet-stream")},
    )
    assert response.status_code == 200
    assert response.json() == {
        "text": "Hello world.",
        "language": "en",
        "duration": 2.0,
        "segments": [
            {"start": 0.0, "end": 0.75, "text": "Hello"},
            {"start": 1.25, "end": 2.0, "text": "world."},
        ],
    }
    command = json.loads((tmp_path / "command.json").read_text())
    assert command[command.index("--model") + 1] == str(settings.whisper_model)
    assert command[command.index("--language") + 1] == "auto"
    assert "--no-gpu" in command
    assert "--output-json" in command
    assert "--output-json-full" not in command
    audio_path = Path(command[command.index("--file") + 1])
    assert audio_path.name == "audio.wav"
    assert not audio_path.parent.exists()


def test_explicit_language(client):
    response = upload(client, data={"language": "id"})
    assert response.status_code == 200
    assert response.json()["language"] == "id"


@pytest.mark.parametrize("language", ["zz", "--help", "en;echo injected"])
def test_invalid_language(client, language, tmp_path):
    assert upload(client, data={"language": language}).status_code == 422
    assert not (tmp_path / "command.json").exists()


def test_missing_file(client):
    assert client.post("/transcribe").status_code == 422


@pytest.mark.parametrize(
    ("content", "status"),
    [(b"", 400), (b"x" * 1025, 413), (b"corrupt", 415), (b"long", 200), (b"no-samples", 400)],
)
def test_audio_upload_limits_and_validation(client, content, status, tmp_path):
    response = upload(client, content)
    assert response.status_code == status
    if status == 200:
        assert response.json()["duration"] == 12.0
        assert response.json()["text"] == "First. Second. Last."
        assert response.json()["segments"] == [
            {"start": 0, "end": 1, "text": "First."},
            {"start": 5, "end": 6, "text": "Second."},
            {"start": 10, "end": 12, "text": "Last."},
        ]
    else:
        assert not (tmp_path / "command.json").exists()
    assert "internal diagnostic" not in response.text


def test_exact_upload_limit_is_accepted(client):
    assert upload(client, b"x" * 1024).status_code == 200


@pytest.mark.parametrize("seconds", [1, 5])
def test_custom_segment_seconds(client, tmp_path, seconds):
    response = upload(client, data={"segment_seconds": str(seconds)})
    assert response.status_code == 200
    assert response.json()["duration"] == 2.0
    assert response.json()["text"] == "Hello world."
    if seconds == 1:
        assert response.json()["segments"] == [
            {"start": 0, "end": 1, "text": "Hello"},
            {"start": 1, "end": 2, "text": "world."},
        ]
    else:
        assert response.json()["segments"] == [{"start": 0, "end": 2, "text": "Hello world."}]
    assert "--output-json-full" in json.loads((tmp_path / "command.json").read_text())


@pytest.mark.parametrize("seconds", ["0", "-1", "1.5", "1801", "nan", "inf", "abc"])
def test_invalid_segment_seconds(client, tmp_path, seconds):
    response = upload(client, data={"segment_seconds": seconds})
    assert response.status_code == 422
    assert not (tmp_path / "command.json").exists()


def test_audio_duration_limit_rejects_without_truncating(client, settings, tmp_path):
    settings.max_audio_seconds = 10
    assert upload(client, b"long").status_code == 413
    assert not (tmp_path / "command.json").exists()


@pytest.mark.parametrize("mode", ["failure", "missing", "malformed", "wrong-schema"])
def test_engine_errors_cleanup_and_release_capacity(client, tmp_path, mode):
    (tmp_path / "mode").write_text(mode)
    response = upload(client)
    assert response.status_code == 500
    assert "private model path" not in response.text
    command = json.loads((tmp_path / "command.json").read_text())
    assert not Path(command[command.index("--file") + 1]).parent.exists()
    (tmp_path / "mode").write_text("success")
    assert upload(client).status_code == 200


def test_silent_output_is_valid(client, tmp_path):
    (tmp_path / "mode").write_text("silence")
    response = upload(client)
    assert response.status_code == 200
    assert response.json()["text"] == ""
    assert response.json()["segments"] == []


def test_health_and_missing_dependencies(client, settings):
    assert client.get("/health").json() == {
        "status": "ready",
        "checks": {"whisper_cli": True, "ffmpeg": True, "model": True},
    }
    settings.whisper_model.unlink()
    assert client.get("/health").status_code == 503
    assert client.get("/health").json()["checks"]["model"] is False
    assert upload(client).status_code == 503


def test_missing_executable(client, settings):
    Path(settings.whisper_cli).unlink()
    assert client.get("/health").status_code == 503
    assert upload(client).status_code == 503


def test_concurrent_request_is_rejected_and_health_stays_responsive(client, monkeypatch):
    transcriber = client.app.state.transcriber
    entered = Event()
    release = Event()
    original = transcriber._run

    def blocking_run(command, **kwargs):
        if "--output-json" in command or "--output-json-full" in command:
            entered.set()
            assert release.wait(10)
        return original(command, **kwargs)

    monkeypatch.setattr(transcriber, "_run", blocking_run)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(upload, client)
        try:
            assert entered.wait(10)
            assert client.get("/health").status_code == 200
            second = client.post("/transcribe/srt", files={"file": ("second.mp3", b"audio")})
            assert second.status_code == 503
            assert second.headers["retry-after"] == "5"
        finally:
            release.set()
        assert first.result().status_code == 200
    assert upload(client).status_code == 200


def test_timeout_maps_to_504_and_releases_capacity(client, monkeypatch):
    transcriber = client.app.state.transcriber
    original = transcriber._run

    def timeout(*args, **kwargs):
        raise TranscriptionError(504, "Audio processing timed out.")

    monkeypatch.setattr(transcriber, "_run", timeout)
    assert upload(client).status_code == 504
    monkeypatch.setattr(transcriber, "_run", original)
    assert upload(client).status_code == 200


def test_real_subprocess_timeout_kills_process(tmp_path):
    marker = tmp_path / "finished"
    with pytest.raises(TranscriptionError) as failure:
        Transcriber._run(
            [
                sys.executable,
                "-c",
                "import time,pathlib,sys; time.sleep(30); pathlib.Path(sys.argv[1]).touch()",
                str(marker),
            ],
            timeout=1,
            failure_status=500,
            failure_message="Failed",
        )
    assert failure.value.status_code == 504
    assert not marker.exists()


def test_unicode_transcript_preserves_spacing(tmp_path):
    output = tmp_path / "transcript.json"
    output.write_text(
        json.dumps(
            {
                "result": {"language": "zh"},
                "transcription": [
                    {
                        "text": "你好世界",
                        "offsets": {"from": 0, "to": 2000},
                        "tokens": [
                            {"text": "你好", "offsets": {"from": 0, "to": 1000}},
                            {"text": "世界", "offsets": {"from": 1000, "to": 2000}},
                        ],
                    },
                ],
            }
        )
    )
    transcript = Transcriber._read_transcript(output, 2, segment_seconds=1)
    assert transcript.text == "你好世界"
    assert [segment.text for segment in transcript.segments] == ["你好", "世界"]


def test_segment_boundaries_keep_subwords_and_punctuation_together():
    entries = [
        {
            "text": " Hello transcription! Next. End.",
            "offsets": {"from": 0, "to": 12000},
            "tokens": [
                {"text": "[_BEG_]"},
                {"text": " Hello", "offsets": {"from": 0, "to": 1000}},
                {"text": " trans", "offsets": {"from": 4900, "to": 5100}},
                {"text": "cription", "offsets": {"from": 5100, "to": 5500}},
                {"text": "!", "offsets": {"from": 5500, "to": 5500}},
                {"text": " Next.", "offsets": {"from": 5500, "to": 6000}},
                {"text": " End.", "offsets": {"from": 10000, "to": 12000}},
                {"text": "[_EOT_]"},
            ],
        }
    ]
    segments = Transcriber._group_segments(entries, 12, 5, "en")
    assert [segment.model_dump() for segment in segments] == [
        {"start": 0, "end": 5, "text": "Hello transcription!"},
        {"start": 5, "end": 10, "text": "Next."},
        {"start": 10, "end": 12, "text": "End."},
    ]


def test_segments_skip_silent_windows_and_clamp_timestamps():
    entries = [
        {
            "text": " Hello end.",
            "offsets": {"from": 0, "to": 30000},
            "tokens": [
                {"text": " Hello", "offsets": {"from": -100, "to": 1000}},
                {"text": " end.", "offsets": {"from": 30000, "to": 30000}},
            ],
        }
    ]
    segments = Transcriber._group_segments(entries, 12, 5, "en")
    assert [(segment.start, segment.end) for segment in segments] == [(0, 5), (10, 12)]


def test_incomplete_tokens_are_reported_as_engine_failure(tmp_path):
    output = tmp_path / "transcript.json"
    output.write_text(
        json.dumps(
            {
                "result": {"language": "en"},
                "transcription": [{"text": "Missing", "tokens": []}],
            }
        )
    )
    with pytest.raises(TranscriptionError) as failure:
        Transcriber._read_transcript(output, 10, segment_seconds=5)
    assert failure.value.status_code == 500


def test_openapi_describes_multipart_upload(settings):
    schema = create_app(settings).openapi()
    operation = schema["paths"]["/transcribe"]["post"]
    assert "multipart/form-data" in operation["requestBody"]["content"]
