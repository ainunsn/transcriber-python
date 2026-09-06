import json
from pathlib import Path

import pytest

from app.subtitles import to_srt
from app.transcriber import Segment, Transcript


def test_srt_download_uses_full_recording_and_default_segments(client, tmp_path):
    response = client.post("/transcribe/srt", files={"file": ("recording.mp3", b"long")})
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/x-subrip; charset=utf-8"
    assert response.headers["content-disposition"] == 'attachment; filename="transcript.srt"'
    assert response.text == (
        "1\n00:00:00,000 --> 00:00:01,000\nFirst.\n\n"
        "2\n00:00:05,000 --> 00:00:06,000\nSecond.\n\n"
        "3\n00:00:10,000 --> 00:00:12,000\nLast.\n\n"
    )
    command = json.loads((tmp_path / "command.json").read_text())
    assert not Path(command[command.index("--file") + 1]).parent.exists()


def test_srt_accepts_language_and_custom_segment_length(client, tmp_path):
    response = client.post(
        "/transcribe/srt",
        files={"file": ("recording.mp3", b"audio")},
        data={"language": "id", "segment_seconds": "1"},
    )
    assert response.status_code == 200
    assert response.text == (
        "1\n00:00:00,000 --> 00:00:01,000\nHello\n\n2\n00:00:01,000 --> 00:00:02,000\nworld.\n\n"
    )
    command = json.loads((tmp_path / "command.json").read_text())
    assert command[command.index("--language") + 1] == "id"


@pytest.mark.parametrize(
    ("content", "data", "status"),
    [(b"", {}, 400), (b"corrupt", {}, 415), (b"audio", {"segment_seconds": "0"}, 422)],
)
def test_srt_errors_remain_json(client, content, data, status):
    response = client.post(
        "/transcribe/srt",
        files={"file": ("recording.mp3", content)},
        data=data,
    )
    assert response.status_code == status
    assert response.headers["content-type"] == "application/json"
    assert "detail" in response.json()
    assert "content-disposition" not in response.headers


def test_srt_requires_an_upload(client):
    assert client.post("/transcribe/srt").status_code == 422


def test_srt_engine_failure_remains_json(client, tmp_path):
    (tmp_path / "mode").write_text("failure")
    response = client.post("/transcribe/srt", files={"file": ("recording.wav", b"audio")})
    assert response.status_code == 500
    assert response.json() == {"detail": "Audio transcription failed."}
    assert "content-disposition" not in response.headers


def test_srt_silence_download_is_empty(client, tmp_path):
    (tmp_path / "mode").write_text("silence")
    response = client.post("/transcribe/srt", files={"file": ("silence.wav", b"audio")})
    assert response.status_code == 200
    assert response.content == b""


def test_srt_formats_milliseconds_unicode_and_cue_boundaries():
    transcript = Transcript(
        text="你好世界 Bonjour",
        language="zh",
        duration=3600.125,
        segments=[
            Segment(start=59.9996, end=65.125, text=" 你好世界\r\n\r\n字幕 "),
            Segment(start=70, end=75, text="  "),
            Segment(start=3599.5, end=3600.125, text="Bonjour"),
        ],
    )
    assert to_srt(transcript) == (
        "1\n00:01:00,000 --> 00:01:05,125\n你好世界 字幕\n\n"
        "2\n00:59:59,500 --> 01:00:00,125\nBonjour\n\n"
    )


def test_srt_openapi_describes_upload_and_file_response(client):
    operation = client.get("/openapi.json").json()["paths"]["/transcribe/srt"]["post"]
    assert "multipart/form-data" in operation["requestBody"]["content"]
    assert operation["responses"]["200"]["content"] == {
        "application/x-subrip": {"schema": {"type": "string", "format": "binary"}},
    }
