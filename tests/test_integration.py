import subprocess
import wave

import pytest
import srt
from fastapi.testclient import TestClient

from app.config import ROOT, Settings
from app.main import create_app


@pytest.mark.integration
@pytest.mark.parametrize(("extension", "segment_seconds"), [("wav", None), ("wav", 5), ("m4a", 3)])
def test_real_whisper_transcription(tmp_path, extension, segment_seconds):
    settings = Settings()
    sample = ROOT / ".runtime/whisper.cpp/samples/jfk.wav"
    assert sample.is_file(), "Run bash scripts/setup-whisper.sh first."
    with wave.open(str(sample), "rb") as audio:
        assert audio.getnframes() / audio.getframerate() > 5
    if extension == "m4a":
        compressed = tmp_path / "speech.m4a"
        subprocess.run(
            [
                settings.ffmpeg_bin,
                "-nostdin",
                "-loglevel",
                "error",
                "-i",
                str(sample),
                "-c:a",
                "aac",
                str(compressed),
            ],
            check=True,
            timeout=30,
        )
        sample = compressed
    with TestClient(create_app(settings)) as client, sample.open("rb") as audio:
        response = client.post(
            "/transcribe",
            files={"file": (sample.name, audio)},
            data={} if segment_seconds is None else {"segment_seconds": str(segment_seconds)},
        )
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["language"] == "en"
    assert "my fellow americans" in result["text"].lower()
    assert "what you can do for your country" in result["text"].lower()
    assert result["duration"] > 10
    assert " ".join(segment["text"] for segment in result["segments"]) == result["text"]
    if segment_seconds is None:
        assert any(segment["end"] - segment["start"] > 5 for segment in result["segments"])
    else:
        assert len(result["segments"]) >= 3
        assert any(segment["start"] >= 5 for segment in result["segments"])
        for segment in result["segments"]:
            assert segment["start"] % segment_seconds == 0
            assert segment["end"] == min(segment["start"] + segment_seconds, result["duration"])


@pytest.mark.integration
@pytest.mark.parametrize("segment_seconds", [None, 5])
def test_real_srt_download(segment_seconds):
    sample = ROOT / ".runtime/whisper.cpp/samples/jfk.wav"
    with TestClient(create_app(Settings())) as client, sample.open("rb") as audio:
        response = client.post(
            "/transcribe/srt",
            files={"file": (sample.name, audio)},
            data={} if segment_seconds is None else {"segment_seconds": str(segment_seconds)},
        )
    assert response.status_code == 200, response.text
    assert response.headers["content-disposition"] == 'attachment; filename="transcript.srt"'
    cues = response.text.strip().split("\n\n")
    if segment_seconds is None:
        assert any((cue.end - cue.start).total_seconds() > 5 for cue in srt.parse(response.text))
    else:
        assert len(cues) >= 3
        assert cues[0].splitlines()[1] == "00:00:00,000 --> 00:00:05,000"
        assert cues[1].splitlines()[1] == "00:00:05,000 --> 00:00:10,000"
        assert cues[2].splitlines()[1].startswith("00:00:10,000 --> ")
    for number, cue in enumerate(cues, 1):
        assert cue.splitlines()[0] == str(number)
    text = " ".join(cue.splitlines()[2] for cue in cues).lower()
    assert "my fellow americans" in text
    assert "what you can do for your country" in text
