import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.video import RenderedVideo, VideoDownloadResponse
from tests.conftest import executable

SRT = b"1\n00:00:00,500 --> 00:00:01,500\nHello world.\n\n"


@pytest.fixture
def video_client(settings, tmp_path):
    executable(
        tmp_path / "video-ffmpeg",
        """
        import json
        import pathlib
        import sys
        import time

        root = pathlib.Path(__file__).parent
        (root / "video-command.json").write_text(json.dumps({
            "args": sys.argv,
            "cwd": str(pathlib.Path.cwd()),
            "srt": pathlib.Path("subtitles.srt").read_text(),
        }))
        mode = (root / "video-mode").read_text() if (root / "video-mode").exists() else "success"
        if mode == "timeout":
            time.sleep(30)
        if mode == "missing-filter":
            print("No such filter: 'subtitles'", file=sys.stderr)
            sys.exit(1)
        if pathlib.Path("video").read_bytes() == b"corrupt":
            print("internal decoder diagnostic", file=sys.stderr)
            sys.exit(1)
        if mode != "missing-output":
            pathlib.Path(sys.argv[-1]).write_bytes(b"fake-mp4-data")
        """,
    )
    settings.video_ffmpeg_bin = str(tmp_path / "video-ffmpeg")
    settings.max_video_upload_bytes = 1024
    settings.max_srt_upload_bytes = 512
    with TestClient(create_app(settings)) as client:
        yield client


def combine(client, video=b"video", subtitles=SRT):
    return client.post(
        "/video/subtitles",
        files={"video": ("input.mp4", video), "srt": ("captions.srt", subtitles)},
    )


def test_video_download_and_cleanup(video_client, settings, tmp_path):
    # This endpoint works independently of whisper.cpp and its model.
    settings.whisper_model.unlink()
    response = combine(video_client)
    assert response.status_code == 200
    assert response.content == b"fake-mp4-data"
    assert response.headers["content-type"] == "video/mp4"
    assert response.headers["content-disposition"] == 'attachment; filename="subtitled.mp4"'
    command = json.loads((tmp_path / "video-command.json").read_text())
    assert not Path(command["cwd"]).exists()
    assert "-shortest" not in command["args"]


def test_video_filenames_cannot_change_paths_or_filters(video_client, tmp_path):
    response = video_client.post(
        "/video/subtitles",
        files={
            "video": ("../../video';$(command).mp4", b"video"),
            "srt": ("../../subtitles';movie=secret.srt", SRT),
        },
    )
    assert response.status_code == 200
    command = json.loads((tmp_path / "video-command.json").read_text())
    assert command["args"][command["args"].index("-i") + 1] == "video"
    assert "secret" not in " ".join(command["args"])


@pytest.mark.parametrize("field", ["video", "srt"])
def test_both_video_uploads_are_required(video_client, field):
    assert (
        video_client.post("/video/subtitles", files={field: ("file", b"content")}).status_code
        == 422
    )


@pytest.mark.parametrize(
    ("video", "subtitles", "status"),
    [
        (b"", SRT, 400),
        (b"video", b"", 400),
        (b"x" * 1025, SRT, 413),
        (b"video", b"x" * 513, 413),
        (b"video", b"not a subtitle", 415),
        (b"video", b"\xff\xfe", 415),
        (b"video", b"1\n00:00:02,000 --> 00:00:01,000\nBackwards\n", 415),
        (b"corrupt", SRT, 415),
    ],
)
def test_invalid_video_uploads_return_json(video_client, tmp_path, video, subtitles, status):
    response = combine(video_client, video, subtitles)
    assert response.status_code == status
    assert response.headers["content-type"] == "application/json"
    assert "content-disposition" not in response.headers
    assert "internal decoder diagnostic" not in response.text
    command_path = tmp_path / "video-command.json"
    if command_path.exists():
        assert not Path(json.loads(command_path.read_text())["cwd"]).exists()


def test_video_srt_accepts_utf8_bom_and_windows_newlines(video_client, tmp_path):
    subtitles = "\ufeff1\r\n00:00:00,500 --> 00:00:01,500\r\n你好世界\r\n\r\n".encode()
    assert combine(video_client, subtitles=subtitles).status_code == 200
    command = json.loads((tmp_path / "video-command.json").read_text())
    assert "你好世界" in command["srt"]
    assert "\ufeff" not in command["srt"]


@pytest.mark.parametrize(
    ("mode", "status"),
    [("missing-output", 500), ("missing-filter", 503), ("timeout", 504)],
)
def test_video_processor_failures_cleanup_and_release_capacity(
    video_client, settings, tmp_path, mode, status
):
    settings.video_timeout_seconds = 1
    (tmp_path / "video-mode").write_text(mode)
    assert combine(video_client).status_code == status
    command = json.loads((tmp_path / "video-command.json").read_text())
    assert not Path(command["cwd"]).exists()
    (tmp_path / "video-mode").write_text("success")
    assert combine(video_client).status_code == 200


def test_video_output_size_limit(video_client, settings):
    settings.max_video_output_bytes = 8
    assert combine(video_client).status_code == 413


def test_missing_video_ffmpeg(video_client, settings):
    settings.video_ffmpeg_bin = "/missing/ffmpeg"
    assert combine(video_client).status_code == 503


def test_concurrent_video_job_is_rejected(video_client, monkeypatch):
    combiner = video_client.app.state.video_combiner
    entered = Event()
    release = Event()
    original = combiner._render

    def blocking_render(*args):
        entered.set()
        assert release.wait(10)
        return original(*args)

    monkeypatch.setattr(combiner, "_render", blocking_render)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(combine, video_client)
        try:
            assert entered.wait(10)
            assert video_client.get("/health").status_code == 200
            second = combine(video_client)
            assert second.status_code == 503
            assert second.headers["retry-after"] == "5"
        finally:
            release.set()
        assert first.result().status_code == 200


def test_video_download_cleans_files_when_sending_fails():
    directory = TemporaryDirectory(prefix="video-disconnect-test-")
    folder = Path(directory.name)
    output = folder / "subtitled.mp4"
    output.write_bytes(b"video")
    response = VideoDownloadResponse(RenderedVideo(output, directory))

    async def send(message):
        raise OSError("Client disconnected")

    async def receive():
        return {"type": "http.disconnect"}

    with pytest.raises(OSError, match="Client disconnected"):
        asyncio.run(response({"type": "http", "method": "POST", "headers": []}, receive, send))
    assert not folder.exists()


def test_video_openapi_describes_both_uploads(video_client):
    schema = video_client.get("/openapi.json").json()
    operation = schema["paths"]["/video/subtitles"]["post"]
    body = operation["requestBody"]["content"]["multipart/form-data"]["schema"]
    body_schema = schema["components"]["schemas"][body["$ref"].split("/")[-1]]
    assert set(body_schema["required"]) == {"video", "srt"}
    assert "video/mp4" in operation["responses"]["200"]["content"]
