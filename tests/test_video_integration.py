import subprocess

import imageio_ffmpeg
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


@pytest.mark.integration
@pytest.mark.parametrize("has_audio", [True, False])
def test_real_video_has_visible_subtitles_and_preserves_audio(tmp_path, has_audio):
    settings = Settings()
    binary = settings.video_ffmpeg_bin or imageio_ffmpeg.get_ffmpeg_exe()
    source = tmp_path / "source.mp4"
    command = [
        binary,
        "-nostdin",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=320x180:r=10:d=2",
    ]
    if has_audio:
        command += ["-f", "lavfi", "-i", "sine=frequency=440:duration=2", "-c:a", "aac"]
    command += ["-c:v", "libx264", "-pix_fmt", "yuv420p", str(source)]
    subprocess.run(command, check=True, timeout=30)
    subtitles = b"1\n00:00:00,500 --> 00:00:01,500\nTEST SUBTITLE\n\n"
    with TestClient(create_app(settings)) as client, source.open("rb") as video:
        response = client.post(
            "/video/subtitles",
            files={"video": (source.name, video), "srt": ("test.srt", subtitles)},
        )
    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == "video/mp4"
    output = tmp_path / "result.mp4"
    output.write_bytes(response.content)

    def frame(time):
        result = subprocess.run(
            [
                binary,
                "-nostdin",
                "-loglevel",
                "error",
                "-ss",
                str(time),
                "-i",
                str(output),
                "-frames:v",
                "1",
                "-pix_fmt",
                "gray",
                "-f",
                "rawvideo",
                "pipe:1",
            ],
            capture_output=True,
            check=True,
            timeout=30,
        )
        assert len(result.stdout) == 320 * 180
        return result.stdout

    assert sum(pixel > 128 for pixel in frame(0.25)) == 0
    assert sum(pixel > 128 for pixel in frame(1.0)) > 50
    assert sum(pixel > 128 for pixel in frame(1.75)) == 0
    audio = subprocess.run(
        [
            binary,
            "-nostdin",
            "-loglevel",
            "error",
            "-i",
            str(output),
            "-map",
            "0:a:0",
            "-t",
            "0.1",
            "-ac",
            "1",
            "-ar",
            "8000",
            "-f",
            "s16le",
            "pipe:1",
        ],
        capture_output=True,
        timeout=30,
    )
    if has_audio:
        assert audio.returncode == 0
        assert any(audio.stdout)
    else:
        assert audio.returncode != 0
