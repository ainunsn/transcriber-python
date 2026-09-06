import sys
from pathlib import Path
from textwrap import dedent

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def executable(path: Path, source: str) -> None:
    path.write_text(f"#!{sys.executable}\n" + dedent(source), encoding="utf-8")
    path.chmod(0o755)


@pytest.fixture
def settings(tmp_path):
    executable(
        tmp_path / "ffmpeg",
        """
        import pathlib
        import sys
        import wave

        source = pathlib.Path(sys.argv[sys.argv.index("-i") + 1]).read_bytes()
        if source == b"corrupt":
            print("decoder failed: internal diagnostic", file=sys.stderr)
            sys.exit(1)
        seconds = 12 if source == b"long" else 2
        seconds = min(seconds, int(sys.argv[sys.argv.index("-t") + 1]))
        with wave.open(sys.argv[-1], "wb") as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(16000)
            audio.writeframes(b"\\0\\0" * (16000 * seconds if source != b"no-samples" else 0))
        """,
    )
    executable(
        tmp_path / "whisper-cli",
        """
        import json
        import pathlib
        import sys
        import wave

        root = pathlib.Path(__file__).parent
        (root / "command.json").write_text(json.dumps(sys.argv))
        mode = (root / "mode").read_text() if (root / "mode").exists() else "success"
        if mode == "failure":
            print("private model path in diagnostics", file=sys.stderr)
            sys.exit(1)
        output = pathlib.Path(sys.argv[sys.argv.index("--output-file") + 1] + ".json")
        if mode == "missing":
            sys.exit(0)
        if mode == "malformed":
            output.write_text("{broken")
            sys.exit(0)
        if mode == "wrong-schema":
            output.write_text('{"transcription": []}')
            sys.exit(0)
        language = sys.argv[sys.argv.index("--language") + 1]
        with wave.open(sys.argv[sys.argv.index("--file") + 1], "rb") as audio:
            duration = audio.getnframes() / audio.getframerate()
        words = [(" Hello", 0, 750), (" world.", 1250, 2000)]
        if duration > 5:
            words = [(" First.", 0, 1000), (" Second.", 5000, 6000), (" Last.", 10000, 12000)]
        entries = [{
            "text": text,
            "offsets": {"from": start, "to": end},
            "tokens": [{"text": text, "offsets": {"from": start, "to": end}}],
        } for text, start, end in words]
        if "--output-json-full" not in sys.argv:
            for entry in entries:
                entry.pop("tokens")
        output.write_text(json.dumps({
            "result": {"language": "en" if language == "auto" else language},
            "transcription": [] if mode == "silence" else entries,
        }))
        """,
    )
    model = tmp_path / "model.bin"
    model.write_bytes(b"test model")
    return Settings(
        _env_file=None,
        whisper_cli=str(tmp_path / "whisper-cli"),
        whisper_model=model,
        ffmpeg_bin=str(tmp_path / "ffmpeg"),
        max_upload_bytes=1024,
        whisper_use_gpu=False,
    )


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings)) as client:
        yield client
