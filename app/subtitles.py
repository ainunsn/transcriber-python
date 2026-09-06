from app.transcriber import Transcript


def _timestamp(seconds: float) -> str:
    total_seconds, milliseconds = divmod(round(seconds * 1000), 1000)
    total_minutes, seconds = divmod(total_seconds, 60)
    hours, minutes = divmod(total_minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{milliseconds:03d}"


def to_srt(transcript: Transcript) -> str:
    cues = []
    for segment in transcript.segments:
        # Blank lines delimit SRT cues, so normalize whitespace inside recognized text.
        text = " ".join(segment.text.split())
        if not text:
            continue
        cues.append(
            f"{len(cues) + 1}\n{_timestamp(segment.start)} --> {_timestamp(segment.end)}\n{text}"
        )
    return "\n\n".join(cues) + ("\n\n" if cues else "")
