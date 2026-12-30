"""Transcription snapshots and repeatable subtitle formatting, without repeating ASR."""
import json
import math
from pathlib import Path
import re
import tempfile
import shutil
from zipfile import ZipFile, ZIP_DEFLATED

if __package__:
    from .language_map import ROOT
    from .tinyasr_asr import export
else:
    from language_map import ROOT
    from tinyasr_asr import export


def canonical_transcript(data):
    """Validate a portable word-timestamp snapshot; never change native word times."""
    if not isinstance(data, dict) or not isinstance(data.get("words"), list) or not data["words"]:
        raise ValueError("Expected a word timestamp JSON containing a nonempty words list.")
    words = []
    for item in data["words"]:
        if not isinstance(item, dict) or not isinstance(item.get("word"), str):
            raise ValueError("Each word must contain word, start and end.")
        word = item["word"]
        if not word.strip():
            raise ValueError("Empty word in timestamp data.")
        try:
            start, end = float(item["start"]), float(item["end"])
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError("Invalid word timestamp.") from exc
        if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
            raise ValueError("Word timestamps must be finite, nonnegative and in seconds.")
        if words and start < words[-1]["start"]:
            raise ValueError("Word timestamps must be sorted by start time.")
        words.append(dict(word=word, start=start, end=end))
    try:
        duration = float(data.get("duration", max(w["end"] for w in words)))
    except (ValueError, TypeError) as exc:
        raise ValueError("Invalid audio duration.") from exc
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Invalid audio duration.")
    return dict(source=str(data.get("source") or "transcript"),
                language=str(data.get("language") or ""),
                duration=max(duration, max(w["end"] for w in words)),
                text=" ".join(w["word"] for w in words), words=words)


def load_snapshot(path):
    if not path:
        raise ValueError("Choose a saved word timestamps JSON file.")
    with Path(path).open(encoding="utf-8-sig") as stream:
        return canonical_transcript(json.load(stream))


def new_session(data, output_root=None):
    """Save an immutable source transcript and return session-local formatting state."""
    native = canonical_transcript(data)
    root = Path(output_root or ROOT / "outputs").resolve()
    root.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"[^\w.-]+", "_", Path(native["source"]).stem, flags=re.UNICODE).strip("._")[:60] or "transcript"
    folder = Path(tempfile.mkdtemp(prefix=stem + "_", dir=root))
    snapshot = folder / f"{stem}_word_timestamps.json"
    text_file = folder / f"{stem}_transcript.txt"
    try:
        snapshot.write_text(json.dumps(native, ensure_ascii=False, indent=2), encoding="utf-8")
        text_file.write_text(native["text"], encoding="utf-8")
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return dict(native=native, folder=str(folder), stem=stem,
                snapshot=str(snapshot), transcript=str(text_file))


def format_session(session, *, horizontal_format=None, vertical_format=None,
                   upper=True, strip=True):
    """Generate a new independent export revision exclusively from the cached words."""
    if not session or not session.get("native"):
        raise ValueError("Transcribe media or import a word timestamps JSON first.")
    folder = Path(tempfile.mkdtemp(prefix="subtitles_", dir=session["folder"]))
    try:
        files = export(session["native"], folder, session["stem"],
                       upper=upper, strip=strip,
                       horizontal_format=horizontal_format, vertical_format=vertical_format)
        # The source JSON is portable: reopening it never requires the original audio.
        with ZipFile(files["zip"], "a", ZIP_DEFLATED) as archive:
            archive.write(session["snapshot"], Path(session["snapshot"]).name)
        return files
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        raise
