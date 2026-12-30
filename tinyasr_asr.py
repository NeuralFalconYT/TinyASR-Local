"""Local TinyASR worker and subtitle exports."""
import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import zipfile

if __package__:
    from . import captions, model_manager
    from .language_map import ROOT, resolve, AUTO, AUTO_ALIASES, AUTO_CODES, label_for
else:
    import captions
    import model_manager
    from language_map import ROOT, resolve, AUTO, AUTO_ALIASES, AUTO_CODES, label_for


def duration(path):
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", str(path)],
        capture_output=True, timeout=30, check=True)
    try:
        seconds = float(result.stdout)
        return seconds if math.isfinite(seconds) and seconds > 0 else 0
    except ValueError:
        return 0


def run_worker(src, code, model, notify):
    notify(.04, "Checking audio track")
    total = duration(src)
    notify(.05, f"Loading TinyASR CPU | {total:.1f}s input")
    with tempfile.TemporaryDirectory(prefix="tinyasr-") as folder:
        work = Path(folder)
        chunks = work / "segments.jsonl"
        stats = work / "stats"
        errors = work / "errors"
        jobs = []
        with errors.open("wb") as log, stats.open("wb") as state:
            try:
                notify(.05, "FFmpeg converting to mono 16 kHz while TinyASR loads")
                decoder = subprocess.Popen(
                    ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(src),
                     "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                    stdout=subprocess.PIPE, stderr=log)
                jobs.append(decoder)
                worker = subprocess.Popen(
                    ["node", str(ROOT / "run.cjs"), code, str(model), str(chunks)],
                    stdin=decoder.stdout, stdout=state, stderr=log)
                jobs.append(worker)
                decoder.stdout.close()
                with stats.open("rb") as progress:
                    elapsed = count = 0
                    while worker.poll() is None:
                        for line in progress:
                            fields = line.split()
                            if len(fields) == 3:
                                elapsed, count = float(fields[0]), int(fields[1])
                        ratio = min(1, elapsed/total) if total else 0
                        if elapsed:
                            notify(.05+.88*ratio, f"Transcribing {elapsed:.0f}/{total:.0f}s | {count} words")
                        else:
                            notify(.05, "FFmpeg converting to mono 16 kHz while TinyASR loads")
                        time.sleep(.2)
                if worker.returncode or decoder.wait(timeout=10):
                    raise RuntimeError(errors.read_text(errors="replace")[-1200:] or "Audio decode failed")
            finally:
                for job in reversed(jobs):
                    if job.poll() is None:
                        job.kill()
                    job.wait()
                if jobs and jobs[0].stdout:
                    jobs[0].stdout.close()
        seconds = float(stats.read_text().splitlines()[-1].split()[0])
        if total and seconds < .5 and total > 5:
            raise RuntimeError("Audio ended unexpectedly. Check the input audio track.")
        with chunks.open(encoding="utf8") as f:
            return [word for line in f for word in json.loads(line)], seconds


def detection_command(args, notify, message, timeout=180):
    """Bounded stages with the same cancellation callback as the ASR worker."""
    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        job = subprocess.Popen(args, stdout=stdout, stderr=stderr)
        started = time.monotonic()
        try:
            while job.poll() is None:
                notify(.04, message)
                if time.monotonic() - started > timeout:
                    raise RuntimeError(message + " timed out. Select a language manually.")
                time.sleep(.2)
            if job.returncode:
                stderr.seek(0)
                raise RuntimeError(stderr.read().decode(errors="replace")[-1000:] or message + " failed")
            stdout.seek(0)
            return stdout.read()
        finally:
            if job.poll() is None:
                job.kill()
            job.wait()


def detect_language(src, notify):
    model = model_manager.ensure_lid(notify)
    with tempfile.TemporaryDirectory(prefix="tinyasr-lid-") as folder:
        pcm = Path(folder) / "sample.pcm"
        detection_command(
            ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(src),
             "-map", "0:a:0", "-t", "60", "-ac", "1", "-ar", "16000",
             "-f", "f32le", str(pcm)], notify, "Extracting first 60 seconds for language detection")
        result = json.loads(detection_command(
            ["node", str(ROOT / "detect.cjs"), str(model), str(pcm), ",".join(AUTO_CODES)],
            notify, "Detecting spoken language (TinyLID CPU)"))
    code, confidence = result.get("code"), result.get("confidence", 0)
    if not code:
        raise ValueError("No speech found in the first minute. Select the language manually.")
    if code not in AUTO_CODES or not isinstance(confidence, (int, float)) or not math.isfinite(confidence) or not .50 <= confidence <= 1:
        raise ValueError("Language detection uncertain. Select the spoken language manually.")
    notify(.045, f"Detected language: {label_for(code)} ({confidence:.1%})")
    return code, confidence


def transcribe_native(audio_file, progress=None, *, language=AUTO, stop=None):
    src = Path(audio_file).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(src)
    automatic = language in AUTO_ALIASES
    code = None if automatic else resolve(language)[0]

    def notify(value, message):
        if stop is not None and stop.is_set():
            raise InterruptedError("Transcription stopped")
        if progress:
            progress(value, desc=message)

    notify(0, "Checking local runtime")
    for name in ("node", "ffmpeg", "ffprobe"):
        if not shutil.which(name):
            raise RuntimeError(f"Install {name} and add it to PATH")
    confidence = None
    if automatic:
        code, confidence = detect_language(src, notify)
    notify(.045, f"Preparing {label_for(code)} language pack")
    model = model_manager.ensure(code, notify)
    raw, seconds = run_worker(src, code, model, notify)
    words = []
    for item in raw:
        text = item["text"].strip()
        start, end = float(item["start"]), float(item["end"])
        if not text:
            continue
        if not (0 <= start <= end < math.inf) or (words and start < words[-1]["start"]):
            raise RuntimeError("Invalid word timing returned by TinyASR")
        words.append(dict(word=text, start=start, end=max(start+.001, end)))
    notify(.94, f"{len(words)} words")
    return dict(source=src.name, language=code, words=words, duration=seconds,
                language_confidence=confidence,
                text=" ".join(w["word"] for w in words), response=raw)


def write_srt(path, cues):
    stamp = captions.srt_time
    with path.open("w", encoding="utf-8-sig") as f:
        for i, (start, end, text) in enumerate(cues, 1):
            f.write(f"{i}\n{stamp(start)} --> {stamp(end)}\n{text}\n\n")


def export(native, folder, stem, max_words=3, upper=True, strip=True, words_by_cue=None,
           *, horizontal_format=None, vertical_format=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    files = {}

    def file(name, ext):
        path = folder / f"{stem}_{name}.{ext}"
        files[name] = str(path)
        return path

    def dump(name, data):
        file(name, "json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")

    words = native["words"]
    horizontal_format = horizontal_format or captions.HORIZONTAL_DEFAULT
    horizontal = captions.build_horizontal(words, include_words=True, fmt=horizontal_format)
    vertical = captions.build_vertical(words, max_words, upper, strip,
                                       include_words=True, fmt=vertical_format)

    def write_grouped(srt_name, json_name, grouped):
        write_srt(file(srt_name, "srt"), ((start, end, text) for start, end, text, _ in grouped))
        segments = [
            dict(id=i, text=text, start=start, end=end,
                 words=[dict(word=w["word"], start=w["start"], end=w["end"]) for w in group])
            for i, (start, end, text, group) in enumerate(grouped, 1)
        ]
        dump(json_name, dict(source=native.get("source", stem), segments=segments))

    write_grouped("horizontal_sentence", "sentence_word_level", horizontal)
    write_grouped("vertical_sentence", "vertical_word_level", vertical)
    if words_by_cue is not None:
        for i, (_, _, _, group) in enumerate(horizontal, 1):
            words_by_cue[i] = group
    write_srt(file("word_level", "srt"), captions.build_word_level(words, upper, strip))
    file("transcript", "txt").write_text(native["text"], encoding="utf8")
    archive = folder / f"{stem}_tinyasr.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for name in files.values():
            z.write(name, Path(name).name)
    files["zip"] = str(archive)
    return files


def generate(audio_file, output_dir=None, max_words=3, upper=True, strip=True, *,
             language=AUTO, progress=None, stop=None, words_by_cue=None,
             horizontal_format=None, vertical_format=None):
    native = transcribe_native(audio_file, progress, language=language, stop=stop)
    if not native["words"]:
        raise ValueError("No speech detected. Check language and audio.")
    root = Path(output_dir or ROOT / "outputs").expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    stem = Path(audio_file).stem[:65]
    folder = Path(tempfile.mkdtemp(prefix=stem+"_", dir=root))
    try:
        if progress:
            progress(.96, desc="Writing SRT, JSON and ZIP")
        files = export(native, folder, stem, max_words, upper, strip, words_by_cue,
                       horizontal_format=horizontal_format, vertical_format=vertical_format)
        if stop is not None and stop.is_set():
            raise InterruptedError("Transcription stopped")
        if progress:
            progress(1, desc="Export complete")
        return files, native
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        raise


def transcribe(audio_file, output_dir=None, max_words=3, upper=True, strip=True, *,
               language=AUTO, words_by_cue=None, horizontal_format=None, vertical_format=None):
    files, result = generate(audio_file, output_dir, max_words, upper, strip,
                             language=language, words_by_cue=words_by_cue,
                             horizontal_format=horizontal_format, vertical_format=vertical_format)
    return (files["horizontal_sentence"], files["vertical_sentence"], files["word_level"],
            files["transcript"], result["text"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("media")
    parser.add_argument("--language", default=AUTO, help="Auto Detect or a language name/code")
    parser.add_argument("--out", type=Path)
    for prefix, defaults in (("horizontal", captions.HORIZONTAL_DEFAULT), ("vertical", captions.VERTICAL_DEFAULT)):
        parser.add_argument(f"--{prefix}-chars", type=int, default=defaults.max_chars)
        parser.add_argument(f"--{prefix}-words", type=int, default=defaults.max_words)
        parser.add_argument(f"--{prefix}-lines", type=int, choices=(1, 2), default=defaults.max_lines)
        parser.add_argument(f"--{prefix}-duration", type=float, default=defaults.max_duration)
    args = parser.parse_args()
    def fmt(prefix):
        return captions.CaptionFormat(*(getattr(args, f"{prefix}_{name}")
                                        for name in ("chars", "words", "lines", "duration")))
    print(generate(args.media, args.out, language=args.language,
                   horizontal_format=fmt("horizontal"), vertical_format=fmt("vertical"))[0]["zip"])

