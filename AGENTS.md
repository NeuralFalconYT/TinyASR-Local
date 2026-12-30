# TinyASR Local — agent handoff

This is a standalone, CPU-only speech recognition and subtitle application. Read README.md and the current code before making changes. Ask the user what to change if their request is not yet specified.

## Sources

- Application: https://github.com/NeuralFalconYT/TinyASR-Local
- Original engine: https://github.com/dkaraush/tinyasr
- Model packs: https://huggingface.co/TelegramMessenger/TinyASR

Check upstream documentation for compatibility and license terms. The bundled WASM exact source revision is unverified; do not presume it matches upstream HEAD.

## Architecture

- `tinyasr_webui.py`: Gradio input, transcription status, original transcript, AI onboarding popup, and Subtitle Lab.
- `tinyasr_asr.py`: FFmpeg/Node worker orchestration, native timed words, CLI, and subtitle exports.
- `detect.cjs`: TinyLID language detection with Silero VAD; optional auto mode samples the first minute and uses one language for ASR.
- `run.cjs`: CPU WebAssembly file decoder, using `tinyasr.wasm` and `silero_vad.onnx.gz`.
- `model_manager.py`, `language_map.py`, and `languages.json`: validated on-demand language packs and supported language selection.
- `captions.py`: Unicode-aware caption grouping and SRT time formatting.
- `subtitle_lab.py`: validated portable word timestamps, immutable source snapshots, repeated formatting revisions and ZIP exports without ASR.
- `TinyASR_Colab.ipynb`: Colab launch workflow.

## Development

- Keep TinyASR Local standalone; avoid introducing dependencies on other applications.
- Transcribe once. Reformat from the original word timestamps without repeating recognition or inventing timings. Preserve the original snapshot.
- Keep cache, media, transcripts and outputs local. Never include user data or credentials in prompts or source control.
- Install dependencies with `python -m pip install -r requirements.txt`. Python 3.10+, Node.js 22 recommended, FFmpeg and FFprobe on PATH. No npm dependencies.
- Launch locally with `python tinyasr_webui.py`. Use `--share` only when the user wants public access.
- Run `python -m unittest -v test_tinyasr test_preview test_lab` and clearly report skipped real-media tests. Set `TINYASR_TEST_MEDIA` to a suitable local audio file for recognition testing.
- Prefer minimal, targeted changes and preserve existing media input, exports, and UI behavior unless the user requests otherwise.

