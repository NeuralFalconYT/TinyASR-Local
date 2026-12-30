# TinyASR Local
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NeuralFalconYT/TinyASR-Local/blob/main/TinyASR_Colab.ipynb)


<img width="822" height="566" alt="app" src="https://github.com/user-attachments/assets/2151e67e-7fdd-467c-8dbf-696036e06d80" />

A standalone CPU-only transcription and subtitle generator with a local Gradio interface. No other application, repository checkout, API key or CUDA setup is required.

## Customize with AI

Click **Customize with AI** in the app header, then **Copy AI Prompt** and paste it into your preferred AI coding assistant. It includes this application, the original TinyASR engine, and the original model repository. Your assistant can inspect the project and ask what you want to customize. No audio, transcript, credentials, or local file contents are included in the prompt. See [AGENTS.md](AGENTS.md) for the developer handoff.

## Requirements

- Python 3.10 or newer
- Node.js 22 recommended (system executable; npm packages are not required)
- FFmpeg and ffprobe on PATH
- Internet for installing dependencies and downloading a language model the first time. Afterward, cached packs work offline. Auto Detect downloads a pinned TinyLID model (~3.7 MiB) once; manual selection skips that download.

## Windows quick start

Open PowerShell in this folder:

```powershell
python -m pip install -r requirements.txt
node --version
ffmpeg -version
ffprobe -version
python tinyasr_webui.py
```

Or double-click `Start.cmd` after installing dependencies. The browser opens at a local network.

## Use

1. Leave **Auto Detect** selected (default), or choose the spoken language manually, then upload an audio/video or paste a local file path. An audio preview appears only for audio input.
2. Click **Transcribe**. TinyASR processes the audio once; model download and recognition progress appear in Status.
3. The original transcript and portable **word timestamps JSON** are saved. Default horizontal, vertical and word-level SRTs are immediately available in Subtitle Lab.
4. In **Subtitle Lab**, change line limits, character limits, word limits, cue duration or text styles, then click **Apply Formatting**. The app reformats the saved native word timestamps without running recognition again. Each formatting revision has separate download files, and the original transcript is unchanged.
5. Download individual subtitles or the ZIP, which contains horizontal, vertical and word-level SRTs, both matching sentence+word JSONs, transcript TXT and the original word timestamps JSON. To use Subtitle Lab in a later session, open that JSON with **Open saved word timestamps**. No original audio or ASR model is needed for formatting.

## Subtitle Lab formatting

Horizontal and vertical settings separately control maximum characters per line, maximum words per line, maximum lines per cue (1 or 2), and maximum cue duration. Defaults are single-line: horizontal 38 characters / 8 words / 7 seconds and vertical 22 characters / 3 words / 4 seconds. Long cues split at native word boundaries rather than inserting newlines. The optional two-line mode balances line lengths. Character limits count Unicode grapheme clusters. An indivisible ASR token that exceeds a limit is preserved rather than fabricating timing or cutting a word. Editors may still wrap lines based on font size and text-box width.

## Command line

```powershell
python tinyasr_asr.py "video.mp4" --language "Hindi" --horizontal-lines 1 --horizontal-chars 30 --horizontal-words 6 --vertical-lines 1 --vertical-words 3
```

Auto Detect uses the bundled WASM TinyLID API and Silero VAD on up to the first 60 seconds of audio (up to 30 seconds of speech). If there is no speech or confidence is below 50%, choose the language manually. It selects one supported spoken language for the whole file, not a language per segment. Scripts are not audible; standard script variants are preferred automatically (e.g. Hindi in Devanagari, Chinese Simplified). The model is cached separately and the selected ASR pack is still downloaded only when needed. No Python ML framework, API key, or npm packages are needed.

FFmpeg streams mono 16 kHz audio into the CPU WebAssembly file decoder. Long recordings are processed in windows; timestamps refer to the original input. Results appear under `outputs/`.

## Tests

```powershell
python -m unittest -v test_tinyasr test_preview test_lab
```

Optional real-media integration test: set `TINYASR_TEST_MEDIA` to an existing audio file.

## Third-party components

- [TinyASR engine](https://github.com/dkaraush/tinyasr) — bundled WASM runtime and language catalog. Upstream changed its license from GPL-3.0 to Apache-2.0 on December 29, 2026. The bundled binary's exact source revision is not verified, so retain the included earlier GPL-3.0 license and exception, and verify corresponding source and licensing before public redistribution. See `licenses/`.
- [Model packs](https://huggingface.co/TelegramMessenger/TinyASR) — downloaded on demand; check the model distribution terms.
- [Silero VAD](https://github.com/snakers4/silero-vad) — bundled compressed model, MIT license.


