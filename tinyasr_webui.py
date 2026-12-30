"""Run locally with python tinyasr_webui.py."""
import os
from html import escape
from pathlib import Path
import threading
import queue
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
import time

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
# Windows temporary paths can include a literal #, which truncates a file URL.
os.environ.setdefault("GRADIO_TEMP_DIR", str(Path(__file__).resolve().parent / "cache" / "gradio"))
import gradio as gr

if __package__:
    from .language_map import LANGUAGES, AUTO, label_for
    from .captions import CaptionFormat
    from .tinyasr_asr import transcribe_native
    from .subtitle_lab import new_session, load_snapshot, format_session
else:
    from language_map import LANGUAGES, AUTO, label_for
    from captions import CaptionFormat
    from tinyasr_asr import transcribe_native
    from subtitle_lab import new_session, load_snapshot, format_session

AI_AGENT_PROMPT = """You are my AI coding assistant for TinyASR Local. Help me customize this open-source application for my needs.

Read these sources first:
- Application: https://github.com/NeuralFalconYT/TinyASR-Local
- Original TinyASR engine: https://github.com/dkaraush/tinyasr
- Original model repository: https://huggingface.co/TelegramMessenger/TinyASR

Use the latest default branch of the application. Start with AGENTS.md and README.md, then inspect the actual source files, tests, requirements, and Colab notebook. Understand how Python, Gradio, FFmpeg, Node.js, WASM, language packs, word timestamps and Subtitle Lab work together. Check upstream engine and model documentation for supported behavior, compatibility and license terms; do not assume the bundled WASM matches the current upstream revision.

This app transcribes once and reformats cached word timestamps without running ASR again. Preserve that separation unless I request a redesign. It is a standalone project, not part of any other application. Do not upload private media, transcripts, or local files, and do not modify files until I tell you what I want. If you cannot access a source or edit my workspace, tell me honestly and ask only for the missing access or files.

After reviewing the available project context, give me a brief confirmation and ask: "What would you like to build, modify, fix, or improve in TinyASR Local?"
"""

HEADER = """
<div id="hero">
  <h1 class="title">TinyASR Local</h1>
  <p class="tagline">Offline speech recognition &amp; timestamped subtitles</p>
  <div class="links">
    <a href="https://huggingface.co/TelegramMessenger/TinyASR" target="_blank" rel="noopener">🤗&nbsp; TelegramMessenger/TinyASR</a>
    <a href="https://github.com/dkaraush/tinyasr" target="_blank" rel="noopener">TinyASR engine</a>
    <button type="button" id="ai-agent-open" aria-haspopup="dialog" aria-controls="ai-agent-dialog">✦ Customize with AI</button>
  </div>
  <dialog id="ai-agent-dialog" aria-labelledby="ai-agent-title">
    <div class="ai-dialog-heading">
      <h2 id="ai-agent-title">Make it yours</h2>
      <button type="button" id="ai-agent-close" aria-label="Close AI prompt">×</button>
    </div>
    <p>Copy this prompt into your favorite AI coding assistant to customize TinyASR Local.</p>
    <div class="ai-sources">
      <a href="https://github.com/NeuralFalconYT/TinyASR-Local" target="_blank" rel="noopener noreferrer">Application</a>
      <a href="https://github.com/dkaraush/tinyasr" target="_blank" rel="noopener noreferrer">Original engine</a>
      <a href="https://huggingface.co/TelegramMessenger/TinyASR" target="_blank" rel="noopener noreferrer">Original models</a>
    </div>
    <textarea id="ai-agent-prompt" aria-label="AI onboarding prompt" readonly rows="8">""" + escape(AI_AGENT_PROMPT) + """</textarea>
    <button type="button" id="ai-agent-copy">Copy AI Prompt</button>
    <p id="ai-agent-status" role="status" aria-live="polite">No private media or transcript is included.</p>
  </dialog>
</div>
"""

AI_AGENT_JS = """
() => {
    // Delegated events also work when Gradio renders the header after page load.
    if (window.__tinyASRAgentPromptInstalled) return;
    window.__tinyASRAgentPromptInstalled = true;
    document.addEventListener("click", async (event) => {
        const button = event.composedPath().find(node =>
            node && ["ai-agent-open", "ai-agent-close", "ai-agent-copy"].includes(node.id)
        );
        if (!button) return;
        const hero = button.closest("#hero");
        if (!hero) return;
        const dialog = hero.querySelector("#ai-agent-dialog");
        const status = hero.querySelector("#ai-agent-status");
        const prompt = hero.querySelector("#ai-agent-prompt");
        if (button.id === "ai-agent-open") {
            status.textContent = "No private media or transcript is included.";
            if (!dialog.open) dialog.showModal();
        } else if (button.id === "ai-agent-close") {
            dialog.close();
        } else {
            let copied = false;
            try {
                if (navigator.clipboard && window.isSecureContext) {
                    await navigator.clipboard.writeText(prompt.value);
                    copied = true;
                }
            } catch (_) {}
            if (!copied) {
                prompt.focus();
                prompt.select();
                try { copied = document.execCommand("copy"); } catch (_) {}
            }
            status.textContent = copied ? "Copied! Paste into your AI assistant."
                : "Prompt selected. Press Ctrl+C (or Cmd+C) to copy.";
        }
    });
}
"""

CSS = """
:root, .dark, .gradio-container {
  --body-background-fill: transparent;
  --background-fill-primary: #101015;
  --background-fill-secondary: #101015;
  --block-background-fill: transparent;
  --block-border-color: rgba(255,255,255,.08);
  --border-color-primary: rgba(255,255,255,.08);
  --input-background-fill: #0a0a0e;
  --input-border-color: rgba(255,255,255,.10);
  --body-text-color: #ececf1;
  --body-text-color-subdued: #8b8b9a;
  --block-label-text-color: #9a9aab;
  --block-title-text-color: #c9c9d6;
  --color-accent: #8b7cf6;
}
body {
  margin: 0 !important;
}
.gradio-container, .gradio-container > .main, .gradio-container .main {
  max-width: none !important;
  width: 100% !important;
}
body, .gradio-container {
  font-family: 'Inter', 'Segoe UI', system-ui, sans-serif !important;
  background:
    radial-gradient(ellipse 70% 45% at 50% -8%, rgba(124, 92, 255, .28), transparent 70%),
    radial-gradient(ellipse 40% 30% at 90% 10%, rgba(56, 189, 248, .10), transparent 70%),
    #09090c !important;
  background-attachment: fixed !important;
}
.gradio-container {
    width: 100% !important;
    max-width: none !important;
    margin: 0 !important;
    padding-left: clamp(10px, 1.5vw, 24px) !important;
    padding-right: clamp(10px, 1.5vw, 24px) !important;

    box-sizing: border-box !important;
}


footer { display: none !important; }

/* ---------- hero ---------- */
#hero { text-align: center; padding: 38px 10px 26px; }
#hero .title {
  margin: 0; font-size: clamp(30px, 5.5vw, 54px); font-weight: 800; letter-spacing: -.5px;
  background: linear-gradient(180deg, #ffffff 25%, #a99bff 100%);
  -webkit-background-clip: text; background-clip: text;
  -webkit-text-fill-color: transparent; color: transparent;
}
#hero .tagline { margin: 10px 0 20px; color: #8b8b9a; font-size: 15px; }
#hero .links { display: flex; gap: 10px; justify-content: center; flex-wrap: wrap; }
#hero .links a {
  display: inline-flex; align-items: center; padding: 7px 16px; border-radius: 999px;
  color: #dcdcea !important; text-decoration: none !important; font-size: 13.5px; font-weight: 500;
  background: rgba(255,255,255,.04); border: 1px solid rgba(255,255,255,.12);
  transition: all .2s ease;
}
#hero .links a:hover { border-color: #8b7cf6; background: rgba(139,124,246,.12); transform: translateY(-1px); }


#hero .links #ai-agent-open {
  padding: 7px 16px; border-radius: 999px; font-size: 13.5px; font-weight: 600;
  color: #e9e3ff; background: rgba(139,124,246,.16);
  border: 1px solid rgba(139,124,246,.55); cursor: pointer;
}
#hero .links #ai-agent-open:hover { background: rgba(139,124,246,.3); }
#ai-agent-dialog {
  position: fixed; inset: 0; margin: auto;
  width: min(560px, calc(100vw - 32px)); max-height: calc(100dvh - 32px);
  padding: 22px; overflow-y: auto; box-sizing: border-box;
  border: 1px solid rgba(255,255,255,.14); border-radius: 18px;
  background: #14141d; color: #ececf1; text-align: left;
  box-shadow: 0 24px 80px rgba(0,0,0,.65);
}
#ai-agent-dialog::backdrop { background: rgba(0,0,0,.72); }
#ai-agent-dialog .ai-dialog-heading { display:flex; align-items:center; justify-content:space-between; gap:12px; }
#ai-agent-dialog h2 { margin:0; font-size:22px; font-weight:700; color:#f0edf9; }
#ai-agent-dialog p { margin: 10px 0; color: #a7a6ba; font-size:14px; line-height:1.5; }
#ai-agent-close {
  border: 1px solid rgba(255,255,255,.12); border-radius:8px; width:32px; height:32px;
  background: transparent; color:#ddd; font-size:24px; line-height:1; cursor:pointer;
}
#ai-agent-dialog .ai-sources { display:flex; gap:8px; flex-wrap:wrap; margin:14px 0; }
#ai-agent-dialog .ai-sources a {
  padding:5px 10px; border-radius:8px; border:1px solid rgba(139,124,246,.3);
  color:#c4b8ff; font-size:12px; text-decoration:none; background:rgba(139,124,246,.08);
}
#ai-agent-prompt {
  display:block; width:100%; box-sizing:border-box; min-height:160px; max-height:38vh;
  padding:12px; resize:vertical; background:#09090e; color:#e0def0;
  border:1px solid rgba(255,255,255,.12); border-radius:10px;
  font: 12px/1.5 Consolas, monospace;
}
#ai-agent-copy {
  margin-top:14px; width:100%; padding:11px; border:0; border-radius:10px;
  background:#7362e8; color:#fff; font-size:14px; font-weight:600; cursor:pointer;
}
#ai-agent-copy:hover { background:#8777f4; }
#ai-agent-dialog #ai-agent-status { margin:10px 0 0; font-size:12px; }

/* ---------- cards ---------- */
.card {
  background: rgba(255,255,255,.025) !important;
  border: 1px solid rgba(255,255,255,.08) !important; border-radius: 18px !important;
  padding: 18px !important;
  box-shadow: 0 10px 40px rgba(0,0,0,.35);
}
/* dropdown list must sit right under the field and above other content */
ul.options { z-index: 9999 !important; }
.card h3 { color: #c9c9d6 !important; font-size: 12px !important; font-weight: 600 !important;
           letter-spacing: 2px; text-transform: uppercase; margin-bottom: 4px; }
.block { border-radius: 12px !important; }

/* ---------- inputs ---------- */
textarea, input[type=text] { color: #ececf1 !important; }
textarea::placeholder, input::placeholder { color: #5d5d6c !important; }
textarea:focus, input:focus { border-color: #8b7cf6 !important; box-shadow: 0 0 0 3px rgba(139,124,246,.18) !important; }
#status textarea, .srt textarea {
  font-family: 'JetBrains Mono', 'Consolas', 'Courier New', monospace !important; font-size: 12.5px !important;
  background: #0a0a0e !important;
}
#status textarea { color: #b9aeff !important; }

/* previews: every tab scrolls the same way */
.srt textarea {
  color: #d4d4e0 !important; height: 330px !important; max-height: 330px !important;
  overflow-y: auto !important; resize: vertical;
}

/* ---------- buttons ---------- */
#go {
  background: linear-gradient(135deg, #8b7cf6, #6366f1) !important; color: #fff !important;
  border: none !important; font-weight: 600 !important; font-size: 15px !important;
  border-radius: 12px !important; transition: all .2s ease;
  box-shadow: 0 6px 24px rgba(99,102,241,.40);
}
#go:hover { transform: translateY(-1px); box-shadow: 0 10px 30px rgba(99,102,241,.55); filter: brightness(1.08); }
#stop {
  background: rgba(255,255,255,.04) !important; color: #e4e4ee !important;
  border: 1px solid rgba(255,255,255,.14) !important; border-radius: 12px !important; font-weight: 500 !important;
}
#stop:hover { border-color: #f87171 !important; color: #fca5a5 !important; background: rgba(248,113,113,.08) !important; }

/* ---------- tabs ---------- */
button[role=tab] { color: #8b8b9a !important; font-weight: 500; }
button[role=tab][aria-selected=true] { color: #fff !important; border-color: #8b7cf6 !important; }
"""

VIEWS = [
    ("Horizontal SRT", "horizontal_sentence"),
    ("Vertical SRT", "vertical_sentence"),
    ("Word-level SRT", "word_level"),
    ("Horizontal + Word JSON", "sentence_word_level"),
    ("Vertical + Word JSON", "vertical_word_level"),
]
active = {}
lock = threading.Lock()


def cancel(request: gr.Request):
    with lock:
        event = active.get(request.session_hash)
        if event:
            event.set()
            return "Stopping…"
    return "No active transcription"


DEFAULT_SETTINGS = (1, 38, 8, 7, 1, 22, 3, 4, True, True)


def rendered_files(files):
    downloads = [files["zip"]]
    for _, key in VIEWS:
        with open(files[key], encoding="utf-8-sig") as stream:
            preview = stream.read()
        downloads.extend([files[key], preview])
    return downloads


def empty_result(message):
    return [message, None, "", None, None, gr.update(visible=False),
            "Transcribe or import word timestamps to begin.",
            None, *([None, ""] * len(VIEWS)), *DEFAULT_SETTINGS]


def ready_result(session, status):
    files = format_session(session)
    return [status, session, session["native"]["text"], session["snapshot"],
            session["transcript"], gr.update(visible=True),
            "Default subtitles ready. Change settings and Apply Formatting to regenerate without ASR.",
            *rendered_files(files), *DEFAULT_SETTINGS]


def run(path, upload, language, request: gr.Request):
    """Run ASR exactly once, save its word snapshot, then generate default subtitles."""
    event = threading.Event()
    with lock:
        active[request.session_hash] = event
    try:
        path = normalize_path(path)
        if bool(path) == bool(upload):
            raise ValueError("Choose one input. Paste a local file path or upload a file.")
        start = time.monotonic()
        events = queue.SimpleQueue()

        def report(value, desc):
            events.put((value, desc))

        def display(value, desc):
            elapsed = time.monotonic() - start
            value = min(1.0, max(0.0, value))
            filled = int(value * 18)
            line = f"[{'#'*filled}{'-'*(18-filled)}] {value:3.0%} {elapsed:.1f}s | {desc}"
            width = max(20, shutil.get_terminal_size().columns - 2)
            print("\r" + line[:width].ljust(width), end="\n" if value == 1 else "", flush=True)
            return line

        first = empty_result(display(0, "Starting transcription"))
        yield first
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(transcribe_native, path or upload, language=language,
                                 progress=report, stop=event)
            value, desc = 0, "Starting transcription"
            while not future.done() or not events.empty():
                try:
                    value, desc = events.get(timeout=.4)
                except queue.Empty:
                    if future.done():
                        break
                yield [display(value, desc), *([gr.skip()] * (len(first)-1))]
            native = future.result()
        if event.is_set():
            raise InterruptedError("Transcription stopped")
        if not native.get("words"):
            raise ValueError("No speech detected. Check language and audio.")
        yield [display(.96, "Saving original word timestamps"), *([gr.skip()] * (len(first)-1))]
        session = new_session(native)
        result = ready_result(session, "")
        detected = label_for(native['language'])
        if native.get('language_confidence') is not None:
            detected += f" ({native['language_confidence']:.1%})"
        result[0] = display(1, f"Ready | {detected} | {len(native['words']):,} words | {native['duration']:.1f}s audio")
        yield result
    except Exception as exc:
        print(f"\n{exc}", flush=True)
        yield empty_result(str(exc))
    finally:
        event.set()
        with lock:
            active.pop(request.session_hash, None)


def import_transcript(upload):
    """Reopen a saved transcript without the original media or language model."""
    try:
        session = new_session(load_snapshot(upload))
        return ready_result(session, f"Imported {len(session['native']['words']):,} words | No ASR needed")
    except Exception as exc:
        # Preserve the current session on failed import.
        data = empty_result(str(exc))
        return [data[0], *([gr.skip()] * (len(data)-1))]


def apply_formatting(session, h_lines, h_chars, h_words, h_duration,
                     v_lines, v_chars, v_words, v_duration, uppercase, strip):
    """Pure caption formatting using the stored word timings; never transcribe again."""
    start = time.monotonic()
    try:
        horizontal = CaptionFormat(int(h_chars), int(h_words), int(h_lines), float(h_duration))
        vertical = CaptionFormat(int(v_chars), int(v_words), int(v_lines), float(v_duration))
        files = format_session(session, horizontal_format=horizontal, vertical_format=vertical,
                               upper=uppercase, strip=strip)
        return [f"Updated in {time.monotonic()-start:.2f}s | Reused saved word timestamps; no ASR.",
                *rendered_files(files)]
    except Exception as exc:
        return [str(exc), *([gr.skip()] * (1+2*len(VIEWS)))]


def normalize_path(path):
    path = (path or "").strip()
    if path.startswith(('r"', "r'")):
        path = path[1:]
    return path.strip("'\"").strip()


DIRECT_AUDIO = {".mp3", ".wav", ".ogg", ".flac", ".m4a", ".opus"}
AUDIO_EXTENSIONS = DIRECT_AUDIO | {
    ".aac", ".wma", ".aif", ".aiff", ".amr", ".mka", ".ac3", ".caf", ".alac",
}


def preview_audio(path, upload):
    """Show the player only for a valid audio input; skip video and empty inputs."""
    hidden = gr.update(value=None, visible=False)
    local_path = normalize_path(path)
    if bool(local_path) == bool(upload):
        return hidden
    source = Path(local_path or upload).expanduser()
    if source.suffix.lower() not in AUDIO_EXTENSIONS or not source.is_file():
        return hidden
    folder = None
    try:
        # Uploaded supported audio is already available to Gradio. Local paths can
        # be outside its permitted directories, so copy those to its own cache.
        if upload and source.suffix.lower() in DIRECT_AUDIO:
            return gr.update(value=str(source), visible=True)
        cache = Path(os.environ["GRADIO_TEMP_DIR"]) / "audio_previews"
        cache.mkdir(parents=True, exist_ok=True)
        folder = Path(tempfile.mkdtemp(prefix="preview_", dir=cache))
        if source.suffix.lower() in DIRECT_AUDIO:
            target = folder / ("preview" + source.suffix.lower())
            shutil.copyfile(source, target)
        else:
            target = folder / "preview.mp3"
            subprocess.run(
                ["ffmpeg", "-nostdin", "-v", "error", "-i", str(source),
                 "-map", "0:a:0", "-vn", "-c:a", "libmp3lame", "-b:a", "128k", str(target)],
                capture_output=True, check=True,
            )
        return gr.update(value=str(target), visible=True)
    except (OSError, subprocess.CalledProcessError):
        if folder:
            shutil.rmtree(folder, ignore_errors=True)
        return hidden


def build_ui():
    theme = gr.themes.Base(primary_hue="violet", secondary_hue="indigo", neutral_hue="zinc")
    with gr.Blocks(title="TinyASR Local", theme=theme, css=CSS, js=AI_AGENT_JS) as demo:
        session = gr.State(value=None)
        gr.HTML(HEADER)
        with gr.Row():
            with gr.Column(scale=1, min_width=320, elem_classes="card"):
                gr.Markdown("### Input")
                language = gr.Dropdown([AUTO, *LANGUAGES], value=AUTO, label="Input Language",
                                       filterable=True)
                path = gr.Textbox(label="Local audio or video file path", placeholder=r"G:\media\recording.wav")
                upload = gr.File(label="Or upload video / audio", type="filepath")
                audio_preview = gr.Audio(label="Audio preview", interactive=False,
                                         autoplay=False, visible=False, format=None)
                gr.on(triggers=[path.change, upload.change], fn=preview_audio,
                      inputs=[path, upload], outputs=audio_preview,
                      show_progress="hidden", trigger_mode="always_last", api_name=False)
                go = gr.Button("Transcribe", variant="primary", elem_id="go")
                stop = gr.Button("Stop", elem_id="stop")
                with gr.Accordion("Open saved word timestamps", open=False):
                    snapshot_upload = gr.File(label="Word timestamps JSON", file_types=[".json"], type="filepath")
                    import_btn = gr.Button("Open in Subtitle Lab")
            with gr.Column(scale=2, elem_classes="card"):
                gr.Markdown("### Transcription")
                status = gr.Textbox(label="Status", interactive=False, lines=1, elem_id="status")
                transcript = gr.Textbox(label="Original transcript", interactive=False,
                                        lines=5, max_lines=5, show_copy_button=True)
                with gr.Row():
                    timestamps_download = gr.File(label="Original word timestamps (JSON)", interactive=False)
                    transcript_download = gr.File(label="Transcript (TXT)", interactive=False)
        with gr.Column(visible=False, elem_classes="card") as lab:
            gr.Markdown("### Subtitle Lab")
            with gr.Row():
                with gr.Column(scale=1, min_width=280):
                    with gr.Tabs():
                        with gr.Tab("Horizontal"):
                            h_lines = gr.Radio([1, 2], value=1, label="Max lines per cue")
                            h_chars = gr.Slider(1, 120, value=38, step=1, label="Max characters per line")
                            h_words = gr.Slider(1, 30, value=8, step=1, label="Max words per line")
                            h_duration = gr.Slider(1, 15, value=7, step=.5, label="Max cue duration (seconds)")
                        with gr.Tab("Vertical"):
                            v_lines = gr.Radio([1, 2], value=1, label="Max lines per cue")
                            v_chars = gr.Slider(1, 120, value=22, step=1, label="Max characters per line")
                            v_words = gr.Slider(1, 30, value=3, step=1, label="Max words per line")
                            v_duration = gr.Slider(1, 15, value=4, step=.5, label="Max cue duration (seconds)")
                        with gr.Tab("Text style"):
                            uppercase = gr.Checkbox(value=True, label="Uppercase vertical and word-level subtitles")
                            strip = gr.Checkbox(value=True, label="Strip trailing punctuation except ? and !")
                    gr.Markdown("Single-line mode splits at original word boundaries. A long word stays intact; tiny character limits cannot split a word into exact timed letters.")
                    with gr.Row():
                        apply = gr.Button("Apply Formatting", variant="primary")
                        reset = gr.Button("Reset Settings")
                    lab_status = gr.Textbox(label="Formatting status", lines=2, interactive=False)
                with gr.Column(scale=2):
                    previews = []
                    with gr.Tabs():
                        for title, key in VIEWS:
                            with gr.Tab(title):
                                previews.append(gr.File(label=title, interactive=False))
                                previews.append(gr.Textbox(lines=12, max_lines=12, label="Preview",
                                                          elem_classes="srt", interactive=False,
                                                          show_copy_button=True, autoscroll=False))
                        with gr.Tab("Export ZIP"):
                            archive = gr.File(label="Download formatted subtitles ZIP", interactive=False)
        settings = [h_lines, h_chars, h_words, h_duration, v_lines, v_chars, v_words, v_duration, uppercase, strip]
        source_outputs = [status, session, transcript, timestamps_download, transcript_download,
                          lab, lab_status, archive, *previews, *settings]
        format_outputs = [lab_status, archive, *previews]
        go.click(run, [path, upload, language], source_outputs, show_progress="hidden",
                 concurrency_id="project", concurrency_limit=1, api_name="transcribe")
        stop.click(cancel, None, status, queue=False, api_name="stop")
        import_btn.click(import_transcript, snapshot_upload, source_outputs,
                         concurrency_id="project", concurrency_limit=1, api_name="import_transcript")
        apply.click(apply_formatting, [session, *settings], format_outputs, show_progress="minimal",
                    concurrency_id="project", concurrency_limit=1, api_name="format_subtitles")
        reset.click(lambda: list(DEFAULT_SETTINGS), None, settings, queue=False, api_name=False)
    return demo


import click

@click.command()
@click.option(
    "--share",
    is_flag=True,
    default=False,
    help="Enable sharing of the interface."
)
def run_demo(share):
    build_ui().queue().launch(
        share=share,
        inbrowser=True
    )

if __name__ == "__main__":
    run_demo()

