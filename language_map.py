"""Map UI names to model language codes."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CATALOG = json.loads((ROOT / "languages.json").read_bytes())
LABELS = {
    "hi-Deva": "Hindi", "hi": "Hindi + English",
    "mr-Deva": "Marathi", "mr": "Marathi + English",
    "zh-Hans": "Chinese", "zh-Hant": "Chinese (Traditional)",
    "no-Bokmål": "Norwegian", "sr": "Serbian", "uz-Latn": "Uzbek",
}
LANGUAGES = dict(sorted((LABELS.get(k, label), k) for k, (label, _) in CATALOG.items()))
if len(LANGUAGES) != len(CATALOG):
    raise RuntimeError("Duplicate TinyASR display name")


def resolve(language):
    code = LANGUAGES.get(language, language)
    if code not in CATALOG:
        raise ValueError(f"Unsupported TinyASR language: {language}")
    return code, CATALOG[code][1] + ".tzf.gz"


def selection(language):
    """Return the display name and base language for downstream tools."""
    if not language or language in ("Automatic", "auto"):
        raise ValueError("TinyASR needs an explicit input language. Choose the spoken language.")
    code, _ = resolve(language)
    name = next(label for label, value in LANGUAGES.items() if value == code)
    return name, code.split("-")[0].split("_")[0]


AUTO = "Auto Detect"
AUTO_ALIASES = (AUTO, "auto", "Automatic")
# Scripts cannot be inferred from speech; prefer standard writing variants.
AUTO_CODES = tuple(code for code in CATALOG if code not in {
    "hi", "mr", "zh-Hant", "uz-Latin-Russian", "uz-Cyrl", "sr_latn",
    "no-Nynorsk", "ja-Hira", "ja-Kana",
} and not code.startswith("ar-"))


def label_for(code):
    return next((name for name, value in LANGUAGES.items() if value == code), code)
