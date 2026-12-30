"""Download one language pack on demand. Cache only validated files."""
import gzip
import os
from pathlib import Path
import tempfile
import threading
import zlib

import requests

if __package__:
    from .language_map import ROOT, resolve
else:
    from language_map import ROOT, resolve

CACHE = Path(os.environ.get("TINYASR_CACHE", ROOT / "cache")).expanduser().resolve()
SOURCES = ("https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/",
           "https://raw.githubusercontent.com/dkaraush/tinyasr/main/models/")
LOCK = threading.Lock()


def valid(path):
    try:
        with gzip.open(path) as stream:
            if stream.read(3) != b"TZF":
                return False
            size = 3
            while block := stream.read(1024 * 1024):
                size += len(block)
                if size > 200_000_000:
                    return False
            return size > 10_000_000
    except (OSError, EOFError, zlib.error):
        return False


def status(language):
    code, name = resolve(language)
    state = "Cached" if (CACHE / name).is_file() else "First use downloads about 30–38 MiB"
    return f"{code} · {name} · {state} · CPU (WASM)"


def ensure(language, notify):
    _, name = resolve(language)
    target = CACHE / name
    with LOCK:
        if valid(target):
            return target
        CACHE.mkdir(parents=True, exist_ok=True)
        for base in SOURCES:
            notify(0, "Downloading " + name)
            with tempfile.TemporaryDirectory(dir=CACHE) as folder:
                tmp = Path(folder) / name
                try:
                    with requests.get(base+name, stream=True, timeout=(12, 60),
                                      headers={"Accept-Encoding": "identity"}) as response:
                        response.raise_for_status()
                        with tmp.open("wb") as f:
                            for chunk in response.iter_content(512*1024):
                                f.write(chunk)
                                if f.tell() > 100_000_000:
                                    raise ValueError("Unexpected pack size")
                                notify(.04, f"Downloaded {f.tell()/1048576:.1f} MiB")
                    if not valid(tmp):
                        raise ValueError("Invalid language pack")
                    tmp.replace(target)
                    return target
                except (requests.RequestException, ValueError) as exc:
                    error = str(exc)
        raise RuntimeError(f"Could not load {name}. {error}")
