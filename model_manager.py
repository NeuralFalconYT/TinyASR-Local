"""Download one language pack on demand. Cache only validated files."""
import gzip
import hashlib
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
LID_NAME = "tinylid.bin.gz"
# Pin the model tested with the bundled WASM; no large Whisper install.
LID_SHA256 = "3c5a84e8ef21c8245f07a9fe1f3ea2c0bf1366b2a2db7ecc26668d491ecf8e79"
LID_SOURCES = (SOURCES[0],
    "https://raw.githubusercontent.com/dkaraush/tinyasr/c2e03f26442ab2e4b9e14c3919a85eede2f86d84/models/")


def valid_lid(path):
    try:
        return path.stat().st_size < 10_000_000 and hashlib.sha256(path.read_bytes()).hexdigest() == LID_SHA256
    except OSError:
        return False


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
    return ensure_file(name, notify, valid, SOURCES)


def ensure_lid(notify):
    return ensure_file(LID_NAME, notify, valid_lid, LID_SOURCES)


def ensure_file(name, notify, validator, sources):
    target = CACHE / name
    with LOCK:
        if validator(target):
            return target
        CACHE.mkdir(parents=True, exist_ok=True)
        for base in sources:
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
                                notify(.04, f"Downloading {name} | {f.tell()/1048576:.1f} MiB")
                    if not validator(tmp):
                        raise ValueError("Invalid or incompatible model file")
                    tmp.replace(target)
                    return target
                except (requests.RequestException, ValueError) as exc:
                    error = str(exc)
        raise RuntimeError(f"Could not load {name}. {error}")

