"""Small, dependency-free HTTP download helper with an on-disk cache."""

from __future__ import annotations

import io
import logging
import urllib.request
import zipfile
from pathlib import Path

log = logging.getLogger(__name__)

USER_AGENT = "momentum-timing/0.1 (research code)"


def fetch(url: str, timeout: float = 60.0) -> bytes:
    """Download ``url`` and return the response body."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def cached_text(url: str, path: Path, refresh: bool = False, unzip: bool = False) -> str:
    """Return the text at ``url``, downloading to ``path`` only if it is not cached.

    Args:
        url: source URL.
        path: cache file (created with parent directories).
        refresh: force a new download.
        unzip: the URL serves a zip archive containing a single text file.
    """
    if path.exists() and not refresh:
        return path.read_text(encoding="utf-8")
    log.info("downloading %s", url)
    body = fetch(url)
    if unzip:
        with zipfile.ZipFile(io.BytesIO(body)) as zf:
            body = zf.read(zf.namelist()[0])
    text = body.decode("latin-1").replace("\r\n", "\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))  # bytes: no platform newline translation
    return text
