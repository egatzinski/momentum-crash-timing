"""Small, dependency-free HTTP download helper with an on-disk cache."""

from __future__ import annotations

import io
import logging
import urllib.request
import zipfile
from collections.abc import Callable
from http.client import HTTPException
from pathlib import Path

log = logging.getLogger(__name__)


def fetch(url: str, timeout: float = 60.0) -> bytes:
    """Download ``url`` and return the response body.

    Python's default User-Agent is kept on purpose: FRED never answers some custom ones.

    Raises:
        OSError: naming the URL, if the download fails.
    """
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.read()
    except (OSError, HTTPException) as exc:
        raise OSError(f"could not download {url}: {exc}") from exc


def cached_table[T](
    url: str, path: Path, parse: Callable[[str], T], refresh: bool = False, unzip: bool = False
) -> T:
    """Return the parsed text at ``url``, downloading to ``path`` only if it is not cached.

    A download is cached only once ``parse`` accepts it, so an error page never replaces a
    good file.

    Args:
        url: source URL.
        path: cache file (created with parent directories).
        parse: turns the text into data and raises if the text is not what was expected.
        refresh: force a new download.
        unzip: the URL serves a zip archive containing a single text file.

    Raises:
        OSError: if the download fails.
        ValueError: if the server returns something that cannot be parsed.
    """
    if path.exists() and not refresh:
        return parse(path.read_text(encoding="utf-8"))
    log.info("downloading %s", url)
    body = fetch(url)
    try:
        if unzip:
            with zipfile.ZipFile(io.BytesIO(body)) as zf:
                body = zf.read(zf.namelist()[0])
        text = body.decode("latin-1").replace("\r\n", "\n")
        table = parse(text)
    except (ValueError, LookupError, zipfile.BadZipFile) as exc:
        raise ValueError(f"unexpected content from {url}: {exc}") from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))  # bytes: no platform newline translation
    return table
