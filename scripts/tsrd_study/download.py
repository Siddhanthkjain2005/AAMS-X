"""Integrity-checked HDF5 transfers for the offline study."""

import hashlib
import logging
import re
from contextlib import closing, contextmanager
from email.utils import parsedate_to_datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import get_ident
from time import sleep, time

import httpx

REPO = "alan-turing-institute/turing-synthetic-radar-dataset"
REVISION = "112dd8866f5dff5b015438c26227f7fe152e54d1"
_PATH = re.compile(r"(stare|scan)/(?:train|val|test)_\1/config_[0-9]+\.h5")
_TIMEOUT = httpx.Timeout(120, connect=20).as_dict()
_ATTEMPTS = 5


@contextmanager
def _private_transfer():
    # HTTP core's DEBUG traces include raw Location headers with signed URLs.
    # Only suppress this thread's transport traces for the duration of the request.
    thread = get_ident()
    loggers = [logging.getLogger(name) for name in ("httpcore.http11", "httpcore.connection")]

    def other_threads(record):
        return record.thread != thread

    for logger in loggers:
        logger.addFilter(other_threads)
    try:
        yield
    finally:
        for logger in loggers:
            logger.removeFilter(other_threads)


def _delay(headers: httpx.Headers, fallback: float) -> float:
    value = headers.get("Retry-After", "")
    if value.isdigit():
        return int(value)
    if value:
        try:
            return max(0, parsedate_to_datetime(value).timestamp() - time())
        except (ValueError, TypeError, OverflowError):
            pass
    reset = re.search(r"(?:^|;)\s*t=(\d+)", headers.get("RateLimit", ""))
    if reset:
        return int(reset[1])
    seconds = headers.get("RateLimit-Reset", "")
    if seconds.isdigit():
        return int(seconds)
    epoch = headers.get("X-RateLimit-Reset", "")
    if epoch.isdigit():
        return max(0, int(epoch) - time())
    return fallback


def _save(response: httpx.Response, dest: Path, size: int, expected: str) -> str | None:
    digest = hashlib.sha256()
    temp = NamedTemporaryFile(dir=dest.parent, suffix=".part", delete=False)
    path = Path(temp.name)
    try:
        with temp:
            for chunk in response.iter_bytes(chunk_size=1024 * 1024):
                if temp.tell() + len(chunk) > size:
                    return "Downloaded file exceeds expected size"
                temp.write(chunk)
                digest.update(chunk)
            if temp.tell() != size:
                return "Downloaded file size mismatch"
            if digest.hexdigest() != expected:
                return "Downloaded file checksum mismatch"
        path.replace(dest)
        return None
    finally:
        path.unlink(missing_ok=True)


def _attempt(
    name: str, token: str, dest: Path, size: int, expected: str, backoff: int
) -> tuple[str | None, float | None]:
    url = httpx.URL(f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{name}")
    # Client-level request logs include signed URLs. Use the streaming transport
    # directly and build fresh headers for each allowed HTTPS redirect.
    with _private_transfer(), httpx.HTTPTransport() as transport:
        for _ in range(6):
            if (
                url.scheme != "https"
                or url.port is not None
                or url.userinfo
                or not (url.host == "huggingface.co" or url.host.endswith((".hf.co", ".huggingface.co")))
            ):
                return "Rejected download redirect", None
            headers = {"Authorization": f"Bearer {token}"} if url.host == "huggingface.co" else {}
            request = httpx.Request("GET", url, headers=headers, extensions={"timeout": _TIMEOUT})
            with closing(transport.handle_request(request)) as response:
                if response.has_redirect_location:
                    url = url.join(response.headers["Location"])
                    continue
                status = response.status_code
                if status == 200:
                    return _save(response, dest, size, expected), None
                retry = status in (408, 429) or 500 <= status <= 599
                return f"Download HTTP {status}", _delay(response.headers, backoff) if retry else None
    return "Too many download redirects", None


def download(name: str, spec: dict, token: str, dest: Path) -> None:
    """Fetch one pinned file, replacing any stale destination only after verification."""
    if not _PATH.fullmatch(name):
        raise ValueError("Invalid dataset path")
    size, expected = spec.get("size"), spec.get("sha256")
    if (
        type(size) is not int
        or size < 1
        or not isinstance(expected, str)
        or not re.fullmatch("[a-f0-9]{64}", expected)
    ):
        raise ValueError("Invalid pinned file metadata")
    if dest.is_file() and dest.stat().st_size == size:
        with dest.open("rb") as existing:
            if hashlib.file_digest(existing, "sha256").hexdigest() == expected:
                return
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(_ATTEMPTS):
        backoff = 2**attempt
        try:
            error, delay = _attempt(name, token, dest, size, expected, backoff)
        except httpx.TransportError:
            error, delay = "Dataset transfer interrupted", backoff
        except Exception:
            # All transport and parsing exceptions may include signed URLs or headers.
            error, delay = "Dataset transfer failed", None
        if not error:
            return
        if delay is None or attempt + 1 == _ATTEMPTS:
            break
        sleep(delay)
    # Raise outside the handler so even the exception context cannot reveal credentials.
    raise RuntimeError(error) from None
