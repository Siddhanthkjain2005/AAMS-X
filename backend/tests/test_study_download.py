"""Test pinned transfers entirely with local fixtures and HTTPX's mock transport."""

import hashlib
import logging
import traceback

import httpx
import pytest

from scripts.tsrd_study import download as source

NAME = "stare/train_stare/config_1287.h5"
TOKEN = "hf_test_only_dummy"
SIGNED = "https://cas-bridge.xethub.hf.co/data?signature=private-value"
CONTENT = b"unit test"
SPEC = {"sha256": hashlib.sha256(CONTENT).hexdigest(), "size": len(CONTENT)}


@pytest.fixture
def offline(monkeypatch):
    requests, responses, waits = [], [], []

    def handle(request):
        requests.append(request)
        result = responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(httpx, "HTTPTransport", lambda **kwargs: httpx.MockTransport(handle))
    monkeypatch.setattr(source, "sleep", waits.append)
    return requests, responses, waits


def test_download_is_pinned_and_redirect_does_not_get_the_token(tmp_path, offline):
    requests, responses, _ = offline
    responses.extend(
        [httpx.Response(302, headers={"Location": SIGNED}), httpx.Response(200, content=CONTENT)]
    )
    dest = tmp_path / "dir" / "file.h5"
    source.download(NAME, SPEC, TOKEN, dest)
    assert dest.read_bytes() == CONTENT
    first, second = requests
    assert str(first.url) == (
        "https://huggingface.co/datasets/alan-turing-institute/turing-synthetic-radar-dataset/"
        "resolve/112dd8866f5dff5b015438c26227f7fe152e54d1/stare/train_stare/config_1287.h5"
    )
    assert first.headers["authorization"] == f"Bearer {TOKEN}"
    assert str(second.url) == SIGNED
    assert "authorization" not in second.headers
    assert list(dest.parent.iterdir()) == [dest]


def test_verified_file_skips_http_and_corrupt_same_length_file_gets_replaced(tmp_path, offline):
    requests, responses, _ = offline
    dest = tmp_path / "file.h5"
    dest.write_bytes(CONTENT)
    source.download(NAME, SPEC, TOKEN, dest)
    assert not requests
    dest.write_bytes(CONTENT.upper())
    responses.append(httpx.Response(200, content=CONTENT))
    source.download("scan/test_scan/config_0.h5", SPEC, TOKEN, dest)
    assert len(requests) == 1
    assert dest.read_bytes() == CONTENT


@pytest.mark.parametrize("content", [CONTENT[:-1], CONTENT.upper(), CONTENT + b"!"])
def test_invalid_stream_preserves_existing_destination_and_cleans_up(tmp_path, offline, content):
    requests, responses, _ = offline
    responses.append(httpx.Response(200, content=content))
    dest = tmp_path / "file.h5"
    dest.write_bytes(b"previous")
    with pytest.raises(RuntimeError, match="size|checksum"):
        source.download(NAME, SPEC, TOKEN, dest)
    assert len(requests) == 1
    assert dest.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [dest]


@pytest.mark.parametrize(
    "name",
    [
        "../config_0.h5",
        "https://host/config_0.h5",
        "stare/train_scan/config_1.h5",
        "scan/test_scan/config_1.h5?other",
        "stare/train_stare/README.md",
    ],
)
def test_unrecognised_paths_are_rejected_before_http(tmp_path, offline, name):
    requests, _, _ = offline
    with pytest.raises(ValueError):
        source.download(name, SPEC, TOKEN, tmp_path / "file.h5")
    assert requests == []


def test_hub_reset_and_retry_after_are_respected_with_timeout_recovery(tmp_path, offline):
    requests, responses, waits = offline
    responses.extend(
        [
            httpx.Response(429, headers={"RateLimit": '"resolvers";r=0;t=45'}),
            httpx.Response(429, headers={"Retry-After": "33"}),
            httpx.ReadTimeout("fixture"),
            httpx.Response(200, content=CONTENT),
        ]
    )
    dest = tmp_path / "file.h5"
    source.download("stare/val_stare/config_3.h5", SPEC, TOKEN, dest)
    assert len(requests) == 4
    assert waits[:2] == [45, 33]
    assert len(waits) == 3 and waits[2] > 0
    assert dest.read_bytes() == CONTENT


@pytest.mark.parametrize("status", [403, 503, None])
def test_failure_and_traceback_exclude_signed_urls_and_credentials(tmp_path, offline, caplog, status):
    requests, responses, _ = offline
    caplog.set_level(logging.INFO)
    for _ in range(15):
        responses.append(httpx.Response(302, headers={"location": SIGNED}))
        if status:
            responses.append(httpx.Response(status, text=TOKEN))
        else:
            responses.append(httpx.ReadTimeout(f"{TOKEN} {SIGNED}"))
    with pytest.raises(RuntimeError) as error:
        source.download(NAME, SPEC, TOKEN, tmp_path / "file.h5")
    message = "".join(traceback.format_exception(error.value)) + caplog.text
    assert all(value not in message for value in (TOKEN, "private-value", "https://"))
    assert error.value.__context__ is error.value.__cause__ is None
    assert len(requests) == 2 if status == 403 else 2 < len(requests) < 30
    assert not list(tmp_path.iterdir())


def test_secret_redirect_headers_are_hidden_even_when_wire_debug_is_enabled(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)
    wire = logging.getLogger("httpcore.http11")

    def handle(request):
        wire.debug("receive_response_headers.complete location=%s", SIGNED)
        return httpx.Response(302, headers={"location": "http://huggingface.co/file"})

    monkeypatch.setattr(httpx, "HTTPTransport", lambda **kwargs: httpx.MockTransport(handle))
    with pytest.raises(RuntimeError, match="redirect"):
        source.download(NAME, SPEC, TOKEN, tmp_path / "file.h5")
    wire.debug("outside the transfer")
    assert "private-value" not in caplog.text
    assert "outside the transfer" in caplog.text


def test_partial_stream_interruption_discards_tempfile_and_retries_from_zero(tmp_path, offline):
    requests, responses, _ = offline
    dest = tmp_path / "file.h5"
    payload = CONTENT * 130_000
    spec = {"sha256": hashlib.sha256(payload).hexdigest(), "size": len(payload)}

    def interrupted():
        yield payload[:-1]
        assert not dest.exists()
        raise httpx.ReadTimeout("test partial transfer")

    responses.extend([httpx.Response(200, content=interrupted()), httpx.Response(200, content=payload)])
    source.download(NAME, spec, TOKEN, dest)
    assert len(requests) == 2
    assert dest.read_bytes() == payload
    assert list(tmp_path.iterdir()) == [dest]
