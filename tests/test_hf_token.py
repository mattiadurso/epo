"""Gated Hugging Face weights: the token is asked once on a terminal."""

from __future__ import annotations

import os
import sys

import httpx
import huggingface_hub
import pytest
from huggingface_hub.errors import GatedRepoError

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from epo.wrapper import base_wrapper

URL = "https://huggingface.co/org/model/resolve/main/weights.pt"


def _gated(monkeypatch, opens_with, tty=True, typed="hf_typed"):
    """A hub whose download needs the token ``opens_with``; returns the log."""
    log = {"token": None, "calls": 0}

    def download(repo_id, filename, **kw):
        log["calls"] += 1
        if log["token"] != opens_with:
            request = httpx.Request("GET", URL)
            response = httpx.Response(401, request=request)
            raise GatedRepoError("gated", response=response)
        return f"/cache/{repo_id}/{filename}"

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(huggingface_hub, "login", lambda token: log.update(token=token))
    monkeypatch.setattr(base_wrapper.sys.stdin, "isatty", lambda: tty, raising=False)
    monkeypatch.setattr(base_wrapper.getpass, "getpass", lambda prompt: typed)
    return log


def test_token_is_asked_stored_and_the_download_retried(monkeypatch, capsys):
    log = _gated(monkeypatch, opens_with="hf_typed")
    path = base_wrapper.BaseWrapper._download_weights(URL)
    assert path == "/cache/org/model/weights.pt"
    assert log == {"token": "hf_typed", "calls": 2}
    assert "hf_typed" not in capsys.readouterr().out  # never printed


@pytest.mark.parametrize(
    "kw", [{"tty": False}, {"typed": ""}, {"opens_with": "another token"}]
)
def test_no_usable_token_keeps_the_clear_error(monkeypatch, kw):
    _gated(monkeypatch, **{"opens_with": "hf_typed", **kw})
    with pytest.raises(RuntimeError, match="is gated: request access"):
        base_wrapper.BaseWrapper._download_weights(URL)
