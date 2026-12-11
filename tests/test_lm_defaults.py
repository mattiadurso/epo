"""EPOLM passes the script settings to EPO when they are omitted."""

from unittest.mock import MagicMock, Mock

import pytest
import torch

from epo.epo import EPO
from epo.epolm import EPOLM


@pytest.fixture()
def epo_init(monkeypatch):
    init = Mock(side_effect=RuntimeError("reached EPO.__init__"))
    monkeypatch.setattr(EPO, "__init__", init)
    return init


@pytest.mark.parametrize("from_ff", [False, True])
@pytest.mark.parametrize("override", [False, True])
def test_epolm_passes_defaults_and_explicit_overrides(epo_init, from_ff, override):
    settings = (
        dict(backend="torch", fuse_reduction=False, use_amp=False)
        if override
        else dict(backend="triton", fuse_reduction=True, use_amp=False)
    )
    kwargs = settings if override else {}

    with pytest.raises(RuntimeError, match=r"reached EPO\.__init__"):
        if from_ff:
            data = {"0/a.png": {"image": torch.zeros(3, 8, 8)}}
            EPOLM.from_ff(data, device="cpu", **kwargs)
        else:
            EPOLM("sparse", "images", "depths.pth", device="cpu", **kwargs)

    assert {key: epo_init.call_args.kwargs.get(key) for key in settings} == settings


def test_amp_defaults_off_without_cuda(epo_init, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match=r"reached EPO\.__init__"):
        EPOLM()

    assert epo_init.call_args.kwargs["use_amp"] is False


@pytest.mark.parametrize(("device", "index"), [("cuda", 0), ("cuda:2", 2)])
@pytest.mark.parametrize(
    ("supported", "override", "expected"),
    [
        (False, None, False),
        (True, None, True),
        (False, True, True),
        (True, False, False),
    ],
)
def test_amp_defaults_to_selected_cuda_capability(
    epo_init, monkeypatch, device, index, supported, override, expected
):
    monkeypatch.setenv("EPO_KERNELS", "torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    select_device = MagicMock()
    supports_bf16 = Mock(return_value=supported)
    monkeypatch.setattr(torch.cuda, "device", select_device)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", supports_bf16)
    kwargs = {} if override is None else {"use_amp": override}

    with pytest.raises(RuntimeError, match=r"reached EPO\.__init__"):
        EPOLM(device=device, **kwargs)

    assert epo_init.call_args.kwargs["use_amp"] is expected
    if override is None:
        select_device.assert_called_once_with(index)
        supports_bf16.assert_called_once_with()
    else:
        select_device.assert_not_called()
        supports_bf16.assert_not_called()
