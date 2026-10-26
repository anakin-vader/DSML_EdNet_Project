import pytest

from ednet_risk import config


def test_default_config_loads():
    cfg = config.load_config()
    assert cfg["target"]["observation_days"] > 0
    assert cfg["target"]["timestamps_shared_clock"] is None  # unverified until clock test
    assert abs(sum(cfg["split"][k] for k in ("train", "val", "test")) - 1.0) < 1e-9


def test_zip_path_requires_env(monkeypatch):
    monkeypatch.delenv("EDNET_ZIP", raising=False)
    with pytest.raises(RuntimeError):
        config.zip_path()
