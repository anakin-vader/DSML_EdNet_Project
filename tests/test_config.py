import pytest

from ednet_risk import config


def test_default_config_loads():
    cfg = config.load_config()
    t = cfg["target"]
    assert (t["observation_days"], t["horizon_days"], t["min_events"], t["min_active_days"]) == (7, 30, 5, 2)  # locked
    assert t["timestamps_shared_clock"] is True and t["shared_clock_status"] == "working_assumption"
    assert abs(sum(cfg["split"][k] for k in ("train", "val", "test")) - 1.0) < 1e-9


def test_zip_path_requires_env(monkeypatch):
    monkeypatch.delenv("EDNET_ZIP", raising=False)
    with pytest.raises(RuntimeError):
        config.zip_path()
