"""Registry pull checks (no network: the artefacts are already in place, so nothing is downloaded)."""
import hashlib
import json

import pytest

from northfield.ops import registry


def _layout(tmp_path, monkeypatch, run_sha, manifest_sha, panel=b"panel-bytes"):
    bundle, fc, pnl = tmp_path / "bundle" / "m", tmp_path / "fc", tmp_path / "panel.parquet"
    bundle.mkdir(parents=True), fc.mkdir()
    (bundle / "manifest.json").write_text(json.dumps({"model": "m", "created_utc": "2026-12-29", "data_sha256": manifest_sha}))
    (bundle / "mean.txt").write_text("x")
    (fc / "run_11604.json").write_text(json.dumps({"model": {"data_sha256": run_sha}}))
    pnl.write_bytes(panel)
    for k, v in (("NORTHFIELD_BUNDLE", bundle), ("NORTHFIELD_FORECASTS", fc), ("NORTHFIELD_PANEL", pnl)):
        monkeypatch.setenv(k, str(v))
    return hashlib.sha256(panel).hexdigest()


def test_lite_pull_accepts_matching_run(tmp_path, monkeypatch, capsys):
    _layout(tmp_path, monkeypatch, "a" * 64, "a" * 64)
    registry.pull("u/r", tmp_path, lite=True)
    assert "registry ok (lite)" in capsys.readouterr().out


def test_run_from_another_model_is_refused(tmp_path, monkeypatch):
    _layout(tmp_path, monkeypatch, "b" * 64, "a" * 64)
    with pytest.raises(SystemExit, match="not produced by this model"):
        registry.pull("u/r", tmp_path, lite=True)


def test_full_pull_checks_panel_fingerprint(tmp_path, monkeypatch):
    sha = _layout(tmp_path, monkeypatch, "c" * 64, "c" * 64)
    with pytest.raises(SystemExit, match="panel fingerprint"):
        registry.pull("u/r", tmp_path, lite=False)


def test_full_pull_accepts_the_right_panel(tmp_path, monkeypatch, capsys):
    sha = hashlib.sha256(b"panel-bytes").hexdigest()
    _layout(tmp_path, monkeypatch, sha, sha)
    registry.pull("u/r", tmp_path, lite=False)
    assert "registry ok (full)" in capsys.readouterr().out
