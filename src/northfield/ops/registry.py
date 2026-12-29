"""Model registry on the Hugging Face Hub: a private dataset repo holding the run artefacts.

The Docker image carries code only. Model bundles, forecast runs and the weekly panel live in the
registry, versioned by git commits on the Hub, and a container pulls them at start-up. So a new
model is a registry upload plus a restart, never an image rebuild, and every running container
can say exactly which bundle it serves.

Registry layout (repo_type="dataset", private: the panel is derived from Kaggle M5 data, which is
not ours to republish):
    bundle/<model>/            mean.txt, q05..q95.txt, calibration.json, manifest.json
    forecasts/                 forecasts_<origin>.parquet, run_<origin>.json
    panel/weekly_panel_final.parquet

    python -m northfield.ops.registry push --repo <user>/northfield-registry     # from the laptop, once
    python -m northfield.ops.registry pull --repo <user>/northfield-registry     # in the container
    (with NORTHFIELD_ENABLE_SCENARIOS=false only the forecasts and the manifest are pulled: the lite host)
Authentication: the HF_TOKEN environment variable (a Space secret in production).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

MODEL = "lgbm_v4_final"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _paths(root: Path) -> dict[str, Path]:
    return {"bundle": Path(os.environ.get("NORTHFIELD_BUNDLE", root / "artifacts" / MODEL)),
            "forecasts": Path(os.environ.get("NORTHFIELD_FORECASTS", root / "artifacts" / "forecasts")),
            "panel": Path(os.environ.get("NORTHFIELD_PANEL", root / "data" / "processed" / "weekly_panel_final.parquet"))}


def push(repo: str, root: Path) -> None:
    from huggingface_hub import HfApi
    p = _paths(root)
    for k, v in p.items():
        if not v.exists():
            raise SystemExit(f"{k} not found at {v}")
    api = HfApi()
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=str(p["bundle"]),
                      path_in_repo=f"bundle/{p['bundle'].name}", commit_message=f"bundle {p['bundle'].name}")
    api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=str(p["forecasts"]),
                      path_in_repo="forecasts", commit_message="forecast runs")
    api.upload_file(repo_id=repo, repo_type="dataset", path_or_fileobj=str(p["panel"]),
                    path_in_repo=f"panel/{p['panel'].name}", commit_message="weekly panel")
    print(f"pushed bundle, forecasts and panel to https://huggingface.co/datasets/{repo} (private)")


def pull(repo: str, root: Path, revision: str | None = None, lite: bool = False) -> None:
    """Download what this container needs. lite=True (no what-if engine): forecasts + the model's
    manifest only (~15 MB); otherwise the full bundle and the panel, fingerprint-checked."""
    from huggingface_hub import snapshot_download
    p = _paths(root)
    name = p["bundle"].name
    need = {"forecasts": p["forecasts"], "manifest": p["bundle"] / "manifest.json"}
    if not lite:
        need |= {"bundle": p["bundle"] / "mean.txt", "panel": p["panel"]}
    if all(v.exists() for v in need.values()):
        print("artefacts already present; skipping download")
    else:
        tmp = root / "var" / "registry"
        patterns = ["forecasts/*", f"bundle/{name}/manifest.json"] if lite else \
            [f"bundle/{name}/*", "forecasts/*", f"panel/{p['panel'].name}"]
        snapshot_download(repo_id=repo, repo_type="dataset", revision=revision, local_dir=str(tmp), allow_patterns=patterns)
        moves = [(tmp / "forecasts", p["forecasts"]), (tmp / "bundle" / name, p["bundle"])]
        if not lite:
            moves.append((tmp / "panel" / p["panel"].name, p["panel"]))
        for src, dst in moves:
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                src.rename(dst)
    manifest = json.loads((p["bundle"] / "manifest.json").read_text())
    runs = sorted(p["forecasts"].glob("run_*.json"))
    if not runs:
        raise SystemExit("the registry has no forecast run")
    run_sha = json.loads(runs[-1].read_text())["model"]["data_sha256"]
    if run_sha != manifest["data_sha256"]:
        raise SystemExit("the forecast run was not produced by this model bundle")
    if not lite:   # the panel must be the exact file the bundle was trained on
        got = _sha256(p["panel"])
        if got != manifest["data_sha256"]:
            raise SystemExit(f"panel fingerprint {got[:12]} does not match the bundle's {manifest['data_sha256'][:12]}")
    print(f"registry ok ({'lite' if lite else 'full'}): bundle {manifest['model']} trained {manifest['created_utc']}, "
          f"data {manifest['data_sha256'][:12]}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m northfield.ops.registry")
    ap.add_argument("action", choices=["push", "pull"])
    ap.add_argument("--repo", default=os.environ.get("NORTHFIELD_REGISTRY"))
    ap.add_argument("--revision", default=os.environ.get("NORTHFIELD_REGISTRY_REVISION"))
    ap.add_argument("--root", default=os.environ.get("NORTHFIELD_HOME", str(Path.cwd())))
    a = ap.parse_args(argv)
    if not a.repo:
        sys.exit("give --repo <user>/<name> or set NORTHFIELD_REGISTRY")
    lite = os.environ.get("NORTHFIELD_ENABLE_SCENARIOS", "true").strip().lower() in {"0", "false", "no", "off"}
    if a.action == "push":
        push(a.repo, Path(a.root))
    else:
        pull(a.repo, Path(a.root), a.revision, lite=lite)


if __name__ == "__main__":
    main()
