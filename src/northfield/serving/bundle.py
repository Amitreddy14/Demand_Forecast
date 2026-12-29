"""A model bundle: the five LightGBM boosters, the interval calibration and the manifest.

The bundle is written once by scripts/export_model.py and only read afterwards. Loading checks that
every file is present and that each booster expects exactly the feature list in the manifest, so a
forecast can never be produced by a model that does not match the code building its inputs.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb

QUANTILES = ("q05", "q10", "q90", "q95")
REQUIRED = ("manifest.json", "calibration.json", "mean.txt") + tuple(f"{q}.txt" for q in QUANTILES)


class BundleError(RuntimeError):
    """The bundle folder is incomplete or does not match the feature code."""


@dataclass(frozen=True)
class ModelBundle:
    path: Path
    manifest: dict
    calibration: dict            # {"0.8": {group: Q}, "0.9": {...}}
    mean: lgb.Booster
    quantiles: dict              # {"q05": Booster, ...}

    @classmethod
    def load(cls, path: str | Path) -> "ModelBundle":
        path = Path(path)
        missing = [f for f in REQUIRED if not (path / f).exists()]
        if missing:
            raise BundleError(f"model bundle {path} is missing {', '.join(missing)}")
        manifest = json.loads((path / "manifest.json").read_text())
        calibration = json.loads((path / "calibration.json").read_text())
        mean = lgb.Booster(model_file=str(path / "mean.txt"))
        quantiles = {q: lgb.Booster(model_file=str(path / f"{q}.txt")) for q in QUANTILES}
        expected = list(manifest["features"])
        for name, b in [("mean", mean), *quantiles.items()]:
            if b.feature_name() != expected:
                raise BundleError(f"booster {name} expects different features than the manifest lists")
        for level in ("0.8", "0.9"):
            if "_all" not in calibration.get(level, {}):
                raise BundleError(f"calibration.json has no overall factor for level {level}")
        return cls(path, manifest, calibration, mean, quantiles)

    @property
    def name(self) -> str:
        return self.manifest["model"]

    @property
    def version(self) -> str:
        """Model name + training date + data fingerprint: changes whenever the model or its data does."""
        created = self.manifest["created_utc"][:10].replace("-", "")
        return f"{self.name}-{created}-{self.manifest['data_sha256'][:8]}"

    def info(self) -> dict:
        m = self.manifest
        check = m.get("reproducibility_check") or {}
        return {"model": self.name, "version": self.version, "created_utc": m["created_utc"],
                "forecast_origin_week": m["forecast_origin_week"], "horizons": m["horizons"],
                "n_features": len(m["features"]), "data_sha256": m["data_sha256"],
                "trees_mean_model": m["num_boost_round"], "interval_levels": list(m["interval_levels"]),
                "reproducibility_check": check.get("verdict"), "versions": m["versions"]}
