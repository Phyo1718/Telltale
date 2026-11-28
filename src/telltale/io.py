from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

from telltale.schema import AnalysisResult, InjectedFault, RunMeta


def load_config(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text())


def save_run(
    df: pd.DataFrame, meta: RunMeta, faults: list[InjectedFault], path: str | Path
) -> None:
    """Writes <path> (parquet) and <path>.labels.json (meta + ground truth)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    labels = {"meta": meta.__dict__, "faults": [f.__dict__ for f in faults]}
    path.with_suffix(".labels.json").write_text(json.dumps(labels, indent=2))


def load_run(path: str | Path) -> tuple[pd.DataFrame, RunMeta]:
    path = Path(path)
    df = pd.read_parquet(path)
    labels = path.with_suffix(".labels.json")
    if labels.exists():
        meta = RunMeta(**json.loads(labels.read_text())["meta"])
    else:
        meta = RunMeta(id=path.stem, title=path.stem, source="real")
    return df, meta


def save_result(df: pd.DataFrame, result: AnalysisResult, out_dir: str | Path) -> None:
    """Precomputed inputs for the app: <id>.parquet + <id>.result.json."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dir / f"{result.meta.id}.parquet", index=False)
    (out_dir / f"{result.meta.id}.result.json").write_text(json.dumps(result.to_dict()))


def load_result(path: str | Path) -> AnalysisResult:
    return AnalysisResult.from_dict(json.loads(Path(path).read_text()))


def save_model(bundle, path: str | Path) -> None:
    import joblib

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path, compress=3)


def load_model(path: str | Path):
    import joblib

    return joblib.load(path)
