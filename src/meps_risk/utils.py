"""Small I/O helpers shared by every stage."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

_START = time.time()


def log(*parts) -> None:
    print(f"[{time.time() - _START:7.1f}s]", *parts, flush=True)


def _default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (Path, pd.Timestamp)):
        return str(obj)
    raise TypeError(f"Not JSON serialisable: {type(obj)}")


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_default))


def read_json(path: Path):
    return json.loads(Path(path).read_text())


def save_table(df: pd.DataFrame, path: Path, index: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index)
    return path


def save_fig(fig, path: Path, dpi: int = 180) -> None:
    import matplotlib.pyplot as plt
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
