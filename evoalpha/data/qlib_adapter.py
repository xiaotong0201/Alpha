"""CSI300 real-data loader via pyqlib.

Returns the same shape contract as ``data/synthetic.py``:
    X: (T, N, F) float64 panel features
    y: (T, N) float64 forward returns
    feature_names: list of F feature identifiers

Splits are returned as three *separate* panels (train / valid / test); they are
never concatenated.  Universe is fixed-N with NaN for names outside the index on
a given day (no forward-fill).

If pyqlib or its on-disk data are unavailable, loaders raise a clear error with
setup instructions rather than failing obscurely.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .synthetic import FEATURES

__all__ = [
    "FEATURES",
    "PanelData",
    "SplitPanels",
    "DataConfig",
    "QlibNotAvailableError",
    "check_qlib_available",
    "compute_forward_returns",
    "frames_to_panel",
    "split_panel",
    "load_splits",
    "load_horizon_panels",
    "make_mock_panel",
    "business_days",
]

QLIB_SETUP_URL = "https://github.com/microsoft/qlib#data-preparation"
QLIB_CN_DATA_CMD = (
    "python -m qlib.run.get_data qlib_data --target_dir ~/.qlib/qlib_data/cn_data "
    "--region cn"
)
QLIB_CN_DATA_ROLLING_CMD = (
    "PYTHONPATH=vendor/AlphaSAGE/src python scripts/build_cn_data_rolling.py"
)
_REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve_provider_uri(provider_uri: str) -> str:
    """Expand ~ and resolve repo-relative paths (e.g. data/qlib_data/cn_data_rolling)."""
    expanded = os.path.expanduser(provider_uri)
    path = Path(expanded)
    if not path.is_absolute():
        path = (_REPO_ROOT / path).resolve()
    return str(path)


class QlibNotAvailableError(RuntimeError):
    """Raised when pyqlib or its data cannot be used."""


def business_days(start: str, n_days: int) -> np.ndarray:
    """``n_days`` business days from ``start`` as ``datetime64[D]`` (no pandas)."""
    start64 = np.datetime64(start, "D")
    return np.busday_offset(start64, np.arange(n_days), roll="forward")


def _as_day_array(dates: Sequence) -> np.ndarray:
    """Normalize calendar labels to ``datetime64[D]``."""
    return np.asarray(dates, dtype="datetime64[D]")


@dataclass
class PanelData:
    """Single-period panel; mirrors ``SyntheticPanel`` minus oracle_ic."""

    X: np.ndarray                    # (T, N, F) float64
    y: np.ndarray                    # (T, N) float64 forward returns
    feature_names: List[str]
    dates: np.ndarray = field(
        default_factory=lambda: np.array([], dtype="datetime64[D]")
    )
    instruments: List[str] = field(default_factory=list)


@dataclass
class SplitPanels:
    """Train / valid / test panels - never concatenate these."""

    train: PanelData
    valid: PanelData
    test: PanelData
    horizon: int = 1


@dataclass
class DataConfig:
    market: str = "csi300"
    provider_uri: str = "~/.qlib/qlib_data/cn_data"
    region: str = "cn"
    start: str = "2008-01-01"
    end: str = "2022-12-31"
    horizon: int = 1
    horizons: Tuple[int, ...] = (1, 5, 10, 20)
    train_end: str = "2019-12-31"
    valid_end: str = "2020-06-30"  # cn_data v1 ends ~2020-09; test = 2020 H2
    cache_dir: str = "data_cache/csi300"
    feature_names: Tuple[str, ...] = tuple(FEATURES)

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "DataConfig":
        try:
            import yaml  # optional; tests can construct DataConfig directly
        except ImportError:
            raise QlibNotAvailableError(
                "PyYAML is required to load config files. "
                f"Install with: pip install pyyaml"
            ) from None
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        return cls(**{k: v for k, v in raw.items() if k in cls.__dataclass_fields__})


def check_qlib_available(provider_uri: Optional[str] = None) -> Tuple[bool, str]:
    """Return (ok, message).  Message explains the fix when ok is False."""
    try:
        import qlib  # noqa: F401
    except ImportError:
        return False, (
            "pyqlib is not installed.  Install with:\n"
            "  pip install pyqlib\n"
            f"Then download CN market data:\n  {QLIB_CN_DATA_CMD}\n"
            f"Docs: {QLIB_SETUP_URL}"
        )
    if provider_uri is not None:
        uri = _resolve_provider_uri(provider_uri)
        if not os.path.isdir(uri):
            hint = (
                f"Build cn_data_rolling with:\n  {QLIB_CN_DATA_ROLLING_CMD}\n"
                if "cn_data_rolling" in provider_uri
                else f"Download with:\n  {QLIB_CN_DATA_CMD}\n"
            )
            return False, (
                f"qlib data directory not found at {uri}.\n"
                f"{hint}"
                f"Docs: {QLIB_SETUP_URL}"
            )
    return True, "ok"


def compute_forward_returns(close: np.ndarray, horizon: int) -> np.ndarray:
    """Forward simple returns: y[t] = close[t+h]/close[t] - 1."""
    if horizon <= 0:
        raise ValueError(f"horizon must be positive, got {horizon}")
    T, N = close.shape
    y = np.full((T, N), np.nan, dtype=np.float64)
    c0 = close[:-horizon]
    c1 = close[horizon:]
    with np.errstate(invalid="ignore", divide="ignore"):
        out = c1 / c0 - 1.0
    bad = ~np.isfinite(c0) | (np.abs(c0) < 1e-12) | ~np.isfinite(c1)
    out = np.where(bad, np.nan, out)
    y[:-horizon] = out
    return y


def _slice_panel(panel: PanelData, mask: np.ndarray) -> PanelData:
    idx = np.where(mask)[0]
    return PanelData(
        X=panel.X[idx].copy(),
        y=panel.y[idx].copy(),
        feature_names=list(panel.feature_names),
        dates=panel.dates[mask],
        instruments=list(panel.instruments),
    )


def split_panel(panel: PanelData,
                train_end: str = "2019-12-31",
                valid_end: str = "2020-06-30") -> SplitPanels:
    """Split a single panel into train / valid / test by calendar dates."""
    dates = _as_day_array(panel.dates)
    t_end = np.datetime64(train_end, "D")
    v_end = np.datetime64(valid_end, "D")
    train_m = dates <= t_end
    valid_m = (dates > t_end) & (dates <= v_end)
    test_m = dates > v_end
    if not train_m.any() or not valid_m.any() or not test_m.any():
        raise ValueError(
            f"empty split: train={train_m.sum()} valid={valid_m.sum()} "
            f"test={test_m.sum()} over {len(dates)} days"
        )
    return SplitPanels(
        train=_slice_panel(panel, train_m),
        valid=_slice_panel(panel, valid_m),
        test=_slice_panel(panel, test_m),
    )


def frames_to_panel(
    feature_cube: np.ndarray,
    dates: Sequence,
    instruments: Sequence[str],
    feature_names: Sequence[str],
    horizon: int,
    membership: Optional[np.ndarray] = None,
) -> PanelData:
    """Build a ``PanelData`` from pre-shaped arrays (used by qlib loader & tests).

    Parameters
    ----------
    feature_cube : (T, N, F) float array of raw features (NaN outside universe).
    dates : length-T date index.
    instruments : length-N fixed instrument ordering.
    feature_names : length-F names (must include ``close`` for target construction).
    horizon : forward-return horizon in trading days.
    membership : optional (T, N) bool; when given, features/targets are forced
        to NaN where membership is False (simulates daily index membership).
    """
    X = np.asarray(feature_cube, dtype=np.float64)
    if X.ndim != 3:
        raise ValueError(f"feature_cube must be (T,N,F), got {X.shape}")
    if "close" not in feature_names:
        raise ValueError("feature_names must include 'close'")
    if membership is not None:
        m = membership.astype(bool)
        X = np.where(m[:, :, None], X, np.nan)
    close_idx = list(feature_names).index("close")
    y = compute_forward_returns(X[:, :, close_idx], horizon)
    if membership is not None:
        y = np.where(m, y, np.nan)
    return PanelData(
        X=X,
        y=y,
        feature_names=list(feature_names),
        dates=_as_day_array(dates),
        instruments=list(instruments),
    )


def _qlib_df_to_arrays(
    df: pd.DataFrame,
    instruments: List[str],
    feature_names: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert qlib MultiIndex frame -> (T,N,F) cube + dates + membership."""
    if not isinstance(df.index, pd.MultiIndex):
        raise ValueError("expected qlib MultiIndex (instrument, datetime) frame")
    raw_dates = df.index.get_level_values("datetime").unique().sort_values()
    dates = _as_day_array(raw_dates)
    T, N, F = len(dates), len(instruments), len(feature_names)
    inst_to_i = {inst: i for i, inst in enumerate(instruments)}
    date_to_i = {d: i for i, d in enumerate(dates)}

    X = np.full((T, N, F), np.nan, dtype=np.float64)
    membership = np.zeros((T, N), dtype=bool)

    col_map = {}
    for f in feature_names:
        for candidate in (f"${f}", f, f.upper()):
            if candidate in df.columns:
                col_map[f] = candidate
                break
        else:
            raise KeyError(f"feature {f!r} not in qlib frame columns {list(df.columns)}")

    for feat_i, feat in enumerate(feature_names):
        series = df[col_map[feat]]
        for (inst, dt), val in series.items():
            ti = date_to_i.get(np.datetime64(dt, "D"))
            ni = inst_to_i.get(inst)
            if ti is None or ni is None:
                continue
            if np.isfinite(val):
                X[ti, ni, feat_i] = float(val)
                membership[ti, ni] = True

    return X, dates, membership


def _load_from_qlib(cfg: DataConfig) -> PanelData:
    ok, msg = check_qlib_available(cfg.provider_uri)
    if not ok:
        raise QlibNotAvailableError(msg)

    import qlib
    from qlib.data import D

    uri = _resolve_provider_uri(cfg.provider_uri)
    qlib.init(provider_uri=uri, region=cfg.region)

    instruments = D.list_instruments(
        instruments=D.instruments(cfg.market),
        start_time=cfg.start,
        end_time=cfg.end,
        as_list=True,
    )
    if not instruments:
        raise QlibNotAvailableError(
            f"no instruments returned for market={cfg.market!r} "
            f"in [{cfg.start}, {cfg.end}]"
        )

    fields = [f"${f}" for f in cfg.feature_names]
    df = D.features(
        instruments,
        fields,
        start_time=cfg.start,
        end_time=cfg.end,
        freq="day",
    )
    if df is None or df.empty:
        raise QlibNotAvailableError(
            f"qlib returned empty features for {cfg.market} "
            f"[{cfg.start}, {cfg.end}].  Check data download."
        )

    X, dates, membership = _qlib_df_to_arrays(df, instruments, cfg.feature_names)
    return frames_to_panel(
        X, dates, instruments, cfg.feature_names, cfg.horizon, membership
    )


def _cache_paths(cfg: DataConfig) -> Dict[str, Path]:
    root = Path(cfg.cache_dir)
    tag = (
        f"{cfg.market}_h{cfg.horizon}_{cfg.start}_{cfg.end}_"
        f"tr{cfg.train_end}_va{cfg.valid_end}"
    )
    return {
        "root": root,
        "tag": root / tag,
        "meta": root / tag / "meta.json",
        "train": root / tag / "train.npz",
        "valid": root / tag / "valid.npz",
        "test": root / tag / "test.npz",
    }


def _save_npz(path: Path, panel: PanelData) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        X=panel.X,
        y=panel.y,
        feature_names=np.array(panel.feature_names, dtype=object),
        dates=_as_day_array(panel.dates),
        instruments=np.array(panel.instruments, dtype=object),
    )


def _load_npz(path: Path) -> PanelData:
    with np.load(path, allow_pickle=True) as z:
        return PanelData(
            X=z["X"].astype(np.float64),
            y=z["y"].astype(np.float64),
            feature_names=list(z["feature_names"]),
            dates=_as_day_array(z["dates"]),
            instruments=list(z["instruments"]),
        )


def load_splits(
    cfg: Optional[DataConfig] = None,
    *,
    config_path: Optional[Union[str, Path]] = None,
    use_cache: bool = True,
    force_refresh: bool = False,
) -> SplitPanels:
    """Load CSI300 train/valid/test panels.

    Parameters
    ----------
    cfg : explicit config; if None, ``config_path`` must be set.
    config_path : YAML config (see ``configs/data_csi300.yaml``).
    use_cache : read/write disk cache under ``cfg.cache_dir``.
    force_refresh : ignore cache and reload from qlib.
    """
    if cfg is None:
        if config_path is None:
            raise ValueError("provide cfg or config_path")
        cfg = DataConfig.from_yaml(config_path)

    paths = _cache_paths(cfg)
    if use_cache and not force_refresh and all(
        p.exists() for k, p in paths.items() if k in ("train", "valid", "test", "meta")
    ):
        return SplitPanels(
            train=_load_npz(paths["train"]),
            valid=_load_npz(paths["valid"]),
            test=_load_npz(paths["test"]),
            horizon=cfg.horizon,
        )

    full = _load_from_qlib(cfg)
    splits = split_panel(full, cfg.train_end, cfg.valid_end)
    splits.horizon = cfg.horizon

    if use_cache:
        paths["tag"].mkdir(parents=True, exist_ok=True)
        _save_npz(paths["train"], splits.train)
        _save_npz(paths["valid"], splits.valid)
        _save_npz(paths["test"], splits.test)
        meta = {k: v for k, v in asdict(cfg).items() if k != "horizons"}
        meta["horizons"] = list(cfg.horizons)
        paths["meta"].write_text(json.dumps(meta, indent=2))

    return splits


def load_horizon_panels(
    cfg: DataConfig,
    horizons: Optional[Sequence[int]] = None,
    **kwargs: Any,
) -> Dict[int, SplitPanels]:
    """Load splits for multiple forward-return horizons."""
    hs = tuple(horizons) if horizons is not None else cfg.horizons
    out: Dict[int, SplitPanels] = {}
    for h in hs:
        hcfg = DataConfig(**{**asdict(cfg), "horizon": int(h)})
        out[int(h)] = load_splits(hcfg, **kwargs)
    return out


# ---------------------------------------------------------------------------
# Mock panel for tests / offline development (no qlib required)
# ---------------------------------------------------------------------------

def make_mock_panel(
    *,
    start: str = "2018-01-01",
    n_days: int = 900,
    N: int = 50,
    seed: int = 0,
    horizon: int = 1,
) -> PanelData:
    """Synthetic CSI300-shaped panel with realistic calendar dates for splits."""
    rng = np.random.default_rng(seed)
    dates = business_days(start, n_days)
    T = len(dates)
    instruments = [f"INST{i:04d}" for i in range(N)]

    ret = rng.normal(0, 0.02, size=(T, N))
    close = 100 * np.exp(np.cumsum(ret, axis=0))
    spread = np.abs(rng.normal(0, 0.01, size=(T, N)))
    high = close * (1 + spread)
    low = close * (1 - spread)
    open_ = low + rng.random((T, N)) * (high - low)
    volume = np.exp(rng.normal(10, 1, size=(T, N)))
    vwap = close * (1 + rng.normal(0, 0.005, size=(T, N)))

    membership = rng.random((T, N)) > 0.08
    X = np.stack([open_, high, low, close, volume, vwap], axis=-1)
    return frames_to_panel(X, dates, instruments, FEATURES, horizon, membership)
