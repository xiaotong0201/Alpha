"""Optional batched GPU evaluator - numerically consistent with Expr.evaluate.

Drop-in replacement for ``eval.reward.Evaluator``: same ``evaluate(expr)``
signature and ``n_evals`` budget meter.  Falls back to CPU when CUDA is
unavailable.
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..expr.ast import Const, Expr, Feature, OpNode
from ..expr.ops import OP_REGISTRY, EPS
from . import metrics as M
from .reward import EvalResult

try:
    import torch
    _HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore
    _HAS_TORCH = False

_TORCH_EPS = 1e-8


def _t_scalar(x: "torch.Tensor", val: float) -> "torch.Tensor":
    return torch.tensor(val, device=x.device, dtype=x.dtype)


def _t_nanmean(x: "torch.Tensor", dim: int, keepdim: bool = False) -> "torch.Tensor":
    return torch.nanmean(x, dim=dim, keepdim=keepdim)


def _t_nanstd(x: "torch.Tensor", dim: int) -> "torch.Tensor":
    """Population std (ddof=0), NaN-aware; matches ``numpy.nanstd``."""
    mean = torch.nanmean(x, dim=dim, keepdim=True)
    var = torch.nanmean((x - mean) ** 2, dim=dim)
    return torch.sqrt(var)


def _t_nanmin(x: "torch.Tensor", dim: int) -> "torch.Tensor":
    fill = _t_scalar(x, float("inf"))
    return torch.min(torch.where(torch.isnan(x), fill, x), dim=dim).values


def _t_nanmax(x: "torch.Tensor", dim: int) -> "torch.Tensor":
    fill = _t_scalar(x, float("-inf"))
    return torch.max(torch.where(torch.isnan(x), fill, x), dim=dim).values


def _tensor_to_numpy(out: "torch.Tensor") -> np.ndarray:
    """Convert torch panel to float64 numpy without broken direct ``.numpy()``."""
    t = out.detach().cpu().contiguous()
    if t.dtype != torch.float64:
        t = t.to(torch.float64)
    buf = t.view(torch.uint8).numpy()
    return np.frombuffer(buf, dtype=np.float64).reshape(t.shape).copy()


def _t(x: "torch.Tensor", val: float) -> "torch.Tensor":
    return torch.full_like(x, val)


# ---------------------------------------------------------------------------
# torch op implementations (mirror expr/ops.py)
# ---------------------------------------------------------------------------

def _t_neg(x):
    return -x


def _t_abs(x):
    return torch.abs(x)


def _t_sign(x):
    out = torch.sign(x)
    return torch.where(torch.isnan(x), _t_scalar(x, float("nan")), out)


def _t_log(x):
    return torch.sign(x) * torch.log1p(torch.abs(x))


def _t_csrank(x: "torch.Tensor") -> "torch.Tensor":
    T, N = x.shape
    inf = torch.tensor(float("inf"), device=x.device, dtype=x.dtype)
    order = torch.argsort(torch.where(torch.isnan(x), inf, x), dim=1)
    ranks = torch.empty_like(x)
    idx = torch.arange(N, device=x.device, dtype=x.dtype)
    for t in range(T):
        ranks[t, order[t]] = idx
    valid = ~torch.isnan(x)
    cnt = valid.sum(dim=1, keepdim=True).to(x.dtype)
    cnt = torch.where(cnt <= 1, torch.tensor(float("nan"), device=x.device, dtype=x.dtype), cnt)
    out = ranks / (cnt - 1.0)
    return torch.where(valid, out, torch.tensor(float("nan"), device=x.device, dtype=x.dtype))


def _t_add(x, y):
    return x + y


def _t_sub(x, y):
    return x - y


def _t_mul(x, y):
    return x * y


def _t_div(x, y):
    denom = torch.where(torch.abs(y) < _TORCH_EPS, torch.tensor(float("nan"), device=y.device, dtype=y.dtype), y)
    out = x / denom
    return torch.where(torch.isfinite(out), out, torch.tensor(float("nan"), device=x.device, dtype=x.dtype))


def _rolling_view(x: "torch.Tensor", w: int) -> "torch.Tensor":
    # (T-w+1, w, N)
    T, N = x.shape
    if T < w:
        return x.new_empty((0, w, N))
    windows = x.unfold(0, w, 1)  # (T-w+1, N, w)
    return windows.permute(0, 2, 1)


def _pad_head(out: "torch.Tensor", w: int, T: int) -> "torch.Tensor":
    pad = torch.full((w - 1, out.shape[1]), float("nan"), device=out.device, dtype=out.dtype)
    res = torch.cat([pad, out], dim=0)
    assert res.shape[0] == T
    return res


def _t_ts_mean(x, w):
    v = _rolling_view(x, w)
    if v.numel() == 0:
        return torch.full_like(x, float("nan"))
    return _pad_head(_t_nanmean(v, dim=1), w, x.shape[0])


def _t_ts_std(x, w):
    v = _rolling_view(x, w)
    if v.numel() == 0:
        return torch.full_like(x, float("nan"))
    return _pad_head(_t_nanstd(v, dim=1), w, x.shape[0])


def _t_ts_max(x, w):
    v = _rolling_view(x, w)
    if v.numel() == 0:
        return torch.full_like(x, float("nan"))
    return _pad_head(_t_nanmax(v, dim=1), w, x.shape[0])


def _t_ts_min(x, w):
    v = _rolling_view(x, w)
    if v.numel() == 0:
        return torch.full_like(x, float("nan"))
    return _pad_head(_t_nanmin(v, dim=1), w, x.shape[0])


def _t_ts_delta(x, w):
    out = torch.full_like(x, float("nan"))
    out[w:] = x[w:] - x[:-w]
    return out


def _t_ts_rank(x, w):
    v = _rolling_view(x, w)
    if v.numel() == 0:
        return torch.full_like(x, float("nan"))
    last = v[:, -1:, :]
    lt = torch.nansum((v < last).to(x.dtype), dim=1)
    valid = torch.sum(~torch.isnan(v), dim=1).to(x.dtype)
    valid = torch.where(valid <= 1, torch.tensor(float("nan"), device=x.device, dtype=x.dtype), valid)
    return _pad_head(lt / (valid - 1.0), w, x.shape[0])


def _t_ts_corr(x, y, w):
    vx, vy = _rolling_view(x, w), _rolling_view(y, w)
    if vx.numel() == 0:
        return torch.full_like(x, float("nan"))
    mx = _t_nanmean(vx, dim=1, keepdim=True)
    my = _t_nanmean(vy, dim=1, keepdim=True)
    cov = _t_nanmean((vx - mx) * (vy - my), dim=1)
    sx = _t_nanstd(vx, dim=1)
    sy = _t_nanstd(vy, dim=1)
    denom = sx * sy
    bad = denom < _TORCH_EPS
    out = cov / torch.where(bad, torch.tensor(float("nan"), device=x.device, dtype=x.dtype), denom)
    out = torch.where(torch.isfinite(out), out, torch.tensor(float("nan"), device=x.device, dtype=x.dtype))
    return _pad_head(out, w, x.shape[0])


def _t_ts_cov(x, y, w):
    vx, vy = _rolling_view(x, w), _rolling_view(y, w)
    if vx.numel() == 0:
        return torch.full_like(x, float("nan"))
    mx = _t_nanmean(vx, dim=1, keepdim=True)
    my = _t_nanmean(vy, dim=1, keepdim=True)
    return _pad_head(_t_nanmean((vx - mx) * (vy - my), dim=1), w, x.shape[0])


_TORCH_FN: Dict[str, object] = {
    "neg": _t_neg,
    "abs": _t_abs,
    "sign": _t_sign,
    "log": _t_log,
    "csrank": _t_csrank,
    "add": _t_add,
    "sub": _t_sub,
    "mul": _t_mul,
    "div": _t_div,
    "ts_mean": _t_ts_mean,
    "ts_std": _t_ts_std,
    "ts_max": _t_ts_max,
    "ts_min": _t_ts_min,
    "ts_delta": _t_ts_delta,
    "ts_rank": _t_ts_rank,
    "ts_corr": _t_ts_corr,
    "ts_cov": _t_ts_cov,
}


class TorchEvaluator:
    """GPU-accelerated evaluator with identical public API to ``Evaluator``."""

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        cache_size: int = 200_000,
        sig_days: int = 32,
        seed: int = 0,
        device: Optional[str] = None,
    ):
        if not _HAS_TORCH:
            raise RuntimeError("torch is required for TorchEvaluator (pip install torch)")
        assert X.ndim == 3 and y.shape == X.shape[:2]
        self.X_np, self.y = X, y
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.X = torch.as_tensor(X, dtype=torch.float64, device=self.device)
        self._cache: "OrderedDict[str, EvalResult]" = OrderedDict()
        self._cache_size = cache_size
        rng = np.random.default_rng(seed)
        T = X.shape[0]
        self.sig_days = np.sort(rng.choice(T, size=min(sig_days, T), replace=False))
        self.n_evals = 0
        self.n_calls = 0

    def _evaluate_node(self, expr: Expr) -> "torch.Tensor":
        if isinstance(expr, Feature):
            return self.X[:, :, expr.idx]
        if isinstance(expr, Const):
            T, N, _ = self.X.shape
            return torch.full((T, N), float(expr.value), device=self.device, dtype=torch.float64)
        if isinstance(expr, OpNode):
            vals = [self._evaluate_node(a) for a in expr.args]
            fn = _TORCH_FN[expr.op.name]
            if expr.op.windowed:
                return fn(*vals, expr.window)
            return fn(*vals)
        raise TypeError(f"unsupported expr node: {type(expr)}")

    def _evaluate_values(self, expr: Expr) -> np.ndarray:
        with torch.no_grad():
            out = self._evaluate_node(expr)
        return _tensor_to_numpy(out)

    def evaluate(self, expr: Expr) -> EvalResult:
        key = expr.key()
        self.n_calls += 1
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        self.n_evals += 1
        try:
            vals = self._evaluate_values(expr)
            finite_frac = np.isfinite(vals).mean()
            per_day_std = np.nanstd(vals, axis=1)
            degenerate = (finite_frac < 0.5) or (np.nanmedian(per_day_std) < 1e-10)
            if degenerate:
                res = EvalResult(expr, vals, 0.0, 0.0, 0.0, 0.0, False, np.zeros(1))
            else:
                res = EvalResult(
                    expr, vals,
                    ic=abs(M.ic(vals, self.y)),
                    rank_ic=abs(M.rank_ic(vals, self.y)),
                    icir=abs(M.icir(vals, self.y)),
                    stability=M.stability(vals, self.y),
                    valid=True,
                    signature=M.signature(vals, self.sig_days),
                )
        except Exception:
            res = EvalResult(expr, np.zeros_like(self.y), 0.0, 0.0, 0.0, 0.0,
                             False, np.zeros(1))
        self._cache[key] = res
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return res


def assert_torch_numpy_consistent(
    X: np.ndarray,
    exprs: Sequence[Expr],
    atol: float = 1e-5,
) -> None:
    """Raise AssertionError if torch and numpy paths diverge beyond tolerance."""
    ev_np_vals = [e.evaluate(X) for e in exprs]
    tev = TorchEvaluator(X, np.zeros(X.shape[:2]))
    for expr, np_vals in zip(exprs, ev_np_vals):
        t_vals = tev._evaluate_values(expr)
        mask = np.isfinite(np_vals) | np.isfinite(t_vals)
        if not mask.any():
            continue
        diff = np.abs(np_vals[mask] - t_vals[mask])
        assert float(np.nanmax(diff)) <= atol, (
            f"{expr.key()}: max diff {float(np.nanmax(diff))} > {atol}"
        )
