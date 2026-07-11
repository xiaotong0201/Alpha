"""Frozen-LLM mutator learner (Agent C3).

``observe`` stores top-k exemplars (no gradients).  ``propose`` / ``complete``
build in-context prompts from those exemplars and call an LLM backend.

Provider selection (first match wins):

1. **Codex / OpenAI-compatible** - when ``~/.codex/auth.json`` exists or
   ``OPENAI_API_KEY`` / ``CODEX_*`` is set.  Reads ``~/.codex/config.toml`` for
   ``model``, ``model_provider``, and ``[model_providers.<name>].base_url``.
   API key comes from ``auth.json`` (``OPENAI_API_KEY`` field) or env; never
   from source code.
2. **Anthropic** - when ``ANTHROPIC_API_KEY`` is set (and Codex is not active).
3. **Offline stub** - deterministic fallback with disk cache.

Set ``EVOALPHA_LLM_PROVIDER=codex|anthropic|offline`` or ``CODEX_USE=1`` to
override detection.  ``CODEX_CLI=1`` forces the local ``codex exec`` subprocess
(install Codex CLI; uses ``~/.codex/auth.json`` internally) instead of the
OpenAI HTTP client.

Codex setup (pick one transport):

- **HTTP** - ``pip install openai``; credentials in ``~/.codex/auth.json`` and
  optional ``~/.codex/config.toml`` (``base_url``, ``model``).
- **CLI** - ``CODEX_CLI=1`` or auto-fallback when ``openai`` is not installed
  but ``codex`` is on ``PATH``.

Do not commit auth files.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Literal, Optional, Sequence

from ..expr.ast import Expr, Hole, random_expr
from ..expr.ops import DEFAULT_WINDOWS, OP_REGISTRY
from .base import Trajectory
from .llm_parse import try_parse_formula

LLMProvider = Literal["codex", "anthropic", "offline"]

_CODEX_DIR = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex"))
_CODEX_AUTH_PATH = _CODEX_DIR / "auth.json"
_CODEX_CONFIG_PATH = _CODEX_DIR / "config.toml"
_CODEX_ENV_KEYS = ("OPENAI_API_KEY", "CODEX_API_KEY", "CODEX_OPENAI_API_KEY")


def _strip(s: Optional[str]) -> str:
    return (s or "").strip()


def _truthy_env(name: str) -> bool:
    return _strip(os.environ.get(name)).lower() in ("1", "true", "yes", "on")


def _codex_cli_available() -> bool:
    return shutil.which(os.environ.get("CODEX_BIN", "codex")) is not None


def _has_anthropic_key() -> bool:
    return bool(_strip(os.environ.get("ANTHROPIC_API_KEY")))


def _codex_auth_path() -> Path:
    override = os.environ.get("CODEX_AUTH_PATH", "").strip()
    return Path(override) if override else _CODEX_AUTH_PATH


def _codex_config_path() -> Path:
    override = os.environ.get("CODEX_CONFIG_PATH", "").strip()
    return Path(override) if override else _CODEX_CONFIG_PATH


def _load_codex_auth() -> dict:
    path = _codex_auth_path()
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    return data if isinstance(data, dict) else {}


def _openai_api_key_from_env() -> str:
    for name in _CODEX_ENV_KEYS:
        key = _strip(os.environ.get(name))
        if key:
            return key
    return ""


def _openai_api_key_from_auth(auth: dict) -> str:
    for name in ("OPENAI_API_KEY", "openai_api_key", "api_key"):
        key = _strip(auth.get(name) if isinstance(auth.get(name), str) else None)
        if key:
            return key
    return ""


def _get_openai_api_key() -> str:
    return _openai_api_key_from_env() or _openai_api_key_from_auth(_load_codex_auth())


def _codex_is_configured() -> bool:
    if _truthy_env("CODEX_USE"):
        return _codex_auth_path().is_file() or _codex_cli_available()
    if _codex_auth_path().is_file():
        return True
    return bool(_openai_api_key_from_env())


def _parse_simple_toml(text: str) -> dict:
    """Parse the small subset of TOML used by Codex config files."""
    cfg: dict = {}
    section: Optional[str] = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip()
            continue
        if "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if section and section.startswith("model_providers."):
            provider = section.split(".", 1)[1]
            providers = cfg.setdefault("model_providers", {})
            entry = providers.setdefault(provider, {})
            if isinstance(entry, dict):
                entry[key] = val
        else:
            cfg[key] = val
    return cfg


def _load_codex_config() -> dict:
    path = _codex_config_path()
    if not path.is_file():
        return {}
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return {}
    return _parse_simple_toml(text)


def _codex_base_url(config: dict) -> Optional[str]:
    env_url = _strip(os.environ.get("CODEX_BASE_URL") or os.environ.get("OPENAI_BASE_URL"))
    if env_url:
        return env_url.rstrip("/")
    provider_name = config.get("model_provider")
    if isinstance(provider_name, str):
        providers = config.get("model_providers")
        if isinstance(providers, dict):
            section = providers.get(provider_name)
            if isinstance(section, dict):
                url = section.get("base_url")
                if isinstance(url, str) and url.strip():
                    return url.strip().rstrip("/")
    return None


def _codex_model(config: dict, cfg_model: str) -> str:
    if cfg_model and not cfg_model.startswith("claude"):
        return cfg_model
    model = config.get("model")
    if isinstance(model, str) and model.strip():
        return model.strip()
    return "gpt-4o-mini"


def _prefer_codex() -> bool:
    if _truthy_env("CODEX_USE"):
        return _codex_is_configured()
    return _codex_is_configured() and bool(_get_openai_api_key())


def _use_codex_cli() -> bool:
    if _truthy_env("CODEX_CLI"):
        return _codex_cli_available()
    try:
        import openai  # noqa: F401
    except ImportError:
        return _codex_cli_available()
    return False


def resolve_provider() -> LLMProvider:
    """Return the active LLM provider without exposing credentials."""
    override = _strip(os.environ.get("EVOALPHA_LLM_PROVIDER")).lower()
    if override in ("codex", "anthropic", "offline"):
        return override  # type: ignore[return-value]

    if _prefer_codex():
        return "codex"
    if _has_anthropic_key():
        return "anthropic"
    return "offline"


@dataclass
class LLMConfig:
    top_k: int = 8
    max_depth: int = 5
    max_api_calls: int = 500
    cache_dir: str = ".llm_cache"
    model: str = "claude-3-5-haiku-latest"
    temperature: float = 0.7
    max_tokens: int = 256
    propose_max_retries: int = 4
    seed: int = 0
    provider: Optional[LLMProvider] = None
    base_url: Optional[str] = None


class LLMDiskCache:
    """Persistent prompt ? completion cache (JSON files keyed by SHA-256)."""

    def __init__(self, cache_dir: str):
        self.root = Path(cache_dir)
        self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _key(prompt: str) -> str:
        return hashlib.sha256(prompt.encode("utf-8")).hexdigest()

    def get(self, prompt: str) -> Optional[str]:
        path = self.root / f"{self._key(prompt)}.json"
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data.get("completion")
        except (json.JSONDecodeError, OSError):
            return None

    def put(self, prompt: str, completion: str) -> None:
        path = self.root / f"{self._key(prompt)}.json"
        payload = {"prompt": prompt, "completion": completion}
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=0),
                        encoding="utf-8")


class LLMBackend:
    """Disk-cached LLM interface: Codex, Anthropic, or offline stub."""

    def __init__(self, cfg: LLMConfig, rng: random.Random,
                 stub_fn: Optional[Callable[[str], str]] = None):
        self.cfg = cfg
        self.rng = rng
        self.cache = LLMDiskCache(cfg.cache_dir)
        self._n_calls = 0
        self._stub_fn = stub_fn or self._default_stub
        self._provider = cfg.provider or resolve_provider()
        self._codex_config = _load_codex_config() if self._provider == "codex" else {}
        self._use_cli = self._provider == "codex" and _use_codex_cli()
        self._api_key = (
            "" if self._use_cli else _get_openai_api_key()
            if self._provider == "codex" else ""
        )
        if self._provider == "codex" and not self._api_key and not self._use_cli:
            self._provider = "anthropic" if _has_anthropic_key() else "offline"
            self._use_cli = False
        if self._provider == "anthropic" and not _has_anthropic_key():
            self._provider = "offline"
        self._base_url = (
            cfg.base_url or _codex_base_url(self._codex_config)
            if self._provider == "codex" else None
        )
        self._model = (
            _codex_model(self._codex_config, cfg.model)
            if self._provider == "codex" else cfg.model
        )

    @property
    def n_calls(self) -> int:
        return self._n_calls

    @property
    def provider(self) -> LLMProvider:
        return self._provider

    @property
    def using_api(self) -> bool:
        return self._provider != "offline"

    def complete(self, prompt: str) -> str:
        cached = self.cache.get(prompt)
        if cached is not None:
            return cached
        if self._n_calls >= self.cfg.max_api_calls:
            text = self._stub_fn(prompt)
        elif self._provider == "codex":
            text = self._codex_complete(prompt)
            self._n_calls += 1
        elif self._provider == "anthropic":
            text = self._anthropic_complete(prompt)
            self._n_calls += 1
        else:
            text = self._stub_fn(prompt)
        self.cache.put(prompt, text)
        return text

    def _codex_complete(self, prompt: str) -> str:
        if self._use_cli:
            return self._codex_cli_complete(prompt)
        try:
            from openai import OpenAI  # type: ignore
        except ImportError as exc:
            if _codex_cli_available():
                return self._codex_cli_complete(prompt)
            raise ImportError(
                "Codex/OpenAI backend selected but openai is not installed; "
                "pip install openai or set CODEX_CLI=1"
            ) from exc
        kwargs = {"api_key": self._api_key}
        if self._base_url:
            kwargs["base_url"] = self._base_url
        client = OpenAI(**kwargs)
        resp = client.chat.completions.create(
            model=self._model,
            max_tokens=self.cfg.max_tokens,
            temperature=self.cfg.temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        message = resp.choices[0].message
        content = getattr(message, "content", None)
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for block in content:
                text = getattr(block, "text", None)
                if text:
                    parts.append(text)
            return "\n".join(parts)
        return ""

    def _codex_cli_complete(self, prompt: str) -> str:
        """Call local ``codex exec``; auth comes from ``~/.codex/auth.json``."""
        bin_path = os.environ.get("CODEX_BIN", "codex")
        if not shutil.which(bin_path):
            raise RuntimeError(
                f"Codex CLI backend selected but {bin_path!r} not found on PATH"
            )
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as fh:
            out_path = fh.name
        try:
            cmd = [
                bin_path, "exec",
                "--skip-git-repo-check",
                "-s", "read-only",
                "-o", out_path,
                prompt,
            ]
            model = self._model
            if model:
                cmd[2:2] = ["-m", model]
            proc = subprocess.run(
                cmd, capture_output=True, text=True,
                timeout=int(os.environ.get("CODEX_CLI_TIMEOUT", "180")),
            )
            if proc.returncode != 0:
                err = (proc.stderr or proc.stdout or "").strip()
                raise RuntimeError(
                    f"codex exec failed (exit {proc.returncode}): {err[:500]}"
                )
            return Path(out_path).read_text(encoding="utf-8").strip()
        finally:
            Path(out_path).unlink(missing_ok=True)

    def _anthropic_complete(self, prompt: str) -> str:
        try:
            import anthropic  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "ANTHROPIC_API_KEY is set but anthropic is not installed; "
                "pip install anthropic"
            ) from exc
        client = anthropic.Anthropic()
        msg = client.messages.create(
            model=self.cfg.model,
            max_tokens=self.cfg.max_tokens,
            temperature=self.cfg.temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        parts = []
        for block in msg.content:
            if hasattr(block, "text"):
                parts.append(block.text)
        return "\n".join(parts)

    def _default_stub(self, prompt: str) -> str:
        """Deterministic offline completion: echo a simple whitelisted formula."""
        # Prefer mutating an exemplar line from the prompt if present.
        for line in prompt.splitlines():
            line = line.strip()
            if line[:2].isdigit() and ". " in line[:4]:
                # ``1. csrank($close)  IC=0.05``
                body = line.split(". ", 1)[1]
                formula = body.split("IC=")[0].strip()
                if formula:
                    return self._mutate_formula_str(formula)  # noqa: SLF001
        feats = _extract_features_from_prompt(prompt)
        if feats:
            f = self.rng.choice(feats)
            w = self.rng.choice(list(DEFAULT_WINDOWS))
            return f"ts_delta({f}, {w})"
        return "csrank($close)"

    def _mutate_formula_str(self, formula: str) -> str:
        """Tiny string mutation for offline stub diversity."""
        if "$close" in formula:
            return formula.replace("$close", "$volume", 1)
        if "$volume" in formula:
            return formula.replace("$volume", "$close", 1)
        for w in DEFAULT_WINDOWS:
            s = str(w)
            if s in formula:
                alt = [x for x in DEFAULT_WINDOWS if x != w]
                return formula.replace(s, str(self.rng.choice(alt)), 1)
        return formula


def _extract_features_from_prompt(prompt: str) -> List[str]:
    for line in prompt.splitlines():
        if line.startswith("Features:"):
            body = line[len("Features:"):].strip()
            return [t.strip() for t in body.split(",") if t.strip().startswith("$")]
    return []


def _op_catalog() -> str:
    unary = sorted(n for n, o in OP_REGISTRY.items()
                   if o.arity == 1 and not o.windowed)
    binary = sorted(n for n, o in OP_REGISTRY.items()
                     if o.arity == 2 and not o.windowed)
    roll1 = sorted(n for n, o in OP_REGISTRY.items()
                   if o.arity == 1 and o.windowed)
    roll2 = sorted(n for n, o in OP_REGISTRY.items()
                   if o.arity == 2 and o.windowed)
    wins = ", ".join(str(w) for w in DEFAULT_WINDOWS)
    lines = [
        f"Unary: {', '.join(unary)}",
        f"Binary: {', '.join(binary)}",
        f"Rolling unary (last arg window in {wins}): {', '.join(roll1)}",
        f"Rolling binary (last arg window in {wins}): {', '.join(roll2)}",
    ]
    return "\n".join(lines)


def _format_exemplars(exemplars: Sequence[Trajectory]) -> str:
    if not exemplars:
        return "(none yet - invent a simple factor using csrank or ts_delta)"
    lines = []
    for i, t in enumerate(exemplars, 1):
        lines.append(f"{i}. {t.expr.to_str()}  IC={t.reward:.4f}")
    return "\n".join(lines)


def build_propose_prompt(feature_names: Sequence[str],
                         exemplars: Sequence[Trajectory],
                         max_depth: int) -> str:
    feats = ", ".join(f"${n}" for n in feature_names)
    return (
        "You are a quantitative alpha factor miner.\n"
        f"Features: {feats}\n"
        f"Max tree depth: {max_depth}\n"
        f"{_op_catalog()}\n\n"
        "Successful formulas (higher IC is better):\n"
        f"{_format_exemplars(exemplars)}\n\n"
        "Propose ONE new formula that combines or mutates the above ideas.\n"
        "Use function-call syntax only, e.g. csrank(ts_delta($close, 5)).\n"
        "Output a single line containing the formula only."
    )


def build_complete_prompt(feature_names: Sequence[str],
                          exemplars: Sequence[Trajectory],
                          holed: Expr, depth_budget: int) -> str:
    feats = ", ".join(f"${n}" for n in feature_names)
    ctx = holed.to_str()
    return (
        "You are a quantitative alpha factor miner completing a partial formula.\n"
        f"Features: {feats}\n"
        f"Partial expression ( ? = hole, depth budget {depth_budget} ): {ctx}\n"
        f"{_op_catalog()}\n\n"
        "Reference formulas:\n"
        f"{_format_exemplars(exemplars)}\n\n"
        f"Output ONLY the subtree that replaces ?, with depth at most {depth_budget}.\n"
        "Use function-call syntax, single line."
    )


class LLMMutatorLearner:
    """In-context LLM mutator: top-k memory, prompt+parse generation."""

    def __init__(self, n_features: int, feature_names: Sequence[str],
                 max_depth: int = 5, seed: int = 0,
                 cfg: Optional[LLMConfig] = None,
                 backend: Optional[LLMBackend] = None):
        self.n_features = n_features
        self.feature_names = list(feature_names)
        self.max_depth = max_depth
        self.cfg = cfg or LLMConfig(max_depth=max_depth)
        self.cfg.max_depth = max_depth
        self.rng = random.Random(seed)
        self._exemplars: List[Trajectory] = []
        self.last_validity_rate = 1.0
        self._backend = backend or LLMBackend(self.cfg, self.rng,
                                              stub_fn=self._learner_stub)

    def _learner_stub(self, prompt: str) -> str:
        """Offline stub with access to current exemplars."""
        if self._exemplars:
            t = self.rng.choice(self._exemplars)
            formula = t.expr.to_str()
            if self.rng.random() < 0.5:
                return self._backend._mutate_formula_str(formula)
            return formula
        feats = _extract_features_from_prompt(prompt)
        if feats:
            return f"ts_delta({self.rng.choice(feats)}, {self.rng.choice(list(DEFAULT_WINDOWS))})"
        return "csrank($close)"

    # ------------------------------------------------------------------ observe
    def observe(self, batch: Sequence[Trajectory]) -> None:
        for t in batch:
            key = t.expr.key()
            for i, e in enumerate(self._exemplars):
                if e.expr.key() == key:
                    if t.reward > e.reward:
                        self._exemplars[i] = t
                    break
            else:
                self._exemplars.append(t)
        self._exemplars.sort(key=lambda x: x.reward, reverse=True)
        self._exemplars = self._exemplars[: self.cfg.top_k]

    # ------------------------------------------------------------------ generate
    def _llm_to_expr(self, prompt: str, depth_limit: int) -> Optional[Expr]:
        raw = self._backend.complete(prompt)
        expr = try_parse_formula(raw, self.feature_names, depth_limit)
        if expr is None:
            return None
        if any(isinstance(s, Hole) for _, s in expr.iter_subtrees()):
            return None
        return expr

    def propose(self, n: int) -> List[Expr]:
        out: List[Expr] = []
        attempts = valid = 0
        for _ in range(n):
            expr: Optional[Expr] = None
            for _ in range(self.cfg.propose_max_retries):
                attempts += 1
                prompt = build_propose_prompt(
                    self.feature_names, self._exemplars, self.max_depth)
                expr = self._llm_to_expr(prompt, self.max_depth)
                if expr is not None and expr.depth <= self.max_depth:
                    valid += 1
                    break
            if expr is None:
                expr = random_expr(self.rng.randint(1, self.max_depth),
                                   self.n_features, self.rng,
                                   self.feature_names)
            out.append(expr)
        self.last_validity_rate = valid / max(attempts, 1)
        return out

    def complete(self, holed: Expr, path: tuple, depth_budget: int) -> Expr:
        for _ in range(self.cfg.propose_max_retries):
            prompt = build_complete_prompt(
                self.feature_names, self._exemplars, holed, depth_budget)
            sub = self._llm_to_expr(prompt, depth_budget)
            if sub is not None and sub.depth <= depth_budget:
                return sub
        return random_expr(self.rng.randint(0, depth_budget),
                            self.n_features, self.rng, self.feature_names)
