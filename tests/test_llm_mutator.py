"""Unit tests for LLM formula parser whitelist and LLMMutatorLearner."""
from __future__ import annotations

import random
import tempfile
from pathlib import Path

import pytest

from evoalpha.expr.ast import from_rpn, punch_hole, random_expr
from evoalpha.learners.base import Trajectory
from evoalpha.learners.llm_mutator import (LLMBackend, LLMConfig,
                                            LLMMutatorLearner, LLMDiskCache,
                                            build_propose_prompt,
                                            resolve_provider)
from evoalpha.learners.llm_parse import (ParseError, extract_formula_text,
                                           parse_formula, try_parse_formula)

FEATS = ["open", "high", "low", "close", "volume", "vwap"]


def _force_offline(monkeypatch):
    """Disable Codex and Anthropic so tests use the offline stub."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("CODEX_API_KEY", raising=False)
    monkeypatch.delenv("CODEX_OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("CODEX_USE", raising=False)
    monkeypatch.delenv("CODEX_CLI", raising=False)
    monkeypatch.setenv("EVOALPHA_LLM_PROVIDER", "offline")
    monkeypatch.setenv("CODEX_AUTH_PATH", "/nonexistent/codex/auth.json")


# ------------------------------------------------------------------ whitelist
def test_parse_infix_roundtrip():
    raw = "csrank(ts_delta($close, 5))"
    e = parse_formula(raw, FEATS, max_depth=5)
    assert e.to_str() == raw


def test_parse_rpn_whitelist():
    raw = "$close $volume add"
    e = parse_formula(raw, FEATS)
    e2 = from_rpn(raw.split(), FEATS)
    assert e.key() == e2.key()


def test_parse_from_markdown_codeblock():
    raw = "```python\ncsrank($close)\n```"
    e = parse_formula(raw, FEATS)
    assert "csrank" in e.to_str()


def test_extract_formula_labelled_line():
    text = "Here is the result.\nFormula: add($close, $volume)"
    assert extract_formula_text(text) == "add($close, $volume)"


def test_reject_unknown_operator():
    with pytest.raises(ParseError, match="unknown operator"):
        parse_formula("foobar($close)", FEATS)


def test_reject_unknown_feature():
    with pytest.raises(ParseError, match="unknown feature"):
        parse_formula("csrank($not_a_feature)", FEATS)


def test_reject_non_bucket_constant():
    with pytest.raises(ParseError, match="not in whitelist"):
        parse_formula("add($close, 0.33)", FEATS)


def test_reject_invalid_window():
    with pytest.raises(ParseError, match="window"):
        parse_formula("ts_delta($close, 7)", FEATS)


def test_reject_depth_exceeded():
    deep = random_expr(6, len(FEATS), random.Random(0), FEATS)
    with pytest.raises(ParseError, match="depth"):
        parse_formula(deep.to_str(), FEATS, max_depth=5)


def test_try_parse_returns_none_on_bad_input():
    assert try_parse_formula("not a formula!!!", FEATS) is None


@pytest.mark.parametrize("seed", range(15))
def test_random_expr_infix_roundtrip(seed):
    rng = random.Random(seed)
    e = random_expr(rng.randint(0, 4), len(FEATS), rng, FEATS)
    s = e.to_str()
    e2 = parse_formula(s, FEATS, max_depth=5)
    assert e2.key() == e.key()


def test_op_at_window_suffix():
    raw = "ts_mean@10($close)"
    e = parse_formula(raw, FEATS)
    assert "ts_mean" in e.to_str()


# ------------------------------------------------------------------ learner
def test_observe_keeps_top_k():
    learner = LLMMutatorLearner(len(FEATS), FEATS, seed=1,
                                cfg=LLMConfig(top_k=3))
    batch = []
    for i in range(10):
        e = random_expr(2, len(FEATS), random.Random(i), FEATS)
        batch.append(Trajectory(e, e.to_rpn(), float(i), {}, "ga", 0))
    learner.observe(batch)
    assert len(learner._exemplars) == 3
    rewards = [t.reward for t in learner._exemplars]
    assert rewards == sorted(rewards, reverse=True)


def test_disk_cache_roundtrip():
    with tempfile.TemporaryDirectory() as tmp:
        cache = LLMDiskCache(tmp)
        cache.put("prompt-a", "csrank($close)")
        assert cache.get("prompt-a") == "csrank($close)"
        assert cache.get("other") is None


def test_offline_stub_no_api_key(monkeypatch):
    _force_offline(monkeypatch)
    with tempfile.TemporaryDirectory() as tmp:
        cfg = LLMConfig(cache_dir=tmp, max_api_calls=0)
        learner = LLMMutatorLearner(len(FEATS), FEATS, seed=42, cfg=cfg)
        assert not learner._backend.using_api
        exprs = learner.propose(5)
        assert len(exprs) == 5
        assert all(e.depth <= learner.max_depth for e in exprs)


def test_cache_hit_skips_budget(monkeypatch):
    _force_offline(monkeypatch)
    with tempfile.TemporaryDirectory() as tmp:
        cfg = LLMConfig(cache_dir=tmp)
        learner = LLMMutatorLearner(len(FEATS), FEATS, seed=0, cfg=cfg)
        prompt = build_propose_prompt(FEATS, [], max_depth=5)
        learner._backend.cache.put(prompt, "csrank($close)")
        before = learner._backend.n_calls
        learner.propose(1)
        assert learner._backend.n_calls == before


def test_complete_respects_depth_budget(monkeypatch):
    _force_offline(monkeypatch)
    with tempfile.TemporaryDirectory() as tmp:
        learner = LLMMutatorLearner(
            len(FEATS), FEATS, max_depth=5, seed=3,
            cfg=LLMConfig(cache_dir=tmp))
        rng = random.Random(11)
        for _ in range(50):
            e = random_expr(rng.randint(1, 5), len(FEATS), rng, FEATS)
            holed, path, budget = punch_hole(e, rng)
            sub = learner.complete(holed, path, budget)
            assert sub.depth <= budget + 1


def test_resolve_provider_codex_from_auth_file(monkeypatch, tmp_path):
    auth = tmp_path / "auth.json"
    auth.write_text('{"OPENAI_API_KEY": "test-key"}', encoding="utf-8")
    cfg = tmp_path / "config.toml"
    cfg.write_text(
        'model = "gpt-test"\n'
        'model_provider = "rightcode"\n'
        '[model_providers.rightcode]\n'
        'base_url = "https://example.test/v1"\n',
        encoding="utf-8",
    )
    monkeypatch.delenv("EVOALPHA_LLM_PROVIDER", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("CODEX_AUTH_PATH", str(auth))
    monkeypatch.setenv("CODEX_CONFIG_PATH", str(cfg))
    assert resolve_provider() == "codex"

    backend = LLMBackend(LLMConfig(cache_dir=str(tmp_path / "cache")),
                         random.Random(0))
    assert backend.provider == "codex"
    assert backend.using_api
    assert backend._model == "gpt-test"
    assert backend._base_url == "https://example.test/v1"


def test_resolve_provider_anthropic_fallback(monkeypatch, tmp_path):
    monkeypatch.delenv("EVOALPHA_LLM_PROVIDER", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("CODEX_USE", raising=False)
    monkeypatch.setenv("CODEX_AUTH_PATH", str(tmp_path / "missing.json"))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic-test")
    assert resolve_provider() == "anthropic"


def test_resolve_provider_codex_use_without_api_key(monkeypatch, tmp_path):
    """CODEX_USE=1 selects codex when auth.json exists (CLI can supply auth)."""
    auth = tmp_path / "auth.json"
    auth.write_text('{"OPENAI_API_KEY": "test-key"}', encoding="utf-8")
    monkeypatch.delenv("EVOALPHA_LLM_PROVIDER", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("CODEX_USE", "1")
    monkeypatch.setenv("CODEX_AUTH_PATH", str(auth))
    assert resolve_provider() == "codex"


def test_codex_cli_backend(monkeypatch, tmp_path):
    """CODEX_CLI=1 routes completions through codex exec subprocess."""
    auth = tmp_path / "auth.json"
    auth.write_text('{"OPENAI_API_KEY": "test-key"}', encoding="utf-8")
    fake_codex = tmp_path / "codex"
    fake_codex.write_text(
        "#!/bin/sh\n"
        'OUT=""\n'
        "while [ $# -gt 0 ]; do\n"
        '  case "$1" in\n'
        '    -o) OUT="$2"; shift 2;;\n'
        "    *) shift;;\n"
        "  esac\n"
        "done\n"
        r'printf "%s\n" '"'"'csrank($close)'"'"' > "$OUT"' + "\n",
        encoding="utf-8",
    )
    fake_codex.chmod(0o755)

    monkeypatch.setenv("EVOALPHA_LLM_PROVIDER", "codex")
    monkeypatch.setenv("CODEX_AUTH_PATH", str(auth))
    monkeypatch.setenv("CODEX_CLI", "1")
    monkeypatch.setenv("CODEX_BIN", str(fake_codex))

    backend = LLMBackend(LLMConfig(cache_dir=str(tmp_path / "cache")),
                         random.Random(0))
    assert backend.provider == "codex"
    assert backend._use_cli
    assert backend.complete("ignored prompt") == "csrank($close)"
    assert backend.n_calls == 1
