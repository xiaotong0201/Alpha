import warnings

warnings.filterwarnings("ignore")

from evoalpha.data.synthetic import make_panel
from evoalpha.engine import Engine, EngineConfig
from evoalpha.eval.reward import Evaluator
from evoalpha.learners.base import RandomLearner


def _run(gens=5, seed=0):
    p = make_panel(T=180, N=40, seed=seed)
    ev = Evaluator(p.X, p.y)
    cfg = EngineConfig(pop_size=40, n_generations=gens, pairs_per_gen=20,
                       warm_start_K=3, max_depth=4, verbose=False, seed=seed)
    learner = RandomLearner(p.X.shape[2], p.feature_names, seed=seed)
    eng = Engine(ev, learner, p.feature_names, cfg)
    eng.run()
    return eng, ev


def test_engine_end_to_end():
    eng, ev = _run()
    assert eng._gen == 5
    assert ev.n_evals > 0
    assert ev.n_calls >= ev.n_evals          # cache accounting sane
    assert len(eng.buffer) > 0
    assert len(eng.pop.members) > 0
    assert eng.archive.stats()["n_elites"] > 0


def test_budget_meter_monotone():
    eng, ev = _run(gens=2)
    before = ev.n_evals
    eng.cfg.n_generations = 1
    eng.step()
    assert ev.n_evals >= before


def test_injection_origin_present():
    eng, _ = _run(gens=6)
    origins = {t.origin for t in eng.buffer.data}
    assert "injected" in origins
    assert {"init"} < origins


def test_seeded_determinism():
    e1, v1 = _run(gens=4, seed=11)
    e2, v2 = _run(gens=4, seed=11)
    assert v1.n_evals == v2.n_evals
    k1 = sorted(m.expr.key() for m in e1.archive.members)
    k2 = sorted(m.expr.key() for m in e2.archive.members)
    assert k1 == k2
