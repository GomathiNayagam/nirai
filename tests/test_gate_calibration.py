import numpy as np
from nirai.gate import CalibratedGate


def run(scores, **kw):
    g = CalibratedGate(**kw); out = []
    for i, s in enumerate(scores): out += g.push(f"r{i}", s)
    return out + g.flush()


def test_warmup_holds_then_releases_all():
    rng = np.random.default_rng(0); s = rng.normal(0.8, 0.05, 1000)
    g = CalibratedGate(keep=0.98, warmup=300); first = []
    for i in range(299): first += g.push(f"r{i}", s[i])
    assert first == []                                  # still waiting
    out = g.push("r299", s[299]); assert len(out) == 300 and out[0][0] == "r0"
    assert 0.95 <= np.mean([d == "basecall" for _, _, d in out]) <= 1.0


def test_keeps_about_98_percent_and_follows_drift():
    rng = np.random.default_rng(1); s = np.concatenate([rng.normal(0.8, 0.05, 3000), rng.normal(0.7, 0.05, 3000)])   # run drifts down
    kept = lambda o: np.mean([d == "basecall" for _, _, d in o])
    assert kept(run(s, keep=0.98, rolling=True)[3300:]) > 0.97       # rolling follows the drift
    assert kept(run(s, keep=0.98, rolling=False)[3300:]) < 0.5       # fixed threshold drops most reads after the drift


def _stream(rng, n, fail_rate, good=(0.9, 0.03)):
    fail = rng.random(n) < fail_rate; s = np.where(fail, rng.normal(0.3, 0.1, n), rng.normal(*good, n)); return np.clip(s, 0.01, 0.99), fail


def test_median_anchor_keeps_catching_a_growing_fail_tail():
    rng = np.random.default_rng(2); s1, f1 = _stream(rng, 3000, 0.03); s2, f2 = _stream(rng, 3000, 0.15); s = np.concatenate([s1, s2]); f = np.concatenate([f1, f2])
    caught = lambda o: np.mean([d == "skip" for (_, _, d), fl in zip(o[3300:], f[3300:]) if fl]); kept = lambda o: np.mean([d == "basecall" for (_, _, d), fl in zip(o[3300:], f[3300:]) if not fl])
    med, quant = run(s, keep=0.98, anchor="median"), run(s, keep=0.98, anchor="quantile")
    assert caught(med) > 0.5 and kept(med) > 0.97          # fail rate rose 3% -> 15%: the median-anchored cutoff keeps catching fails
    assert caught(quant) < 0.3                            # the quantile rule only ever skips ~2% of reads, so most fails get through


def test_median_anchor_follows_a_shift_of_the_good_bulk():
    rng = np.random.default_rng(3); s1, f1 = _stream(rng, 3000, 0.03); s2, f2 = _stream(rng, 3000, 0.03, good=(0.8, 0.03)); s = np.concatenate([s1, s2]); f = np.concatenate([f1, f2])
    out = run(s, keep=0.98, anchor="median"); kept = np.mean([d == "basecall" for (_, _, d), fl in zip(out[3300:], f[3300:]) if not fl])
    assert kept > 0.97                                     # good reads survive after the whole bulk moved down


def test_default_anchor_unchanged_and_bad_anchor_rejected():
    import pytest
    rng = np.random.default_rng(4); s = rng.normal(0.8, 0.05, 2000)
    assert run(s, keep=0.98) == run(s, keep=0.98, anchor="quantile")
    with pytest.raises(ValueError): CalibratedGate(anchor="mean")


def test_nan_always_basecalled_and_short_run():
    out = run([np.nan, 0.9, 0.1], keep=0.98, warmup=300); assert len(out) == 3 and out[0][2] == "basecall"
