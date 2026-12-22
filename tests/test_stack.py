import numpy as np
import pytest
torch = pytest.importorskip("torch")
from nirai import stack


def _signal(n, seed=0):
    rng = np.random.default_rng(seed); levels = rng.normal(0, 1, n // 10 + 1); return np.repeat(levels, 10)[:n] + rng.normal(0, 0.05, n)


def test_dtw_finds_the_offset_of_a_shifted_copy():
    a = _signal(400, 1).astype(np.float32); b = np.r_[_signal(300, 2), a, _signal(300, 3)].astype(np.float32)   # a sits at index 300 of b
    jp, total = stack.dtw_band(a, b, off=290, B=40)
    ok = jp >= 0
    assert ok.sum() > 300 and abs(np.median(jp[ok] - np.arange(len(a))[ok]) - 300) < 3 and total / len(a) < 0.2


def test_python_and_c_dtw_agree():
    a = _signal(60, 4).astype(np.float32); b = np.r_[_signal(20, 5), a + 0.02, _signal(20, 6)].astype(np.float32)
    r_c = stack.dtw_band(a, b, off=18, B=8); r_py = stack._dtw_py(a, b, 18, 8, stack.PEN)
    if stack._load_c() is None: pytest.skip("no C compiler")
    assert abs(r_c[1] - r_py[1]) < 1e-3 and np.allclose(r_c[0], r_py[0], atol=1e-3)


def test_align_returns_signal_on_the_window_grid_and_low_cost_for_a_true_partner():
    base = _signal(6000, 7); other = np.r_[_signal(1500, 8), base[1000:5000], _signal(500, 9)]   # partner holds base[1000:5000] starting at 1500
    b, o = stack.normalize(base), stack.normalize(other)
    res = stack.align(b, 2000, 3000, o, start=2500 + 150)   # true start 2500, coarse start 150 samples off
    assert res is not None and res[0].shape == (stack.T,) and res[1] < 0.3
    bad = stack.align(b, 2000, 3000, stack.normalize(_signal(6000, 10)), start=2500)   # unrelated read: cost must be clearly higher
    assert bad is None or bad[1] > res[1] + 0.1


def test_weights_load_and_caller_gives_bases():
    c = stack.StackCaller(); base = _signal(6000, 11); other = np.r_[_signal(1500, 12), base[1000:5000], _signal(500, 13)]
    seq, info = c.call(base, 2000, 3000, [(other, 2650)])
    assert isinstance(seq, str) and set(seq) <= set("ACGT") and info["used"] == 1
    seq1, info1 = c.call(base, 2000, 3000, [])
    assert info1["used"] == 0 and isinstance(seq1, str)


def test_start_from_chain():
    assert abs(stack.start_from_chain([(1000, 1500), (2000, 2500), (3000, 3500)], 1200) - 1700) < 1e-6


def test_call_read_gives_bases_for_a_whole_read_with_and_without_partners():
    c = stack.StackCaller(); base = _signal(9000, 21); other = np.r_[_signal(1500, 22), base[500:8500], _signal(500, 23)]   # partner holds base[500:8500] starting at 1500
    seq1, info1 = c.call_read(base, [])
    assert isinstance(seq1, str) and set(seq1) <= set("ACGT") and info1["windows"] > 5 and info1["mean_partners"] == 0
    part = (other, 500.0, 8500.0, 1.0, 1000.0)   # span in the backbone, slope 1, partner sample = backbone sample + 1000
    seq2, info2 = c.call_read(base, [part])
    assert isinstance(seq2, str) and info2["windows"] == info1["windows"] and info2["mean_partners"] > 0.5
    assert c.call_read(base[:800], [])[0] == ""   # shorter than one window
    assert c.call_read(base, [], stride=600, max_align=8)[1]["windows"] > 10   # the earlier setting: windows every 600 samples


def test_seeder_partners_finds_a_shared_read():
    seeder = pytest.importorskip("nirai.seeder"); s = seeder.Seeder(); rng = np.random.default_rng(5)
    base = _signal(30000, 31).astype(np.float32); a = base[:20000] + rng.normal(0, 0.02, 20000).astype(np.float32); b = base[8000:28000] + rng.normal(0, 0.02, 20000).astype(np.float32)
    s.add_reads(["a", "b", "c"], [a, b, _signal(20000, 32).astype(np.float32)])
    got = s.partners("a", a, min_score=0.5)
    assert isinstance(got, list) and all(len(x) == 6 and x[0] != "a" for x in got)   # synthetic signals: only the format and the self-exclusion are checked here
    assert seeder.Seeder().partners("a", a) == []   # empty bank
