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
