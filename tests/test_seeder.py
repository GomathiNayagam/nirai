import numpy as np, pytest
torch = pytest.importorskip("torch")
from nirai.seeder import Seeder, Encoder, chain, pair_score, normalize
from nirai.triage import triage


def _signal(n, seed):
    r = np.random.default_rng(seed); lv = r.normal(0, 1, n // 12 + 1); return (np.repeat(lv, 12)[:n] * 20 + 500 + r.normal(0, 3, n)).astype(np.int16)


def test_encoder_unit_vectors():
    e = Encoder().eval(); y = e(torch.randn(3, 1, 2000)); assert y.shape == (3, 64) and np.allclose(y.norm(dim=1).detach().numpy(), 1, atol=1e-5)


def test_chain_finds_line_and_ignores_scatter():
    pts = np.array([[i * 500, i * 500 + 100, 0.9] for i in range(6)] + [[100, 9000, 0.9], [3000, 50, 0.9]], float)
    m = chain(pts); assert m[:6].all() and not m[6:].any()


def test_pair_score_needs_three_matches_and_crowd_gap():
    v = [(i * 500, i * 500, 0.95, 0.2) for i in range(5)]
    S, lo, hi = pair_score(v); assert abs(S - 5 * 0.25) < 1e-6 and lo == 0 and hi == 2000
    assert pair_score(v[:2]) is None and pair_score([(a, b, c, 0.01) for a, b, c, _ in v]) is None


def test_same_signal_is_found_and_unrelated_is_not():
    a = _signal(40000, 1); s = Seeder(min_score=0.4, max_matches=500); r1 = s.add_reads(["a", "b"], [a, _signal(40000, 2)])
    assert r1 == {"a": [], "b": []}                                   # reads of one call do not see each other
    r2 = s.add_reads(["a2", "c"], [a.copy(), _signal(40000, 3)])
    t = [x[0] for x in r2["a2"]]; assert t == ["a"] and r2["c"] == []
    lo, hi = r2["a2"][0][1:]; assert lo < 300 and hi > 0.8 * s.qlen["a2"]


def test_triage_with_seeder_overlaps_skips_a_duplicate():
    a = _signal(40000, 1); s = Seeder(min_score=0.4, max_matches=500); names = ["a", "a2", "a3", "a4", "u"]
    recs = {}; recs.update(s.add_reads(names[:1], [a]))
    for nm in names[1:4]: recs.update(s.add_reads([nm], [a.copy()]))
    recs.update(s.add_reads(["u"], [_signal(40000, 9)]))
    ch = triage(names, s.qlen, recs, D=2, length_correct=False, min_bases=1000)
    assert list(ch) == [True, True, False, False, True]


def test_default_cap_limits_reported_overlap():
    a = _signal(40000, 1); s = Seeder(min_score=0.4); s.add_reads(["a"], [a]); r = s.add_reads(["a2"], [a.copy()])["a2"]
    assert len(r) == 1 and r[0][2] < 0.6 * s.qlen["a2"]


def test_run_once_matches_per_window_encoder():
    import numpy as np
    from nirai.seeder import Seeder
    rng = np.random.default_rng(0); sig = np.cumsum(rng.normal(0, 1, 30000)).astype(np.float32)
    a = Seeder(run_once=False); b = Seeder(run_once=True)
    Ea, ca = a._embed(sig); Eb, cb = b._embed(sig)
    assert Eb.shape[1] == 64 and len(cb) > 0 and np.allclose(np.linalg.norm(Eb, axis=1), 1, atol=1e-4)
    # embeddings of the same window agree closely: pick window centres present in both sets (500 vs 480 steps) by direct comparison with the per-window encoder
    import torch
    from nirai.seeder import normalize
    xn = normalize(sig).astype(np.float32); k = len(cb) // 2; c = int(cb[k]); w = torch.from_numpy(xn[c - 1000:c + 1000])[None, None]
    with torch.no_grad(): ref = a.net(w).numpy()[0]
    assert float(ref @ Eb[k]) > 0.98


def test_hnsw_option_finds_same_pair_as_exact():
    pytest.importorskip("faiss")
    a = _signal(40000, 1); out = []
    for ef in (None, 256):
        s = Seeder(min_score=0.4, max_matches=500, hnsw_ef=ef); s.add_reads(["a", "b"], [a, _signal(40000, 2)]); r = s.add_reads(["a2", "c"], [a.copy(), _signal(40000, 3)])
        out.append(([x[0] for x in r["a2"]], r["c"]))
    assert out[0] == out[1] == (["a"], [])


def test_add_reads_chains_matches_add_reads_and_reverses():
    from nirai.seeder import partners_from_chains
    a = _signal(40000, 1); other = _signal(40000, 3)
    s1 = Seeder(min_score=1.0, max_matches=500); r1 = {}
    for nm, sg in (("a", a), ("a2", a.copy()), ("u", other)): r1.update(s1.add_reads([nm], [sg]))
    s2 = Seeder(min_score=1.0, max_matches=500); ch = {}
    for nm, sg in (("a", a), ("a2", a.copy()), ("u", other)): ch.update(s2.add_reads_chains([nm], [sg]))
    for nm in r1:                                                      # pairs with S >= 1.0 are the ones add_reads reports
        assert sorted(x[0] for x in ch[nm] if x[1] >= 1.0) == sorted(x[0] for x in r1[nm])
    assert [x[0] for x in ch["a2"]] == ["a"] and abs(ch["a2"][0][4] - 1.0) < 0.1
    pa = partners_from_chains(ch, "a", min_score=0.5); pb = partners_from_chains(ch, "a2", min_score=0.5)
    assert [x[0] for x in pa] == ["a2"] and [x[0] for x in pb] == ["a"] and abs(pa[0][4] - 1.0 / ch["a2"][0][4]) < 1e-6


def test_compact_index_uses_a_fixed_scale_and_finds_the_same_neighbours():
    pytest.importorskip("faiss"); rng = np.random.default_rng(0); B = rng.normal(size=(3000, 64)).astype(np.float32); B /= np.linalg.norm(B, axis=1, keepdims=True)
    Q = B[:200] + rng.normal(size=(200, 64)).astype(np.float32) * 0.03; Q /= np.linalg.norm(Q, axis=1, keepdims=True); r = []
    for compact in (True, False): s = Seeder(compact=compact); s._faiss.add(B); r.append(s._search(Q))
    assert (r[0][1][:, 0] == r[1][1][:, 0]).mean() > 0.99 and np.abs(r[0][0][:, 0] - r[1][0][:, 0]).max() < 0.02
