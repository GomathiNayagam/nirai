import numpy as np, pytest
torch = pytest.importorskip("torch")
from nirai.seeder import Seeder, recs_from_chains
from nirai.amplicon import AmpliconTriage, correct_abundance
from nirai.triage import StreamTriage


def _signal(n, seed):
    r = np.random.default_rng(seed); lv = r.normal(0, 1, n // 12 + 1); return (np.repeat(lv, 12)[:n] * 20 + 500 + r.normal(0, 3, n)).astype(np.int16)


def test_seeder_k_rank_are_per_instance_and_default_unchanged():
    assert Seeder().K == 10 and Seeder().RANK == 3 and Seeder(k=50, rank=50).K == 50


def test_chosen_only_index_function_keeps_skipped_reads_out_of_the_bank():
    a = _signal(30000, 1); s = Seeder(min_score=0.4, max_matches=500, hnsw_ef=0); s.add_reads(["a"], [a]); n0 = s.n
    s.add_reads(["a2", "u"], [a.copy(), _signal(30000, 5)], index=lambda recs: [len(recs["a2"]) == 0, True]); n1 = s.n
    assert n1 - n0 == len(s._embed(_signal(30000, 5))[1])          # only 'u' joined; the duplicate 'a2' did not


def test_recs_from_chains_matches_add_reads():
    a = _signal(40000, 1); s1 = Seeder(min_score=1.0, max_matches=500, hnsw_ef=0); s2 = Seeder(min_score=1.0, max_matches=500, hnsw_ef=0)
    for s in (s1, s2): s.add_reads(["a"], [a]) if s is s1 else s.add_reads_chains(["a"], [a])
    r1 = s1.add_reads(["b"], [a.copy()]); ch = s2.add_reads_chains(["b"], [a.copy()]); r2 = recs_from_chains(ch, s2.nsamples)
    assert [x[0] for x in r1["b"]] == [x[0] for x in r2["b"]] and abs(r1["b"][0][2] - r2["b"][0][2]) <= 1


def test_stream_triage_gate_removed_reads_are_never_chosen():
    st = StreamTriage(D=2, min_bases=0); out = st.push(["x", "y"], {"x": 5000, "y": 5000}, {}, eligible=[True, False]); assert out == [("x", True), ("y", False)]


def test_amplicon_triage_skips_repeats_and_names_a_neighbour():
    a = _signal(30000, 1); at = AmpliconTriage(D=3, sim=0.8, hnsw_ef=0); names = ["r0", "r1", "r2", "r3", "r4"]; res = []
    for n in names: res += at.push([n], [a.copy() + np.random.default_rng(len(n) + int(n[1])).integers(-2, 3, len(a)).astype(np.int16)])
    kept = [c for _, c, _, _ in res]; assert kept[0] and not all(kept)
    nb = [x for _, c, _, x in res if not c]; assert nb and all(len(x) > 0 and set(x) <= {"r0", "r1", "r2", "r3", "r4"} for x in nb)


def test_correct_abundance_votes_with_neighbours():
    dec = {"a": (True, []), "b": (True, []), "c": (False, ["a"]), "d": (False, ["b", "a", "a"]), "e": (False, [])}
    kept, corr = correct_abundance(dec, {"a": "X", "b": "Y"}); assert kept == {"X": 1, "Y": 1} and corr == {"X": 3, "Y": 1}
