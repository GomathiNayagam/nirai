import shutil
import numpy as np
import pytest
from nirai import merge as M

pytestmark = pytest.mark.skipif(not (shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")), reason="no C compiler")


def _copy(g, rate, rng):
    """noisy copy of a sequence with substitutions, insertions and deletions"""
    o = []
    for c in g:
        u = rng.random()
        if u < rate / 3: continue
        o.append("ACGT"[rng.integers(4)] if u < 2 * rate / 3 else c)
        if u > 1 - rate / 3: o.append("ACGT"[rng.integers(4)])
    return "".join(o)


def _call(s, ns): return M._even(len(s), ns), M._CODE[np.frombuffer(s.encode(), np.uint8)], np.full(len(s), 12, np.uint8)


def _dist(a, b):
    p = np.arange(len(b) + 1); bb = np.frombuffer(b.encode(), np.uint8)
    for i, c in enumerate(a.encode(), 1):
        q = np.minimum(p[1:] + 1, p[:-1] + (bb != c)); q = np.r_[i, q]; p = np.minimum.accumulate(q - np.arange(len(q))) + np.arange(len(q))
    return int(p[-1])


@pytest.fixture
def data():
    rng = np.random.default_rng(3); g = "".join("ACGT"[i] for i in rng.integers(0, 4, 3000)); return g, [_copy(g, 0.09, rng) for _ in range(5)], rng


def test_partners_remove_errors(data):
    g, r, _ = data; ns = 3000 * 12; full = (0.0, float(ns), 1.0, 0.0)
    s, u = M.merge_call(_call(r[0], ns), [(_call(x, ns), *full) for x in r[1:]]); assert u > 3 and _dist(s, g) < 0.4 * _dist(r[0], g)


def test_no_partner_and_wrong_partner_change_nothing(data):
    g, r, rng = data; ns = 36000; junk = "".join("ACGT"[i] for i in rng.integers(0, 4, 3000))
    assert M.merge_call(_call(r[0], ns), []) == (r[0], 0.0); s, u = M.merge_call(_call(r[0], ns), [(_call(junk, ns), 0.0, 36000.0, 1.0, 0.0)]); assert s == r[0] and u == 0


def test_empty_and_short_calls(data):
    _, r, _ = data; assert M.merge_call(_call("", 100), []) == ("", 0.0); assert M.merge_call(_call("ACGT", 48), [(_call(r[1], 36000), 0.0, 48.0, 1.0, 0.0)])[0] == "ACGT"


def test_merge_file_roundtrip(tmp_path, data):
    from nirai.cli import main
    g, r, _ = data; ns = {f"r{i}": 36000 for i in range(5)}; ch = {f"r{i}": [(f"r{j}", 5.0, 0.0, 36000.0, 1.0, 0.0) for j in range(i)] for i in range(5)}
    M.write_overlaps(tmp_path / "p.tsv", list(ns), ns, ch); fq = tmp_path / "c.fastq"; fq.write_text("".join(f"@r{i}\n{r[i]}\n+\n{'-' * len(r[i])}\n" for i in (0, 1, 2, 4)) + "@split\nACGT\n+\n----\n")
    def run(*x):
        main(["merge", "--overlaps", str(tmp_path / "p.tsv"), "--calls", str(fq), "-o", str(tmp_path / "o.fa"), *x]); t = (tmp_path / "o.fa").read_text().split("\n"); return {t[i][1:].split()[0]: t[i + 1] for i in range(0, len(t) - 1, 2)}
    a = run(); assert set(a) == {"r0", "r1", "r2", "r4", "split"} and a["split"] == "ACGT" and _dist(a["r0"], g) < _dist(r[0], g)      # r3 was not basecalled: no output, no vote
    b = run("--earlier-only"); assert b["r0"] == r[0] and _dist(b["r4"], g) < _dist(r[4], g)
    bad = tmp_path / "bad.tsv"; bad.write_text("x\n")
    with pytest.raises(ValueError): M.read_overlaps(bad)


def test_bam_with_and_without_moves(tmp_path):
    pysam = pytest.importorskip("pysam"); f = str(tmp_path / "c.bam")
    with pysam.AlignmentFile(f, "wb", header={"HD": {"VN": "1.6"}}) as o:
        for n, mv in (("a", True), ("b", False)):
            x = pysam.AlignedSegment(); x.query_name = n; x.query_sequence = "ACGT"; x.query_qualities = pysam.qualitystring_to_array("5555"); x.flag = 4
            if mv: import array; x.set_tag("mv", array.array("b", [6, 1, 0, 1, 1, 0, 1])); x.set_tag("ts", 10)
            o.write(x)
    c, other = M.read_calls(f, {"a": 100, "b": 100}); assert c["a"][0].tolist() == [13, 25, 31, 43] and c["b"][0].tolist() == [12, 37, 62, 87] and c["a"][2].tolist() == [20] * 4 and not other
