"""Nirai merge: improve the base calls of a read with the calls of overlapping reads (no reference, no training, no raw-signal alignment).

Every read is basecalled once, by any basecaller. Partners come from both strands (default): minimap2 compares the called letters of all reads with each other, and partners read from the opposite strand are turned
around first. A basecaller's repeated mistakes mostly differ between the strands, so the two strands correct each other. With strands="same" the seeder's overlaps (`nirai triage --overlaps FILE`, same strand only) are used instead.
Exact 10-letter matches refine the position, a banded alignment lines the partner's letters up with the read, and each position is decided by a vote weighted by base quality. A partner is ignored where fewer than 60% of the
~100 neighbouring letters agree.

Reads without partners come out unchanged. Merged reads share information, so they are NOT independent observations: do not use them as extra evidence for rare variants (a minority variant can be outvoted).
Needs a C compiler on first use (`cc`), and pysam for BAM input (pip install ".[merge]"); FASTQ needs nothing extra.
"""
import collections, ctypes, gzip, os, shutil, subprocess, tempfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "merge_calls.c")
_V = ctypes.c_void_p; _lib = None
BAND, SLACK, GAP = 48, 800, 1.5      # half band (letters) after refinement; search range of the refinement; gap penalty
MAX_DIV = 0.70                       # partners more different than this share of what the qualities predict are dropped (letter_partners)
MAX_LIST = 24                        # best-scoring partners looked at per read
_CODE = np.zeros(256, np.uint8); _CODE[[ord(c) for c in "ACGTacgt"]] = [0, 1, 2, 3] * 2
_PROB = np.clip(1 - 10 ** (-np.arange(256) / 10.0), 0.3, 0.999).astype(np.float32)


def _load():
    global _lib
    if _lib is not None: return _lib
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not cc: raise RuntimeError("nirai merge needs a C compiler (cc, gcc or clang)")
    d = os.path.join(os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")), "nirai"); os.makedirs(d, exist_ok=True); so = os.path.join(d, "libmerge_calls.so")
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(_SRC):
        fd, tmp = tempfile.mkstemp(suffix=".so", dir=d); os.close(fd); subprocess.run([cc, "-O3", "-shared", "-fPIC", "-o", tmp, _SRC], check=True, capture_output=True); os.replace(tmp, so)
    _lib = ctypes.CDLL(so); _lib.merge_read.restype = ctypes.c_int
    _lib.merge_read.argtypes = [ctypes.c_int, _V, _V, ctypes.c_int, _V, _V, _V, _V, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, _V, _V]
    return _lib


def profile(call):
    """(positions, codes, qualities) -> (positions as float64, probability of A,C,G,T per base)"""
    p, b, q = call; e = _PROB[q]; P = np.repeat(((1 - e) / 3)[:, None], 4, 1).astype(np.float32); P[np.arange(len(b)), b] = e; return p.astype(np.float64), P


def merge_call(call, partners, max_partners=8, band=BAND, slack=SLACK):
    """call: (sample position of each base, base codes 0-3, qualities). partners: [(call, span start, span end, slope, intercept)], best first; spans in samples of this read,
    partner sample = slope * x + intercept. Returns (sequence, mean number of partners used per base)."""
    n = len(call[0])
    if n == 0: return "", 0.0
    lib = _load(); bp, bq = profile(call); A = [profile(p[0]) for p in partners]; k = len(A); ln = np.array([len(a[0]) for a in A], np.int32); arr = _V * max(k, 1)
    PP = arr(*[a[0].ctypes.data for a in A]); PQ = arr(*[a[1].ctypes.data for a in A]); sp = np.array([p[1:5] for p in partners], np.float64).reshape(-1, 4)
    out = ctypes.create_string_buffer(6 * n + 1); u = ctypes.c_double()
    m = lib.merge_read(n, bp.ctypes.data, bq.ctypes.data, k, ln.ctypes.data, PP, PQ, sp.ctypes.data, max_partners, band, slack, GAP, out, ctypes.byref(u))
    return out.raw[:m].decode(), float(u.value)


def _even(n, nsamples): return ((np.arange(n) + 0.5) * nsamples / max(n, 1)).astype(np.int32)


def read_calls(path, nsamples):
    """Base calls from Dorado BAM/SAM (uses the move table if `--emit-moves` was on) or FASTQ(.gz). Without a move table the letters are spread evenly over the read's signal; the exact-match step corrects the drift.
    Returns (calls {name: (positions, codes, qualities)}, other {name: sequence}) - `other` = reads that are not in the overlap file (for example Dorado's split reads); they are passed through unchanged."""
    calls = {}; other = {}
    if path.endswith((".bam", ".sam", ".cram")):
        import pysam
        with pysam.AlignmentFile(path, check_sq=False) as f:
            for r in f:
                if r.is_secondary or r.is_supplementary or not r.query_sequence: continue
                n, s = r.query_name, r.get_forward_sequence(); q = r.get_forward_qualities()
                if n not in nsamples: other[n] = s; continue
                q = np.full(len(s), 10, np.uint8) if q is None else np.array(q, np.uint8); pos = None
                if r.has_tag("mv"):
                    mv = np.asarray(r.get_tag("mv")); pos = (np.flatnonzero(mv[1:]) + 0.5) * int(mv[0]) + (r.get_tag("ts") if r.has_tag("ts") else 0)
                calls[n] = (pos.astype(np.int32) if pos is not None and len(pos) == len(s) else _even(len(s), nsamples[n]), _CODE[np.frombuffer(s.encode(), np.uint8)], q)
    else:
        with (gzip.open if path.endswith(".gz") else open)(path, "rt") as f:
            while True:
                h = f.readline()
                if not h: break
                s = f.readline().strip(); f.readline(); q = f.readline().rstrip("\n"); n = h[1:].split()[0]
                if n not in nsamples: other[n] = s
                elif s: calls[n] = (_even(len(s), nsamples[n]), _CODE[np.frombuffer(s.encode(), np.uint8)], np.frombuffer(q.encode(), np.uint8) - 33)
    return calls, other


def write_overlaps(path, order, nsamples, chains):
    """order: reads in arrival order; chains: what `Seeder.add_reads_chains` returned"""
    with open(path, "w") as o:
        o.write("#nirai overlaps v1\n")
        for n in order: o.write(f"R\t{n}\t{nsamples[n]}\n")
        for n in order:
            for t, sc, lo, hi, sl, ic in chains.get(n, []): o.write(f"O\t{n}\t{t}\t{sc:.6g}\t{lo:.8g}\t{hi:.8g}\t{sl:.12g}\t{ic:.12g}\n")


def read_overlaps(path):
    ns = {}; ch = collections.defaultdict(list)
    with open(path) as f:
        if not f.readline().startswith("#nirai overlaps v1"): raise ValueError(f"{path} is not a nirai overlaps file (make it with `nirai triage --pod5 ... --overlaps FILE`)")
        for l in f:
            c = l.rstrip("\n").split("\t")
            if c[0] == "R": ns[c[1]] = int(c[2])
            else: ch[c[1]].append((c[2], *map(float, c[3:8])))
    return ns, ch


class _Every(dict):
    """stands for 'every read is known' (letters are enough, the signal length is not needed)"""
    def __contains__(s, k): return True
    def __missing__(s, k): return 1


def flip(call):
    """the same call read from the other strand (positions = letter index)"""
    return call[0], (3 - call[1][::-1]).astype(np.uint8), call[2][::-1].copy()


def letter_partners(calls, minimap2="minimap2", threads=4, keep=MAX_LIST, min_span=500, max_div=MAX_DIV):
    """All-vs-all overlaps of the called letters, both strands, no reference. calls: {name: (_, codes, qualities)}.
    Returns {name: [(partner, opposite strand?, start, end, slope, intercept)]} in letters, best first, the two strands taking turns, at most `keep` per read. An overlap is dropped when minimap2 finds
    the two reads more than max_div times as different as their base qualities predict (0 = off): this keeps most reads of a related species out."""
    P = ({}, {}); E = {i: float(np.mean(10 ** (-c[2].astype(np.float64) / 10))) if len(c[2]) else 1.0 for i, c in enumerate(calls.values())}
    def put(q, r, o, m, a, e, k, c):
        d = P[o].setdefault(q, {})
        if r not in d or m > d[r][0]: d[r] = (m, r, o, a, e, k, c)
        if len(d) > 8 * keep: P[o][q] = {x[1]: x for x in sorted(d.values(), reverse=True)[:keep]}
    names = list(calls); L = np.frombuffer(b"ACGT", np.uint8)
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "calls.fa")
        with open(f, "w") as o:
            for i, n in enumerate(names):
                if len(calls[n][1]): o.write(f">{i}\n{L[calls[n][1]].tobytes().decode()}\n")
        with open(os.path.join(d, "err"), "w+") as err:
            p = subprocess.Popen([minimap2, "-x", "ava-ont", "-t", str(max(1, threads)), f, f], stdout=subprocess.PIPE, stderr=err, text=True)
            for l in p.stdout:
                c = l.split("\t", 11); q, r = int(c[0]), int(c[5]); ql, a, e, rl, u, v, m = int(c[1]), int(c[2]), int(c[3]), int(c[6]), int(c[7]), int(c[8]), int(c[9]); o = c[4] == "-"
                if q == r or e - a < min_span or v <= u: continue
                if max_div:                      # more different than the two reads' own qualities explain: another strain or species
                    x = l.find("\tdv:f:")
                    if x > 0 and float(l[x + 6:].split("\t", 1)[0]) > max_div * (E[q] + E[r]): continue
                ur, aq, eq = (rl - v, ql - e, ql - a) if o else (u, a, e); k = (v - u) / (e - a); put(q, r, o, m, a, e, k, ur - k * a); k = (eq - aq) / (v - u); put(r, q, o, m, u, v, k, aq - k * u)
            if p.wait(): err.seek(0); raise RuntimeError("minimap2 failed: " + err.read()[-500:])
    out = {}
    for i, n in enumerate(names):
        S, O = (sorted(P[o].get(i, {}).values(), reverse=True) for o in (0, 1)); z = [x for j in range(max(len(S), len(O))) for x in (S[j:j+1] + O[j:j+1])][:keep]
        if z: out[n] = [(names[x[1]], *x[2:]) for x in z]
    return out


def merge_file(overlaps, calls_path, out, max_partners=8, min_score=1.0, earlier_only=False, threads=4, strands="both", minimap2="minimap2"):
    """Merge a whole call file; only reads present in it can be partners (so reads triage skipped never are). Writes FASTA. strands="both" needs minimap2; overlaps may then be None (needed only for earlier_only: it holds
    the arrival order). strands="same" uses the seeder's overlaps. Returns dict(reads, with_partner, mean_partners, passed_through, strands)."""
    if strands == "same" and not overlaps or earlier_only and not overlaps: raise ValueError("this setting needs the overlaps file from `nirai triage --overlaps`")
    if strands == "both" and not shutil.which(minimap2):
        if not overlaps: raise RuntimeError(f"minimap2 not found ({minimap2}): install it, or give the overlaps file and strands='same'")
        print("minimap2 not found: merging with same-strand partners only, which is less accurate"); strands = "same"
    ns, chains = read_overlaps(overlaps) if overlaps else ({}, {}); PT = collections.defaultdict(list)
    if strands == "both":
        calls, other = read_calls(calls_path, _Every()); rank = {n: i for i, n in enumerate(ns)}; calls = {n: (np.arange(len(c[1]), dtype=np.int32), *c[1:]) for n, c in calls.items()}
        LP = letter_partners(calls, minimap2, threads, keep=8 * MAX_LIST if earlier_only else MAX_LIST)
        def partners(n):
            z = LP.get(n, [])
            if earlier_only: z = [x for x in z if rank.get(x[0], 1 << 60) < rank.get(n, -1)][:MAX_LIST]
            return [(flip(calls[t]) if o else calls[t], *x) for t, o, *x in z]
    else:
        calls, other = read_calls(calls_path, ns)
        for n, lst in chains.items():
            for t, sc, lo, hi, sl, ic in lst:
                if sc < min_score or n not in calls or t not in calls: continue
                PT[n].append((sc, t, lo, hi, sl, ic))
                if not earlier_only and sl > 0: PT[t].append((sc, n, sl * lo + ic, sl * hi + ic, 1 / sl, -ic / sl))
        def partners(n): return [(calls[t], *x) for sc, t, *x in sorted(PT.get(n, []), reverse=True)[:MAX_LIST]]
    if calls: _load()      # compile once, before the threads start
    def one(n): return (n, *merge_call(calls[n], partners(n), max_partners))
    k = 0; base = tot = 0
    with open(out, "w") as o, ThreadPoolExecutor(max(1, threads)) as ex:
        for n, s, u in ex.map(one, calls, chunksize=20): o.write(f">{n} partners={u:.2f}\n{s}\n"); k += u > 0; tot += u * len(s); base += len(s)
        for n, s in other.items(): o.write(f">{n} partners=0.00\n{s}\n")
    return dict(reads=len(calls), with_partner=k, mean_partners=tot / max(base, 1), passed_through=len(other), strands=strands)
