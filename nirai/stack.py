"""Nirai Stack (research prototype): call the bases of one stretch of DNA from the signals of SEVERAL overlapping reads at once.

How it works
1. You have a backbone read and partner reads that overlap it (the seeder, `nirai.seeder`, finds them and gives a coarse start position in each partner).
2. Banded dynamic time warping (DTW) lines each partner's signal up with the backbone window. The mean mismatch after warping is the DTW COST of that partner (high cost = probably a bad alignment).
3. A small network reads the backbone and the aligned partners together. It also gets each partner's DTW cost as an input, so it can trust badly aligned partners less. Output: the bases of the window (CTC greedy decode, in the backbone read's orientation).

Scope and limits (see README): window of about 80 bases (about 1,000 samples at 5 kHz, 400 bases/s); trained on one bacterial genome (V. parahaemolyticus), tested also on K. pneumoniae; accuracy was measured per window, not per read; whole reads are not basecalled by this module; no Read Until.
Needs torch (pip install "nirai[seeder]"). DTW uses a small C function compiled on first use (needs `cc`); without a compiler a slow pure-Python version is used.
"""
import os, ctypes, shutil, subprocess, tempfile
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

T = 1000          # samples per read after resampling to the backbone window
DEC = 3           # DTW works on signals averaged in groups of 3 samples
SLK = 1600        # samples of slack before the coarse start (the seeder start is good to about a chunk)
ERR0 = 1200       # coarse start error covered by the DTW band, in samples
PEN = 0.3         # DTW step penalty
COST_MID, COST_SCALE = 0.4, 0.1
BASES = "ACGT"
DEFAULT_WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "stack_v1.pt")
READ_WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "stack_read_v1.pt")   # trained for whole-read calling (windows of 1200 samples, variable number of bases)
WIN = 1200        # window of `call_read`, samples (about 100 bases)
_C_SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "dtw_band.c")


def normalize(x):
    """median / MAD normalisation, clipped to +-4 (same as the seeder)"""
    x = np.asarray(x, np.float32); m = np.median(x)
    return np.clip((x - m) / (1.4826 * np.median(np.abs(x - m)) + 1e-6), -4, 4).astype(np.float32)


# ---------------------------------------------------------------- DTW
_lib = None


def _load_c():
    global _lib
    if _lib is not None: return _lib or None
    cc = shutil.which("cc") or shutil.which("gcc")
    if cc and os.path.exists(_C_SOURCE):
        d = os.path.join(os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")), "nirai"); os.makedirs(d, exist_ok=True); so = os.path.join(d, "libdtw_band.so")
        try:
            if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(_C_SOURCE):
                tmp = tempfile.mktemp(suffix=".so", dir=d); subprocess.run([cc, "-O2", "-shared", "-fPIC", "-o", tmp, _C_SOURCE, "-lm"], check=True, capture_output=True); os.replace(tmp, so)
            lib = ctypes.CDLL(so)
            lib.dtw_band.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p, ctypes.c_void_p]
            _lib = lib; return lib
        except Exception:
            pass
    _lib = False; return None


def _dtw_py(a, b, off, B, pen):
    """pure-Python version of data/dtw_band.c (slow; used only when no C compiler is found). Returns (jpath, total) or None"""
    n, m = len(a), len(b); W = 2 * B + 1; INF = 1e30; mv = np.zeros((n, W), np.uint8); prev = np.full(W, INF); cur = np.full(W, INF)
    for i in range(n):
        c = off + i
        for k in range(W):
            j = c - B + k; v = INF; d = 0
            if 0 <= j < m:
                cost = abs(a[i] - b[j])
                if i == 0: v = cost; d = 3
                else:
                    pc = off + i - 1; kd = (j - 1) - (pc - B); kv = j - (pc - B); best = INF; bd = 0
                    if 0 <= kd < W and prev[kd] < INF: best = prev[kd]; bd = 0
                    if 0 <= kv < W and prev[kv] < INF and prev[kv] + pen < best: best = prev[kv] + pen; bd = 1
                    if k > 0 and cur[k - 1] < INF and cur[k - 1] + pen < best: best = cur[k - 1] + pen; bd = 2
                    if best < INF: v = best + cost; d = bd
            cur[k] = v; mv[i, k] = d
        prev, cur = cur, prev
    kb = int(np.argmin(prev))
    if prev[kb] >= INF: return None
    total = float(prev[kb]); s = np.zeros(n); cnt = np.zeros(n, int); i, k = n - 1, kb
    while i >= 0 and 0 <= k < W:
        j = off + i - B + k; s[i] += j; cnt[i] += 1; d = mv[i, k]
        if d == 3: break
        if d == 0: pc = off + i - 1; k = (j - 1) - (pc - B); i -= 1
        elif d == 1: pc = off + i - 1; k = j - (pc - B); i -= 1
        else: k -= 1
    return np.where(cnt > 0, s / np.maximum(cnt, 1), -1.0).astype(np.float32), total


def dtw_band(a, b, off, B, pen=PEN):
    """banded subsequence DTW of a (n points) inside b (m points); free start and end in b; band |j - (off + i)| <= B.
    Returns (jpath, total): jpath[i] = mean matched index in b for row i (-1 = none); or None if no path exists."""
    a = np.ascontiguousarray(a, np.float32); b = np.ascontiguousarray(b, np.float32); lib = _load_c()
    if lib is None: return _dtw_py(a, b, off, B, pen)
    jp = np.full(len(a), -1, np.float32); tot = ctypes.c_float()
    if lib.dtw_band(a.ctypes.data, len(a), b.ctypes.data, len(b), off, B, ctypes.c_float(pen), jp.ctypes.data, ctypes.byref(tot)) != 0: return None
    return jp, float(tot.value)


def _robust(x): m = np.median(x); return m, 1.4826 * np.median(np.abs(x - m)) + 1e-6


def _dec(x): n = len(x) // DEC; return x[:n * DEC].reshape(n, DEC).mean(1).astype(np.float32)


def align(backbone, sb0, sb1, other, start):
    """Align read `other` to the backbone window [sb0, sb1) (sample indices into `backbone`).
    `start` = coarse sample position in `other` where the window begins (from the seeder match, see `start_from_chain`).
    Both signals are normalised read signals (use `normalize`). Returns (signal of `other` on the window's time grid [T], DTW cost) or None."""
    n = sb1 - sb0; A = backbone[sb0:sb1].astype(np.float32); ma, sda = _robust(A); ad = _dec((A - ma) / sda)
    s0 = max(0, int(start) - SLK); seg = other[s0:s0 + int(1.3 * n) + 2 * SLK].astype(np.float32)
    if len(seg) < n // 2 or len(ad) < 20: return None
    mb, sdb = _robust(seg); bd = _dec((seg - mb) / sdb); r = dtw_band(ad, bd, SLK // DEC, int((ERR0 + 0.15 * n) // DEC))
    if r is None: return None
    jp, total = r; good = jp >= 0
    if good.sum() < 20: return None
    tt = np.arange(n); jj = np.interp(tt / DEC, np.flatnonzero(good) + 0.5, jp[good] * DEC + DEC / 2); sk = s0 + np.interp(np.linspace(0, n - 1, T), tt, jj)
    if sk[0] < 0 or sk[-1] > len(other) - 1: return None
    lo_ = int(np.floor(sk.min())); hi_ = int(np.ceil(sk.max())) + 2; part = other[lo_:hi_].astype(np.float32)      # only the stretch the path touches (sk.min to sk.max): same values as interpolating the whole read, without copying it for every window
    return np.interp(sk, np.arange(lo_, lo_ + len(part)), part).astype(np.float32), total / len(ad)


def start_from_chain(matches, sb0):
    """coarse start in a partner read from the seeder's chained chunk matches [(centre in backbone, centre in partner), ...]: a straight line through them, read at sample sb0"""
    m = np.asarray(matches, float)
    if len(m) < 2 or np.ptp(m[:, 0]) == 0: return float(m[0, 1] + sb0 - m[0, 0]) if len(m) else None
    sl, ic = np.polyfit(m[:, 0], m[:, 1], 1); return float(sl * sb0 + ic)


# ---------------------------------------------------------------- model
class StackNet(nn.Module):
    """shared conv encoder per read -> weighted mean + max over reads -> 2-layer BiGRU -> CTC over blank,A,C,G,T. cost features per read: [(cost - 0.4) / 0.1, is_backbone]"""
    def __init__(s, use_cost=True):
        super().__init__(); s.usecost = use_cost
        s.enc = nn.Sequential(nn.Conv1d(1, 32, 9, 1, 4), nn.BatchNorm1d(32), nn.GELU(), nn.Conv1d(32, 64, 9, 2, 4), nn.BatchNorm1d(64), nn.GELU(), nn.Conv1d(64, 128, 9, 2, 4), nn.BatchNorm1d(128), nn.GELU())
        s.fuse = nn.Linear(256, 128); s.rnn = nn.GRU(128, 128, 2, batch_first=True, bidirectional=True); s.out = nn.Linear(256, 5)
        s.cemb = nn.Linear(2, 128); s.cw = nn.Sequential(nn.Linear(2, 16), nn.GELU(), nn.Linear(16, 1))

    def forward(s, x, m, cf):   # x [B,N,T], m [B,N] bool (real read), cf [B,N,2]
        b, n, t = x.shape; fv = s.enc(x[m][:, None, :]); f = torch.zeros(b, n, fv.shape[1], fv.shape[2]); f[m] = fv; mm = m[:, :, None, None]
        if s.usecost: f = f + s.cemb(cf)[:, :, :, None]; w = torch.sigmoid(s.cw(cf))[:, :, :, None]
        else: w = torch.ones(b, n, 1, 1)
        wm = w * mm; mean = (f * wm).sum(1) / wm.sum(1).clamp(min=1e-3); mx = (f * w).masked_fill(~mm, -1e4).max(1).values
        h = F.gelu(s.fuse(torch.cat([mean, mx], 1).transpose(1, 2))); h, _ = s.rnn(h); return s.out(h).log_softmax(-1)


def cost_features(costs):
    """costs of the partners (backbone first slot is added here) -> float32 [N+1, 2]"""
    f = np.zeros((len(costs) + 1, 2), np.float32); f[0, 1] = 1.0; f[1:, 0] = (np.asarray(costs, np.float32) - COST_MID) / COST_SCALE; return f


def decode(logp):
    """greedy CTC decode of log-probs [F, 5] (or [B, F, 5]) -> string (or list of strings)"""
    one = logp.dim() == 2; lp = logp[None] if one else logp; out = []
    for s in lp.argmax(-1).numpy():
        prev = 0; o = []
        for c in s:
            if c != prev and c != 0: o.append(BASES[c - 1])
            prev = c
        out.append("".join(o))
    return out[0] if one else out


class StackCaller:
    def __init__(self, weights=None, threads=None):
        if threads: torch.set_num_threads(threads)
        self.net = StackNet(True); self.net.load_state_dict(torch.load(weights or DEFAULT_WEIGHTS, map_location="cpu")); self.net.eval()

    def call(self, backbone, sb0, sb1, partners, max_partners=3):
        """Bases of the backbone window [sb0, sb1) called together with its partners.
        backbone: raw signal of the backbone read; partners: list of (raw signal, coarse start sample of the window in that read).
        The window should be about 1,000 samples (80 bases). The `max_partners` partners with the lowest DTW cost are used (the model was tested with 3).
        Returns (bases, info) with info = dict(costs=[...], used=int); with no usable partner this is a single-read call."""
        bb = normalize(backbone); xb = bb[sb0:sb1]; grid = np.interp(np.linspace(0, len(xb) - 1, T), np.arange(len(xb)), xb).astype(np.float32); al = []
        for sig, start in partners:
            if start is None: continue
            o = align(bb, sb0, sb1, normalize(sig), start)
            if o is not None: al.append(o)
        al.sort(key=lambda o: o[1]); al = al[:max_partners]; n = 1 + len(al)
        X = torch.from_numpy(np.stack([grid] + [o[0] for o in al]))[None]; M = torch.ones(1, n, dtype=torch.bool); CF = torch.from_numpy(cost_features([o[1] for o in al]))[None]
        with torch.no_grad(): lp = self.net(X, M, CF)[0]
        return decode(lp), dict(costs=[o[1] for o in al], used=len(al))

    def call_read(self, backbone, partners, first=0, end=None, max_partners=3, min_windows=1, stride=900, max_align=3, batch=32, workers=4):
        """Bases of a whole backbone read (or of its samples [first, end)): windows of 1,200 samples every `stride` samples, each called together with its partners; only the middle `stride` samples of each call are kept, then the pieces are joined.
        partners: [(raw signal, span start, span end, slope, intercept)] in backbone sample units, best seeder score first (what `Seeder.partners` returns, signal added by you; or `partners_from_chains`). A partner is used for a window only if the window lies inside its span; its coarse start is slope * window start + intercept.
        DEFAULT (fast) path: stride 900, only the first `max_align` = 3 covering partners of each window (by seeder score) are aligned, windows are batched (`batch`) through the network and aligned on `workers` threads. On 60 Klebsiella reads (4 cores) this took 0.62 s per 98k-sample read against 1.31 s for the earlier setting (`stride=600, max_align=8`), at 84.07% against 84.89% identity (one mix, 60 reads: differences under about 0.5 points are noise).
        `stride=600, max_align=8` reproduces the earlier behaviour (whole-read weights `stack_read_v1.pt`). Returns (bases, info) with info = dict(windows=int, mean_partners=float)."""
        if getattr(self, "_net_read", None) is None:
            self._net_read = StackNet(True); self._net_read.load_state_dict(torch.load(READ_WEIGHTS, map_location="cpu")); self._net_read.eval()
        bb = normalize(backbone).astype(np.float32); end = len(bb) if end is None else min(int(end), len(bb)); first = int(first); S = WIN; stride = int(min(max(stride, 100), S))
        wins = []; s0 = first
        while s0 + S <= end: wins.append(s0); s0 += stride
        if wins and end - S > wins[-1] + 100: wins.append(end - S)
        if len(wins) < min_windows or not wins: return "", dict(windows=0, mean_partners=0.0)
        P = [(normalize(sg).astype(np.float32), lo, hi, sl, ic) for sg, lo, hi, sl, ic in partners]
        off = (S - stride) // 2; kb = [first] + [min(w + off + stride, end) for w in wins[:-1]] + [end]
        def one(w0):
            xb = bb[w0:w0 + S]; grid = np.interp(np.linspace(0, len(xb) - 1, T), np.arange(len(xb)), xb).astype(np.float32); al = []
            for sg, lo, hi, sl, ic in P:
                if len(al) >= max_align: break
                if not (lo <= w0 and w0 + S <= hi): continue
                o = align(bb, w0, w0 + S, sg, sl * w0 + ic)
                if o is not None: al.append(o)
            al.sort(key=lambda o: o[1]); al = al[:max_partners]; n = len(al)
            X = np.zeros((1 + max_partners, T), np.float32); X[0] = grid; cf = np.zeros((1 + max_partners, 2), np.float32); cf[0, 1] = 1.0; mk = np.zeros(1 + max_partners, bool); mk[0] = True
            for i, o in enumerate(al): X[1 + i] = o[0]; cf[1 + i] = cost_features([o[1]])[1]; mk[1 + i] = True
            return X, mk, cf, n
        if workers and workers > 1 and len(wins) > 1:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(workers) as ex: R = list(ex.map(one, wins))
        else: R = [one(w) for w in wins]
        X = torch.from_numpy(np.stack([r[0] for r in R])); Mk = torch.from_numpy(np.stack([r[1] for r in R])); CF = torch.from_numpy(np.stack([r[2] for r in R])); seq = []
        with torch.no_grad(): lp = torch.cat([self._net_read(X[i:i + batch], Mk[i:i + batch], CF[i:i + batch]) for i in range(0, len(R), batch)])
        for k, w0 in enumerate(wins):
            prev = 0
            for f, c in enumerate(lp[k].argmax(-1).numpy()):
                if c != prev and c != 0 and kb[k] <= w0 + (f + 0.5) * S / lp.shape[1] < kb[k + 1]: seq.append(BASES[c - 1])
                prev = c
        return "".join(seq), dict(windows=len(wins), mean_partners=float(np.mean([r[3] for r in R])))
