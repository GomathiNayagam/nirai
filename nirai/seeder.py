"""Learned overlap seeder: finds overlaps between nanopore reads from raw signal only (no basecalls, no reference, no organism label).

Each read is cut into 2000-sample chunks (stride 500). A small 1D CNN (333k parameters, frozen) turns every chunk into a 64-number unit vector, so chunks from the same place in
the genome land close together whatever the read. A new read is searched against the chunks of all EARLIER reads (exact inner-product search); matches are kept when
rank < 3 and similarity >= 0.70, a 'crowd' filter drops chunks whose 10th neighbour is nearly as close as the best (repeat-like), and a pair of reads is reported when >= 3 chunk
matches lie on one line (slope 0.55 to 1.8). The pair score is S = sum over the chain of max(similarity - 0.70, 0); the default rule reports pairs with S >= 1.0.

    from nirai.seeder import Seeder
    s = Seeder()
    recs = s.add_reads(names, signals)      # signals: raw int16/float arrays in arrival order; -> {name: [(earlier_read, start, end), ...]}
    s.qlen[name]                            # read length in base-like units (samples / 12.5)

Positions are in base-like units (samples / 12.5). Reads given in the same call do not see each other (as in a live run where reads arrive in mini-batches); later calls see all earlier reads.
Needs torch; faiss (optional) speeds up the search for large banks.
"""
import os, collections
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

CH = 2000; STRIDE = 500; K = 10; RANK = 3; MIN_SIM = 0.70; CROWD_GAP = 0.08; SAMPLES_PER_BASE = 12.5
DEFAULT_WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "seeder_v4.pt")


class Encoder(nn.Module):
    def __init__(s):
        super().__init__(); L = []; c = 1
        for o, k in ((32, 9), (64, 9), (96, 9), (128, 9), (128, 5)): L += [nn.Conv1d(c, o, k, 2, k // 2), nn.BatchNorm1d(o), nn.GELU()]; c = o
        s.f = nn.Sequential(*L, nn.AdaptiveAvgPool1d(8), nn.Flatten(), nn.Linear(1024, 64))
    def forward(s, x): return F.normalize(s.f(x), dim=1)


def load_encoder(path=None):
    net = Encoder(); net.load_state_dict(torch.load(path or DEFAULT_WEIGHTS, map_location="cpu")); return net.eval()


def normalize(x):
    """median / MAD normalisation, clipped to +-4 (the scale of the raw signal does not matter)"""
    x = np.asarray(x, np.float32); m = np.median(x); return np.clip((x - m) / (1.4826 * np.median(np.abs(x - m)) + 1e-6), -4, 4).astype(np.float16)


def chain(pts, tol=0.1, slack=600, smin=0.55, smax=1.8):
    """largest set of chunk matches (query centre, target centre) on one line: boolean mask over pts (n, >=2)"""
    n = len(pts); P_, Q_ = pts[:, 0], pts[:, 1]; best = (1, None)
    for x in range(n):
        di, dj = P_ - P_[x], Q_ - Q_[x]; ys = np.flatnonzero((di > 0) & (dj > 0) & (dj >= smin * di) & (dj <= smax * di))
        if len(ys) == 0: continue
        s = dj[ys] / di[ys]; M = (di[None, :] > 0) & (dj[None, :] > 0) & (np.abs(dj[None, :] - s[:, None] * di[None, :]) <= tol * di[None, :] + slack)
        cnt = M.sum(1) + 1
        if cnt.max() > best[0]: m = M[cnt.argmax()].copy(); m[x] = True; best = (int(cnt.max()), m)
    return best[1] if best[1] is not None else np.zeros(n, bool)


def pair_score(votes, crowd=True, max_matches=40):
    """votes: [(query centre, target centre, similarity, gap)] of one read pair -> (S, first query centre, last query centre) or None"""
    u = {}
    for cq, ct, s, g in votes:
        if crowd and g <= CROWD_GAP: continue
        k = (cq, ct)
        if k not in u or s > u[k]: u[k] = s
    if len(u) < 3: return None
    pts = np.array(sorted((x, y, s) for (x, y), s in u.items()))[:max_matches]; m = chain(pts)
    if m.sum() < 3: return None
    c = pts[m]; return float((c[:, 2] - MIN_SIM).clip(0).sum()), int(c[:, 0].min()), int(c[:, 0].max())


class Seeder:
    def __init__(self, weights=None, min_score=1.0, crowd=True, threads=None, max_matches=40, run_once=True, hnsw_ef=None):
        if threads: torch.set_num_threads(threads)
        self.net = load_encoder(weights); self.min_score = min_score; self.crowd = crowd; self.max_matches = max_matches; self.run_once = run_once; self.score_scale = (15 * 32 / STRIDE) if run_once else 1.0   # run-once windows are 480 samples apart (not 500), so the score is multiplied by 480/500 to keep the same threshold meaning;  # run_once: run the conv layers once per read and pool windows from the frame features (about 3x faster encoding, windows every 480 samples); # max_matches: chunk matches of a pair that enter the chain, in position order (40 = validated setting; it limits a reported overlap to about 1.7 kb)
        self.bank = []; self.rid = []; self.pos = []; self.n = 0; self.names = []; self.qlen = {}; self.nsamples = {}; self._faiss = None
        try:
            import faiss
            if hnsw_ef:   # optional approximate search (HNSW): much faster for large banks, finds about 99.8% of the useful neighbours at hnsw_ef=256
                self._faiss = faiss.IndexHNSWFlat(64, 32, faiss.METRIC_INNER_PRODUCT); self._faiss.hnsw.efConstruction = 200; self._faiss.hnsw.efSearch = hnsw_ef
            else: self._faiss = faiss.IndexFlatIP(64)
        except Exception: pass

    def _embed_once(self, x):
        """same encoder, but the five convolutions run once over the whole read; each window (63 frames = 2016 samples, every 15 frames = 480 samples) is pooled from the frame features"""
        f_ = self.net.f
        with torch.no_grad():
            f = f_[:15](torch.from_numpy(x.astype(np.float32))[None, None])[0]
            st = [a for a in range(0, f.shape[1] - 63 + 1, 15) if a * 32 + CH <= len(x)]
            if not st: return np.zeros((0, 64), np.float32), np.zeros(0, np.int64)
            w = torch.stack([torch.nn.functional.adaptive_avg_pool1d(f[:, a:a + 63][None], 8)[0].flatten() for a in st])
            E = torch.nn.functional.normalize(f_[17](w), dim=1).numpy()
        return np.ascontiguousarray(E, np.float32), np.array(st, np.int64) * 32 + CH // 2

    def _embed(self, sig):
        if self.run_once: return self._embed_once(normalize(sig))
        x = normalize(sig); cs = np.arange(CH // 2, len(x) - CH // 2, STRIDE)
        if len(cs) == 0: return np.zeros((0, 64), np.float32), cs
        with torch.no_grad():
            E = np.concatenate([self.net(torch.from_numpy(np.stack([x[c - CH // 2: c + CH // 2].astype(np.float32) for c in cs[i:i + 256]]))[:, None]).numpy() for i in range(0, len(cs), 256)])
        return np.ascontiguousarray(E, np.float32), cs

    def _search(self, E):
        if self._faiss is not None: return self._faiss.search(E, K)
        B = torch.from_numpy(np.concatenate(self.bank)); Q = torch.from_numpy(E); best_s = best_i = None
        for lo in range(0, len(B), 200000):
            s, i = (Q @ B[lo:lo + 200000].T).topk(min(K, len(B) - lo), dim=1); i = i + lo
            if best_s is None: best_s, best_i = s, i
            else: s2, j = torch.cat([best_s, s], 1).topk(K, dim=1); best_i = torch.cat([best_i, i], 1).gather(1, j); best_s = s2
        return best_s.numpy(), best_i.numpy()

    def partners(self, name, signal, min_score=0.5):
        """Partner reads of ONE read, for Nirai Stack. Searches the bank (reads added with `add_reads`; the read itself is skipped by name) and returns
        [(partner name, score, span start, span end, slope, intercept)] best score first. Span = samples of this read covered by the chained chunk matches;
        slope and intercept map a sample position in this read to the partner (partner sample = slope * x + intercept). Use `min_score` 0.5 (Stack was tested with it)."""
        E, cs = self._embed(signal)
        if len(E) == 0 or not self.n: return []
        D_, I_ = self._search(E); rid_all = np.array(self.rid, np.int64); pos_all = np.array(self.pos, np.int64); votes = collections.defaultdict(list)
        me = self.names.index(name) if name in self.names else -1
        for q in range(len(E)):
            gap = float(D_[q, 0] - D_[q, K - 1])
            for rk in range(min(RANK, D_.shape[1])):
                t = I_[q, rk]
                if t >= 0 and D_[q, rk] >= MIN_SIM and rid_all[t] != me: votes[int(rid_all[t])].append((int(cs[q]), int(pos_all[t]), float(D_[q, rk]), gap))
        out = []
        for j, vv in votes.items():
            if len(vv) < 3: continue
            u = {}
            for cq, ct, s, g in vv:
                if self.crowd and g <= CROWD_GAP: continue
                if (cq, ct) not in u or s > u[(cq, ct)]: u[(cq, ct)] = s
            if len(u) < 3: continue
            pts = np.array(sorted((x, y, s) for (x, y), s in u.items()))[:self.max_matches]; m = chain(pts)
            if m.sum() < 3: continue
            c = pts[m]; sc = float((c[:, 2] - MIN_SIM).clip(0).sum()) * self.score_scale
            if sc < min_score: continue
            sl, ic = np.polyfit(c[:, 0], c[:, 1], 1) if len(c) > 2 and np.ptp(c[:, 0]) > 0 else (1.0, 0.0)
            out.append((self.names[j], sc, float(c[:, 0].min() - CH // 2), float(c[:, 0].max() + CH // 2), float(sl), float(ic)))
        return sorted(out, key=lambda o: -o[1])

    def add_reads(self, names, signals):
        """Add reads in arrival order. Returns {name: [(target_name, start, end)]} for pairs with S >= min_score; start/end are positions on the new read in base-like units."""
        emb = []; recs = {}
        for nm, sig in zip(names, signals):
            self.names.append(nm); self.nsamples[nm] = len(sig); self.qlen[nm] = int(len(sig) / SAMPLES_PER_BASE); recs[nm] = []; emb.append(self._embed(sig))
        rid_all = np.array(self.rid, np.int64); pos_all = np.array(self.pos, np.int64); first = len(self.names) - len(names)
        if self.n:
            ne = [len(E) for E, _ in emb]; DD, II = self._search(np.ascontiguousarray(np.concatenate([E for E, _ in emb]), np.float32)) if sum(ne) else (None, None); off = np.r_[0, np.cumsum(ne)]   # one search for the whole block (same results, much faster than one call per read)
            for k, (E, cs) in enumerate(emb):
                if len(E) == 0: continue
                D_, I_ = DD[off[k]:off[k + 1]], II[off[k]:off[k + 1]]; votes = collections.defaultdict(list); nm = names[k]
                for q in range(len(E)):
                    gap = float(D_[q, 0] - D_[q, K - 1])
                    for rk in range(min(RANK, D_.shape[1])):
                        t = I_[q, rk]
                        if t >= 0 and D_[q, rk] >= MIN_SIM: votes[int(rid_all[t])].append((int(cs[q]), int(pos_all[t]), float(D_[q, rk]), gap))
                for j, vv in votes.items():
                    if len(vv) < 3: continue
                    r = pair_score(vv, self.crowd, self.max_matches)
                    if r is not None and r[0] * self.score_scale >= self.min_score:
                        recs[nm].append((self.names[j], int(max(0, r[1] - CH // 2) / SAMPLES_PER_BASE), int(min(len(signals[k]), r[2] + CH // 2) / SAMPLES_PER_BASE)))
        for k, (E, cs) in enumerate(emb):          # reads of this call join the bank only after all of them were searched
            if len(E) == 0: continue
            if self._faiss is not None: self._faiss.add(E)
            else: self.bank.append(E)
            self.rid += [first + k] * len(cs); self.pos += [int(c) for c in cs]; self.n += len(cs)
        return recs
