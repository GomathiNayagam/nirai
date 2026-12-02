"""Do chain DENSITY and a SIMILARITY-WEIGHTED score fix human precision better than 'cutoff + V matches'?  Offline on saved votes (hg002_zeroshot_pairs.py, PREFILTER=slope).
Per candidate pair (K=3 ranks, crowd gap > 0.08): take the best slope-consistent chain (slope 0.55-1.8, tol 0.1 + 600 samples, first 40 matches by query position) and compute
  n = chain matches; dens = n / (chain extent in query samples / STEP + 1)  (a true overlap of length L should match at about every chunk; a repeat island gives a short, sparse chain);
  score = sum of (sim - 0.70) over the chain (strong matches count more than weak ones).
Rules: base (n >= V) | dens (n >= 3 and dens >= d) | simw (n >= 3 and score >= T) | both.  All label-free at run time; the reference only scores them here.
usage: VOTES=file TAG=name STEP=500 hg002_chain_score.py -> results/nirai_seeder_hg002_chain_score.txt"""
import os, pickle, numpy as np
d = pickle.load(open(os.environ['VOTES'], 'rb')); votes, ext, inreg = d['votes'], d['ext'], np.array(d['inreg']); TAG = os.environ.get('TAG', 'x'); STEP = int(os.environ.get('STEP', 500))
OUT = open(os.path.expanduser('~/thusumbu_repo/results/nirai_seeder_hg002_chain_score.txt'), 'a')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); OUT.write(s + '\n'); OUT.flush()
ch = np.array([e[0] for e in ext]); sd = np.array([e[1] for e in ext]); a = np.array([e[2] for e in ext]); b = np.array([e[3] for e in ext]); reg = np.flatnonzero(inreg); tp = {}
for k, i in enumerate(reg):
    js = reg[:k]; ok = (sd[js] == sd[i]) & (np.minimum(b[js], b[i]) - np.maximum(a[js], a[i]) > 0)
    for j in js[ok]: tp[(int(i), int(j))] = int(min(b[i], b[j]) - max(a[i], a[j]))
def chain(pts, tol=0.1, slack=600, smin=0.55, smax=1.8):
    """pts: array (n,3) of (ci, cj, sim) sorted by ci. returns member mask of the best slope chain"""
    n = len(pts); P_, Q_ = pts[:, 0], pts[:, 1]; best = (1, None)
    for x in range(n):
        di, dj = P_ - P_[x], Q_ - Q_[x]; ys = np.flatnonzero((di > 0) & (dj > 0) & (dj >= smin * di) & (dj <= smax * di))
        if len(ys) == 0: continue
        s = dj[ys] / di[ys]; M = (di[None, :] > 0) & (dj[None, :] > 0) & (np.abs(dj[None, :] - s[:, None] * di[None, :]) <= tol * di[None, :] + slack)
        cnt = M.sum(1) + 1
        if cnt.max() > best[0]: m = M[cnt.argmax()].copy(); m[x] = True; best = (int(cnt.max()), m)
    return best[1] if best[1] is not None else np.zeros(n, bool)
F = []   # (i, j, n, dens, score, meansim)
for i, tg in votes.items():
    for j, vv in tg.items():
        u = {}
        for r in vv:
            if r[2] < 3 and r[4] > 0.08: u[(int(r[0]), int(r[1]))] = max(u.get((int(r[0]), int(r[1])), 0), float(r[3]))
        if len(u) < 3: continue
        pts = np.array(sorted((x, y, s) for (x, y), s in u.items()))[:40]; m = chain(pts)
        if m.sum() < 3: continue
        c = pts[m]; ext_ = (c[:, 0].max() - c[:, 0].min()) / STEP + 1; F.append((i, j, int(m.sum()), m.sum() / ext_, float((c[:, 2] - 0.70).clip(0).sum()), float(c[:, 2].mean())))
F = np.array(F); bins = [(500, 1000), (1000, 2000), (2000, 4000), (4000, 10 ** 9)]
isp = np.array([(ch[int(i)] == ch[int(j)]) and (sd[int(i)] == sd[int(j)]) and min(b[int(i)], b[int(j)]) - max(a[int(i)], a[int(j)]) >= 100 for i, j in F[:, :2]])
P(f'\n=== chain score ({TAG}), step {STEP}: candidate pairs with a chain of >= 3: {len(F)}; true region pairs {len(tp)}; votes {os.environ["VOTES"]} ===')
res = []
def ev(name, m):
    if m.sum() == 0: return
    R = set(zip(F[m, 0].astype(int), F[m, 1].astype(int))); pr = 100 * isp[m].mean(); rc = [100 * np.mean([k in R for k, o in tp.items() if lo <= o < hi]) for lo, hi in bins]
    P(f'{name}: reported {int(m.sum()):>6} precision {pr:5.1f}% | recall 500-1k {rc[0]:.1f} 1-2k {rc[1]:.1f} 2-4k {rc[2]:.1f} 4k+ {rc[3]:.1f}'); res.append((name, pr, rc[3], rc[2]))
n, dn, sc, ms = F[:, 2], F[:, 3], F[:, 4], F[:, 5]
for V in (3, 4, 5, 6): ev(f'base n>={V}', n >= V)
for dd in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8): ev(f'dens>={dd} (n>=3)', dn >= dd)
for T in (0.2, 0.4, 0.6, 0.8, 1.0, 1.3, 1.6, 2.0): ev(f'score>={T}', sc >= T)
for dd in (0.4, 0.6):
    for T in (0.4, 0.8, 1.2): ev(f'dens>={dd} & score>={T}', (dn >= dd) & (sc >= T))
for mm in (0.78, 0.8, 0.82, 0.85): ev(f'mean sim>={mm} (n>=3)', ms >= mm)
P('best 4k+ recall at precision >= X, by family:')
for X in (70, 80, 90):
    for fam in ('base', 'dens>=', 'score>=', 'dens>=0.4 &', 'dens>=0.6 &', 'mean'):
        c = [r for r in res if r[0].startswith(fam) and r[1] >= X and not (fam == 'dens>=' and '&' in r[0])]
        if c: r = max(c, key=lambda r: r[2]); P(f'  precision>={X}% {fam:12s}: {r[0]} -> precision {r[1]:.1f}%, 4k+ recall {r[2]:.1f}, 2-4k {r[3]:.1f}')
P('CHAINSCORE_DONE')
