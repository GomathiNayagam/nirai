"""Speed-aware chain check vs the fixed-speed check, scored offline on votes stored with PREFILTER=slope (hg002_zeroshot_pairs.py).
Rules (all: K=3 ranks, hard crowd gap > GAP): fixed = matches must keep the same speed within tol (the old rule); slope = matches may lie on a line with any slope 0.55-1.8 (speed ratio of the two reads is free).
Reports precision, recall by overlap length, and recall of >= 2 kb pairs by the speed ratio of the two reads.   usage: VOTES=... TAG=... hg002_slope_eval.py -> results/nirai_seeder_hg002_slope.txt"""
import os, glob, pickle, numpy as np
d = pickle.load(open(os.environ['VOTES'], 'rb')); votes, ext, inreg = d['votes'], d['ext'], np.array(d['inreg']); CH = d['chrom']; TAG = os.environ.get('TAG', 'v3')
OUT = open(os.path.expanduser('~/thusumbu_repo/results/nirai_seeder_hg002_slope.txt'), 'a')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); OUT.write(s + '\n'); OUT.flush()
ch = np.array([e[0] for e in ext]); sd = np.array([e[1] for e in ext]); a = np.array([e[2] for e in ext]); b = np.array([e[3] for e in ext])
need = {e for e, r in zip(ext, inreg) if r}; spd = {}
for lf in glob.glob(os.environ.get('LABS', '/data/nirai/hg002_labels_0428') + '/*.pkl'):
    for r, v in pickle.load(open(lf, 'rb')).items():
        k = (v['chrom'], v['strand'], int(v['ref'].min()), int(v['ref'].max()))
        if k in need and v['ref'].max() > v['ref'].min(): spd[k] = float(v['sample'].max() - v['sample'].min()) / float(v['ref'].max() - v['ref'].min())
sp = np.array([spd.get(e, np.nan) for e in ext]); reg = np.flatnonzero(inreg); tp = {}
for k, i in enumerate(reg):
    js = reg[:k]; ok = (sd[js] == sd[i]) & (np.minimum(b[js], b[i]) - np.maximum(a[js], a[i]) > 0)
    for j in js[ok]: tp[(int(i), int(j))] = int(min(b[i], b[j]) - max(a[i], a[j]))
def fixed(v, tol, slack=600):
    v = sorted(set(v)); best = 0
    for x in range(len(v)):
        c = 1
        for y in range(x + 1, len(v)):
            di, dj = v[y][0] - v[x][0], v[y][1] - v[x][1]
            if di > 0 and dj > 0 and abs(dj - di) <= tol * di + slack: c += 1
        best = max(best, c)
    return best
def slope(v, tol, slack=600, smin=0.55, smax=1.8):
    v = sorted(set(v))[:30]; best = 1 if v else 0
    for x in range(len(v)):
        for y in range(x + 1, len(v)):
            di, dj = v[y][0] - v[x][0], v[y][1] - v[x][1]
            if di <= 0 or dj <= 0 or not (smin <= dj / di <= smax): continue
            s = dj / di; c = 2
            for z in range(y + 1, len(v)):
                zi, zj = v[z][0] - v[x][0], v[z][1] - v[x][1]
                if zi > 0 and zj > 0 and abs(zj - s * zi) <= tol * zi + slack: c += 1
            best = max(best, c)
    return best
bins = [(300, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 10 ** 9)]; rbins = [(1, 1.1), (1.1, 1.2), (1.2, 1.4), (1.4, 9)]
big = [(k, o) for k, o in tp.items() if o >= 2000 and np.isfinite(sp[k[0]]) and np.isfinite(sp[k[1]])]; ratio = {k: max(sp[k[0]], sp[k[1]]) / min(sp[k[0]], sp[k[1]]) for k, _ in big}
P(f'\n=== slope vs fixed chain check ({TAG}), region {CH}: reads {len(ext)}, region reads {int(inreg.sum())}, true region pairs {len(tp)}, votes file {os.environ["VOTES"]} ===')
def run(fn, tol, V, gap=0.08):
    R = set()
    for i, tg in votes.items():
        for j, vv in tg.items():
            u = [(int(r[0]), int(r[1])) for r in vv if r[2] < 3 and r[4] > gap]
            if len(u) >= V and fn(u, tol) >= V: R.add((i, j))
    return R
for name, fn in (('fixed', fixed), ('slope', slope)):
    for tol in (0.1, 0.05):
        for V in (3, 4, 5):
            R = run(fn, tol, V)
            if not R: continue
            pr = np.mean([(ch[i] == ch[j]) and (sd[i] == sd[j]) and min(b[i], b[j]) - max(a[i], a[j]) >= 100 for i, j in R]); rc = [100 * np.mean([k in R for k, o in tp.items() if lo <= o < hi]) for lo, hi in bins]
            rr = [100 * np.mean([k in R for k, _ in big if lo <= ratio[k] < hi]) for lo, hi in rbins]
            P(f'{name} tol={tol} V={V}: reported {len(R):>6} precision {100*pr:5.1f}% | recall 300-500 {rc[0]:.1f} 500-1k {rc[1]:.1f} 1-2k {rc[2]:.1f} 2-4k {rc[3]:.1f} 4k+ {rc[4]:.1f} | >=2kb by speed ratio 1-1.1 {rr[0]:.1f} 1.1-1.2 {rr[1]:.1f} 1.2-1.4 {rr[2]:.1f} 1.4+ {rr[3]:.1f}')
P('SLOPEEVAL_DONE')
