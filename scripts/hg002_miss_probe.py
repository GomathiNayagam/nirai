"""Where do true human overlaps get lost?  (v3 votes, chr20 region reads, causal pairs, overlap >= 2 kb)
Funnel per true pair: (A) no stored votes (fewer than 3 raw chunk matches reached the vote store: the encoder/search did not link the reads),
(B) votes stored but the baseline rule (K=3, crowd gap > 0.08, >= 3 consistent matches, tol 0.1 + 600 samples) rejects it, (C) reported.
Then recall by read pore speed (samples per base from the labels), by the SPEED RATIO of the two reads (the chain check allows only +-10%), by read length.
usage: VOTES=... hg002_miss_probe.py -> results/nirai_seeder_hg002_miss_probe.txt"""
import os, glob, pickle, numpy as np
d = pickle.load(open(os.environ.get('VOTES', '/data/nirai/hg002_time/zs_votes_v3.pkl'), 'rb')); votes, ext, inreg, tl = d['votes'], d['ext'], np.array(d['inreg']), np.array(d['tot_len']); CH = d['chrom']
OUT = open(os.path.expanduser('~/thusumbu_repo/results/nirai_seeder_hg002_miss_probe.txt'), 'a')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); OUT.write(s + '\n'); OUT.flush()
need = {(e[0], e[1], e[2], e[3]) for e, r in zip(ext, inreg) if r}; spd = {}
for lf in glob.glob('/data/nirai/hg002_labels_0428/*.pkl'):
    for r, v in pickle.load(open(lf, 'rb')).items():
        k = (v['chrom'], v['strand'], int(v['ref'].min()), int(v['ref'].max()))
        if k in need and v['ref'].max() > v['ref'].min(): spd[k] = (float(v['sample'].max() - v['sample'].min()) / float(v['ref'].max() - v['ref'].min()))
ch = np.array([e[0] for e in ext]); sd = np.array([e[1] for e in ext]); a = np.array([e[2] for e in ext]); b = np.array([e[3] for e in ext]); sp = np.array([spd.get(e, np.nan) for e in ext])
reg = np.flatnonzero(inreg); pairs = []
for k, i in enumerate(reg):
    js = reg[:k]; ok = (sd[js] == sd[i]) & (np.minimum(b[js], b[i]) - np.maximum(a[js], a[i]) >= 2000)
    for j in js[ok]: pairs.append((int(i), int(j), int(min(b[i], b[j]) - max(a[i], a[j]))))
def consistent(v, tol=0.1, slack=600):
    v = sorted(set(v)); best = 0
    for x in range(len(v)):
        c = 1
        for y in range(x + 1, len(v)):
            di, dj = v[y][0] - v[x][0], v[y][1] - v[x][1]
            if di > 0 and dj > 0 and abs(dj - di) <= tol * di + slack: c += 1
        best = max(best, c)
    return best
def status(i, j):
    vv = votes.get(i, {}).get(j)
    if vv is None: return 'A'
    u = [(int(r[0]), int(r[1])) for r in vv if r[2] < 3 and r[4] > 0.08]
    return 'C' if len(u) >= 3 and consistent(u) >= 3 else 'B'
st = np.array([status(i, j) for i, j, _ in pairs]); ratio = np.array([max(sp[i], sp[j]) / min(sp[i], sp[j]) if np.isfinite(sp[i]) and np.isfinite(sp[j]) else np.nan for i, j, _ in pairs]); mn = np.array([min(sp[i], sp[j]) for i, j, _ in pairs]); ln = np.array([o for *_, o in pairs])
P(f'\n=== miss probe, v3, region {CH}: {len(pairs)} true region pairs with overlap >= 2 kb; speed known for {int(np.isfinite(ratio).sum())} ===')
P('funnel: ' + ', '.join(f'{k} {100*np.mean(st==k):.1f}%' for k in 'ABC') + '   (A = no stored votes, B = votes but rule rejects, C = reported)')
sv = sp[np.isfinite(sp)]; P(f'read pore speed, samples per base: median {np.median(sv):.1f}, 5-95% {np.percentile(sv,5):.1f}-{np.percentile(sv,95):.1f}')
def by(name, x, edges):
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (x >= lo) & (x < hi)
        if m.sum() >= 30: out.append(f'{lo:g}-{hi:g}: found {100*np.mean(st[m]=="C"):.1f}% / A {100*np.mean(st[m]=="A"):.0f}% B {100*np.mean(st[m]=="B"):.0f}% (n {int(m.sum())})')
    P(f'by {name}: ' + ' | '.join(out))
by('speed ratio of the two reads', ratio, [1, 1.05, 1.1, 1.2, 1.4, 9]); by('slower read speed (samples per base)', mn, [0, 9, 11, 13, 16, 99]); by('overlap length (bases)', ln.astype(float), [2000, 3000, 5000, 10000, 20000, 10 ** 9])
P('PROBE_DONE')
