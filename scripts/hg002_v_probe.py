"""Human probe of the seeder: which TRUE overlaps (>= 2 kb, chr20 region reads, causal pairs) are found, by property of the overlap and of the two reads.
Found = reported by the slope chain rule (K=3 ranks, crowd gap > 0.08, V=3, tol 0.1) on the stored votes.  Compares several votes files side by side (e.g. v3 and v4).
Properties: GC share of the overlap (GRCh38), share of bases in homopolymers >= 5, compressibility of the first 2 kb of the overlap (low = repetitive),
slower read speed, speed ratio, speed wobble inside the worse read (sd of local samples-per-base / mean; a sign of stalls or bad signal), overlap length, read length.
usage: VOTES=tag1=file1,tag2=file2 hg002_v_probe.py -> results/nirai_seeder_hg002_v_probe.txt"""
import os, re, glob, zlib, pickle, numpy as np, pysam
V = dict(x.split('=') for x in os.environ['VOTES'].split(',')); D = {t: pickle.load(open(f, 'rb')) for t, f in V.items()}; d0 = next(iter(D.values())); ext, inreg, CHROM = d0['ext'], np.array(d0['inreg']), d0['chrom']
OUT = open(os.path.expanduser('~/thusumbu_repo/results/nirai_seeder_hg002_v_probe.txt'), 'a')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); OUT.write(s + '\n'); OUT.flush()
ch = np.array([e[0] for e in ext]); sd = np.array([e[1] for e in ext]); a = np.array([e[2] for e in ext]); b = np.array([e[3] for e in ext])
need = {e for e, r in zip(ext, inreg) if r}; spd = {}; wob = {}; nsm = {}
for lf in glob.glob('/data/nirai/hg002_labels_0428/*.pkl'):
    for r, v in pickle.load(open(lf, 'rb')).items():
        k = (v['chrom'], v['strand'], int(v['ref'].min()), int(v['ref'].max()))
        if k in need and v['ref'].max() > v['ref'].min():
            rf = np.abs(v['ref'].astype(float)); sm = v['sample'].astype(float); o = np.argsort(rf); rf, sm = rf[o], sm[o]; dr = np.diff(rf); ds = np.diff(sm); m = dr > 20
            spd[k] = float(sm.max() - sm.min()) / float(rf.max() - rf.min()); wob[k] = float(np.std(ds[m] / dr[m]) / max(1e-6, np.mean(ds[m] / dr[m]))) if m.sum() >= 5 else np.nan; nsm[k] = int(v['n_samples'])
sp = np.array([spd.get(e, np.nan) for e in ext]); wb = np.array([wob.get(e, np.nan) for e in ext]); ns = np.array([nsm.get(e, np.nan) for e in ext])
reg = np.flatnonzero(inreg); pairs = []
for k, i in enumerate(reg):
    js = reg[:k]; ok = (sd[js] == sd[i]) & (np.minimum(b[js], b[i]) - np.maximum(a[js], a[i]) >= 2000)
    for j in js[ok]: pairs.append((int(i), int(j), int(max(a[i], a[j])), int(min(b[i], b[j]))))
fa = pysam.FastaFile('/data/nirai/ref/GRCh38.fna')
def props(lo, hi):
    w = fa.fetch(CHROM, lo, min(hi, lo + 2000)).upper(); gc = (w.count('G') + w.count('C')) / len(w); hp = sum(len(m.group(0)) for m in re.finditer(r'(.)\1{4,}', w)) / len(w); cr = len(zlib.compress(w.encode())) / len(w)
    return gc, hp, cr
pr = np.array([props(lo, hi) for _, _, lo, hi in pairs]); ln = np.array([hi - lo for *_, lo, hi in pairs], float)
si = np.array([sp[i] for i, *_ in pairs]); sj = np.array([sp[j] for _, j, *_ in pairs]); slow = np.fmin(si, sj); ratio = np.fmax(si, sj) / np.fmin(si, sj)
wobw = np.fmax(np.array([wb[i] for i, *_ in pairs]), np.array([wb[j] for _, j, *_ in pairs])); rl = np.fmin(np.array([ns[i] for i, *_ in pairs]), np.array([ns[j] for _, j, *_ in pairs]))
def slope(v, tol=0.1, slack=600, smin=0.55, smax=1.8):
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
found = {}
for t, d in D.items():
    f = []
    for i, j, _, _ in pairs:
        vv = d['votes'].get(i, {}).get(j); u = [(int(r[0]), int(r[1])) for r in vv if r[2] < 3 and r[4] > 0.08] if vv is not None else []
        f.append(len(u) >= 3 and slope(u) >= 3)
    found[t] = np.array(f)
P(f'\n=== human probe, region {CHROM}: {len(pairs)} true pairs with overlap >= 2 kb; tags {list(V)}; overall found ' + ', '.join(f'{t} {100*found[t].mean():.1f}%' for t in V) + ' ===')
def by(name, x, edges):
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = np.isfinite(x) & (x >= lo) & (x < hi)
        if m.sum() >= 30: out.append(f'{lo:g}-{hi:g}: ' + '/'.join(f'{100*found[t][m].mean():.0f}' for t in V) + f'% (n {int(m.sum())})')
    P(f'found by {name} [{"/".join(V)}]: ' + ' | '.join(out))
by('GC share of overlap', pr[:, 0], [0, .35, .40, .45, .5, 1.01]); by('share of bases in homopolymers >= 5', pr[:, 1], [-1, 0.01, .08, .15, .25, 1.01]); by('compressibility of overlap start (low = repetitive; quintiles)', pr[:, 2], list(np.quantile(pr[:, 2], [0, .2, .4, .6, .8]) - 1e-9) + [9])
by('slower read speed (samples/base)', slow, [0, 9, 11, 13, 16, 99]); by('speed ratio of the two reads', ratio, [1, 1.1, 1.2, 1.4, 9]); by('speed wobble inside worse read (sd/mean of local speed)', wobw, list(np.nanquantile(wobw, [0, .2, .4, .6, .8]) - 1e-9) + [99])
by('overlap length (bases)', ln, [2000, 3000, 5000, 10000, 20000, 1e9]); by('shorter read length (samples)', rl, [0, 20000, 40000, 80000, 160000, 1e9])
# same-speed pairs only (ratio < 1.1) so that speed does not hide other effects
m = ratio < 1.1; P(f'pairs with speed ratio < 1.1 only: n {int(m.sum())}, found ' + ', '.join(f'{t} {100*found[t][m].mean():.1f}%' for t in V))
for name, x, edges in (('wobble', wobw, list(np.nanquantile(wobw[m], [0, .33, .66]) - 1e-9) + [99]), ('GC', pr[:, 0], [0, .4, .5, 1.01]), ('slower speed', slow, [0, 11, 13, 99])):
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mm = m & np.isfinite(x) & (x >= lo) & (x < hi)
        if mm.sum() >= 30: out.append(f'{lo:g}-{hi:g}: ' + '/'.join(f'{100*found[t][mm].mean():.0f}' for t in V) + f'% (n {int(mm.sum())})')
    P(f'  (ratio<1.1) by {name}: ' + ' | '.join(out))
P('VPROBE_DONE')
