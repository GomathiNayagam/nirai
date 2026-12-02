"""Score Rawsamble (online, ava-sensitive) on the HG002 stream built by hg002_rawsamble_prep.py with the SAME truth and bins as hg002_zeroshot_eval.py.
Pair (i, j) = query read i lists earlier read j as target; truth = aligned extents (same chrom+strand, overlap >= 100 bases); precision over all reported pairs, recall over pairs of region reads.
usage: hg002_rawsamble_eval.py PAF ORDER LABDIR[,LABDIR...] (truth looked up BY READ ID from the label files; the pod5 order is not assumed) -> results/nirai_rawsamble_hg002.txt"""
import os, sys, glob, pickle, numpy as np
paf, order, labdirs = sys.argv[1:4]; CH = os.environ.get('CHROM', 'chr20')
OUT = open(os.path.expanduser('~/thusumbu_repo/results/nirai_rawsamble_hg002.txt'), 'a')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); OUT.write(s + '\n'); OUT.flush()
ids = [l.strip() for l in open(order)]; pos = {r: k for k, r in enumerate(ids)}; need = set(ids); T = {}
for d in labdirs.split(','):
    for lf in glob.glob(d + '/*.pkl'):
        for r, v in pickle.load(open(lf, 'rb')).items():
            if r in need: T[r] = (v['chrom'], v['strand'], int(v['ref'].min()), int(v['ref'].max()))
ext = [T[r] for r in ids]; inreg = np.array([e[0] == CH for e in ext])
ch = np.array([e[0] for e in ext]); sd = np.array([e[1] for e in ext]); a = np.array([e[2] for e in ext]); b = np.array([e[3] for e in ext])
reg = np.flatnonzero(inreg); tp = {}
for k, i in enumerate(reg):
    js = reg[:k]; ok = (sd[js] == sd[i]) & (ch[js] == ch[i]) & (np.minimum(b[js], b[i]) - np.maximum(a[js], a[i]) > 0)
    for j in js[ok]: tp[(int(i), int(j))] = int(min(b[i], b[j]) - max(a[i], a[j]))
recs = {}
for l in open(paf):
    c = l.rstrip('\n').split('\t')
    if c[5] == '*' or c[0] not in pos or c[5] not in pos: continue
    i, j = pos[c[0]], pos[c[5]]
    if i == j: continue
    t = {x.split(':')[0]: float(x.split(':')[2]) for x in c[12:]}; k = (i, j) if j < i else (j, i); v = (t.get('cm', 0), t.get('s1', 0), int(c[11]), int(c[10]))
    recs[k] = tuple(max(x, y) for x, y in zip(recs[k], v)) if k in recs else v
keys = list(recs); M = np.array([recs[k] for k in keys]); good = np.array([(ch[i] == ch[j]) and (sd[i] == sd[j]) and min(b[i], b[j]) - max(a[i], a[j]) >= 100 for i, j in keys])
tpl = [(k, o) for k, o in tp.items()]; bins = [(300, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 10 ** 9)]
P(f'\n=== Rawsamble threshold sweep on HG002 {CH}: {len(keys)} unique pairs, {len(tp)} true region pairs; filter on chain minimizers (cm), chain score (s1), mapq ===')
rows = []
for name, col, grid in (('cm', 0, [0, 5, 8, 10, 15, 20, 30, 50, 80, 120]), ('s1', 1, [0, 10, 20, 40, 80, 150, 300, 600]), ('mapq', 2, [0, 10, 20, 30, 40, 50, 60])):
    for th in grid:
        m = M[:, col] >= th
        if m.sum() < 20: continue
        R = {keys[x] for x in np.flatnonzero(m)}; rc = [100 * np.mean([k in R for k, o in tpl if lo <= o < hi]) for lo, hi in bins]
        P(f'{name} >= {th:<4}: reported {int(m.sum()):>6} precision {100*good[m].mean():5.1f}% | recall 300-500 {rc[0]:.1f} 500-1k {rc[1]:.1f} 1-2k {rc[2]:.1f} 2-4k {rc[3]:.1f} 4k+ {rc[4]:.1f}')
P('RSSWEEP_DONE')
