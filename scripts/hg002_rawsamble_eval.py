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
R = set()
for l in open(paf):
    c = l.split('\t', 6)
    if c[5] == '*' or c[0] not in pos or c[5] not in pos: continue
    i, j = pos[c[0]], pos[c[5]]
    if i != j: R.add((i, j) if j < i else (j, i))
bins = [(300, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 10 ** 9)]
pr = np.mean([(ch[i] == ch[j]) and (sd[i] == sd[j]) and min(b[i], b[j]) - max(a[i], a[j]) >= 100 for i, j in R]) if R else float('nan')
rc = [100 * np.mean([p in R for p, o in tp.items() if lo <= o < hi]) for lo, hi in bins]
P(f'\n=== Rawsamble on HG002 {CH}: {len(ext)} reads, region reads {int(inreg.sum())}, true region pairs {len(tp)}, paf {paf} ===')
P(f'Rawsamble: reported {len(R)} precision {100*pr:.1f}% | recall 300-500 {rc[0]:.1f} 500-1k {rc[1]:.1f} 1-2k {rc[2]:.1f} 2-4k {rc[3]:.1f} 4k+ {rc[4]:.1f}')
P('RSEVAL_DONE')
