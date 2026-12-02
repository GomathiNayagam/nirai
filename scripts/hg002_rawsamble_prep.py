"""Build the read stream for Rawsamble on HG002: the SAME reads, in the SAME order, as hg002_zeroshot_pairs.py (chr20 reads + a DISTR share of other reads; same rng).
Per label file the selected read ids are written, pod5 filter picks them, pod5 merge joins the pieces in file order -> one pod5 in arrival order.
usage: hg002_rawsamble_prep.py OUTDIR LABDIR:PODDIR [LABDIR:PODDIR ...]  (runs are concatenated in the given order; env CHROM, DISTR)"""
import os, sys, glob, pickle, subprocess, numpy as np
out = sys.argv[1]; os.makedirs(out + '/parts', exist_ok=True); CHROM = os.environ.get('CHROM', 'chr20'); DISTR = float(os.environ.get('DISTR', 0.05)); rng = np.random.default_rng(0); parts = []; order = open(out + '/order.txt', 'w')
for pair in sys.argv[2:]:
    LAB, POD = pair.split(':'); files = sorted(glob.glob(LAB + '/*.pkl'), key=lambda f: int(f.rsplit('_', 1)[1].split('.')[0]))
    for lf in files:
        lab = pickle.load(open(lf, 'rb')); name = os.path.basename(lf)[:-4]; sel = [r for r, v in lab.items() if v['chrom'] == CHROM or rng.random() < DISTR]
        if not sel: continue
        ids = f'{out}/parts/{name}.ids'; open(ids, 'w').write('\n'.join(sel) + '\n'); p = f'{out}/parts/{name}.pod5'
        if not os.path.exists(p): subprocess.run(f'pod5 filter {POD}/{name}.pod5 --ids {ids} --output {p} --force-overwrite -t 4 > /dev/null 2>&1', shell=True, check=True)
        parts.append(p); order.write('\n'.join(sel) + '\n')
order.close(); subprocess.run(f'pod5 merge {" ".join(parts)} --output {out}/stream.pod5 --force-overwrite -t 4', shell=True, check=True); print('PREP_DONE', len(parts), 'parts')
