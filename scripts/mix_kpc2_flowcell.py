"""Why is KPC2 recall lower in the mix than in the per-flow-cell test? Split true causal pairs (K2+K3 isolation run) by same / different flow cell and by speed ratio. V=3, crowd ON, ranks<3."""
import os, pickle, numpy as np
exec(open(os.path.expanduser('~/thusumbu_repo/scripts/mix_rescore.py')).read().split("chs = np.array")[0].replace("D = pickle.load(open('/data/nirai/mix/votes.pkl', 'rb'))", "D = pickle.load(open('/data/nirai/mix/votes_K2K3.pkl', 'rb'))").replace("nirai_seeder_mix_rescore.txt", "nirai_seeder_mix_kpc2_flowcell.txt"))
fc = {}; ns = {}
for l in list(open(os.path.expanduser('~/rawsamble_work/kpc2_pool/order.tsv')))[1:]:
    c = l.split(); fc[c[0]] = c[3]; ns[c[0]] = int(c[2])
ids = [x[0] for x in order]; F = np.array([fc.get(i, '?') for i in ids]); L = np.array([ns.get(i, 0) for i in ids], float)
sts = np.array([x[2] for x in order]); chs = np.array([x[1] for x in order]); st_ = np.array([x[3] for x in order]); en_ = np.array([x[4] for x in order]); wi = np.array(wid)
spb = L / np.maximum(1, en_ - st_)   # samples per reference base (whole read, includes unaligned ends): rough speed
ix = np.arange(N); TI, TJ, TO = [], [], []
for g in np.unique(chs):
    for s in np.unique(sts):
        k = np.flatnonzero((chs == g) & (sts == s))
        for p in range(1, len(k)):
            e = k[:p]; ov = np.minimum(en_[e], en_[k[p]]) - np.maximum(st_[e], st_[k[p]]); m = ov >= 100
            if m.any(): TI.append(np.full(int(m.sum()), k[p])); TJ.append(e[m]); TO.append(ov[m])
TI, TJ, TO = np.concatenate(TI), np.concatenate(TJ), np.concatenate(TO)
code = lambda a, b: a.astype(np.int64) * N + b; ri, rj = [], []
for i, tg in votes.items():
    for j, vv in tg.items():
        u = [(int(a[0]), int(a[1])) for a in vv if a[2] < 3 and a[4] > 0.08]
        if len(u) >= 3 and slope(u) >= 3: ri.append(i); rj.append(j)
found = np.isin(code(TI, TJ), code(np.array(ri), np.array(rj))); big = TO >= 2000
P(f'\n=== KPC2 K2+K3 isolation run, pairs with overlap >= 2 kb: {int(big.sum())}, found {100*found[big].mean():.1f}% ===')
for f in np.unique(F): P(f'reads from {f}: {int((F == f).sum())}')
same = F[TI] == F[TJ]
P(f'same flow cell: n {int((big & same).sum())}, found {100*found[big & same].mean():.1f}% | different flow cells: n {int((big & ~same).sum())}, found {100*found[big & ~same].mean():.1f}%')
for a in np.unique(F):
    for b in np.unique(F):
        if a > b: continue
        m = big & (((F[TI] == a) & (F[TJ] == b)) | ((F[TI] == b) & (F[TJ] == a)))
        if m.sum() >= 20: P(f'  {a} x {b}: n {int(m.sum())}, found {100*found[m].mean():.1f}%')
ratio = np.fmax(spb[TI], spb[TJ]) / np.fmin(spb[TI], spb[TJ])
for lo, hi in ((1, 1.1), (1.1, 1.2), (1.2, 1.4), (1.4, 9)):
    m = big & (ratio >= lo) & (ratio < hi); P(f'speed ratio (samples per ref base, rough) {lo}-{hi}: n {int(m.sum())}, found {100*found[m].mean():.1f}%')
for f in np.unique(F): m = F == f; P(f'median samples per ref base, {f}: {np.median(spb[m]):.1f}')
P('FC_DONE')
