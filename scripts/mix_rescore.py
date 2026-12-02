"""Re-score the saved votes of mix_test.py (no new encoding): (a) rank cut K = 1, 3, 5 (only top 5 ranks were stored), (b) per-READ view: share of reads that find >= 1 true earlier partner,
and the share of true earlier partners found per read (depth-estimate proxy), by window and by how many true partners the read has. V=3, crowd ON/OFF.
usage: mix_rescore.py -> results/nirai_seeder_mix_rescore.txt"""
import os, pickle, numpy as np
D = pickle.load(open('/data/nirai/mix/votes.pkl', 'rb')); votes, order, wid = D['votes'], D['order'], D['wid']; N = len(order)
OUT = open(os.path.expanduser('~/thusumbu_repo/results/nirai_seeder_mix_rescore.txt'), 'a')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); OUT.write(s + '\n'); OUT.flush()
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
chs = np.array([x[1] for x in order]); sts = np.array([x[2] for x in order]); st_ = np.array([x[3] for x in order]); en_ = np.array([x[4] for x in order]); wi = np.array(wid)
grp = np.array([f'{c}|{s}' for c, s in zip(chs, sts)])   # chromosome names differ per organism; chr20 / chromosome_1 / chromosome
TI, TJ, TO = [], [], []
for g in np.unique(grp):
    ix = np.flatnonzero(grp == g)
    for p in range(1, len(ix)):
        e = ix[:p]; ov = np.minimum(en_[e], en_[ix[p]]) - np.maximum(st_[e], st_[ix[p]]); m = ov >= 100
        if m.any(): TI.append(np.full(int(m.sum()), ix[p])); TJ.append(e[m]); TO.append(ov[m])
TI, TJ, TO = np.concatenate(TI), np.concatenate(TJ), np.concatenate(TO)
code = lambda a, b: a.astype(np.int64) * N + b; tcode = code(TI, TJ); wins = ['M1', 'K2', 'K3', 'H4', 'H5']
P(f'\n=== mix rescore (v4 votes, stride 500): true causal pairs {len(TI)} ===')
for crowd in (True, False):
    for R in (1, 3, 5):
        for V in (3,):
            ri, rj = [], []
            for i, tg in votes.items():
                for j, vv in tg.items():
                    u = [(int(a[0]), int(a[1])) for a in vv if a[2] < R and (not crowd or a[4] > 0.08)]
                    if len(u) >= V and slope(u) >= V: ri.append(i); rj.append(j)
            ri, rj = np.array(ri, int), np.array(rj, int); found = np.isin(tcode, code(ri, rj)); ok = np.isin(code(ri, rj), tcode)
            P(f'-- crowd {"ON" if crowd else "OFF"}, ranks < {R}, V={V}: reported {len(ri)}, precision {100*ok.mean():.1f}%')
            for w in wins:
                m = wi[TI] == w; mm = m & (TO >= 1000)
                if mm.sum() < 30: continue
                # per read: true partners with overlap >= 1 kb
                reads = np.unique(TI[mm]); nt = np.array([(mm & (TI == r)).sum() for r in reads]); nf = np.array([(mm & (TI == r) & found).sum() for r in reads])
                P(f'   {w}: pair recall (ov>=1kb) {100*found[mm].mean():.0f}% | reads with >=1 true partner {len(reads)}, of them finding >=1: {100*(nf>0).mean():.0f}% | mean share of true partners found per read {100*(nf/nt).mean():.0f}% | median true partners {int(np.median(nt))}, median found {int(np.median(nf))}')
P('MIX_RESCORE_DONE')
