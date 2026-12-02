"""Re-score votes of an EXACT-search, no-cutoff run (mix_test.py EXACT=1 SIMMIN=0) with different similarity cutoffs, to split the HNSW effect from the 0.85 cutoff effect.
usage: VOTES=/data/nirai/mix/votes_K3exact.pkl mix_simcut.py -> results/nirai_seeder_mix_simcut.txt"""
import os, pickle, numpy as np
src = open(os.path.expanduser('~/thusumbu_repo/scripts/mix_rescore.py')).read().split("chs = np.array")[0].replace("'/data/nirai/mix/votes.pkl'", "os.environ['VOTES']").replace("nirai_seeder_mix_rescore.txt", "nirai_seeder_mix_simcut.txt"); exec(src)
chs = np.array([x[1] for x in order]); sts = np.array([x[2] for x in order]); st_ = np.array([x[3] for x in order]); en_ = np.array([x[4] for x in order]); wi = np.array(wid)
grp = np.array([f'{c}|{s}' for c, s in zip(chs, sts)]); TI, TJ, TO = [], [], []
for g in np.unique(grp):
    ix = np.flatnonzero(grp == g)
    for p in range(1, len(ix)):
        e = ix[:p]; ov = np.minimum(en_[e], en_[ix[p]]) - np.maximum(st_[e], st_[ix[p]]); m = ov >= 100
        if m.any(): TI.append(np.full(int(m.sum()), ix[p])); TJ.append(e[m]); TO.append(ov[m])
TI, TJ, TO = np.concatenate(TI), np.concatenate(TJ), np.concatenate(TO); code = lambda a, b: a.astype(np.int64) * N + b; tc = code(TI, TJ)
P(f'\n=== sim cutoff test, votes {os.environ["VOTES"]}, true pairs {len(TI)} ===')
for crowd in (True, False):
    for cut in (0.0, 0.7, 0.8, 0.85, 0.9):
        for V in (3, 4, 5):
            ri, rj = [], []
            for i, tg in votes.items():
                for j, vv in tg.items():
                    u = [(int(a[0]), int(a[1])) for a in vv if a[2] < 3 and a[3] >= cut and (not crowd or a[4] > 0.08)]
                    if len(u) >= V and slope(u) >= V: ri.append(i); rj.append(j)
            ri, rj = np.array(ri, int), np.array(rj, int); f = np.isin(tc, code(ri, rj)); ok = np.isin(code(ri, rj), tc)
            P(f'crowd {"ON " if crowd else "OFF"} cutoff {cut} V={V}: reported {len(ri)} precision {100*ok.mean():.1f}% recall 500-1k/1-2k/2k+: ' + '/'.join(f'{100*f[(TO>=a)&(TO<b)].mean():.0f}' for a, b in ((500,1000),(1000,2000),(2000,10**9))))
P('SIMCUT_DONE')
