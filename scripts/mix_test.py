"""Metagenome-style mix test of the seeder: reads from three genomes arrive interleaved at random; each genome has one or more WINDOWS built at a chosen depth, so one organism/region is deep (up to ~40x) and others are 30x, 10x or ~3x.
Windows (target depth; the real depth reached is printed, because only the available reads can be used):
  M1  melb2 (V. parahaemolyticus) chromosome_1 500 kb, target 100x   (first 200,000 reads only -> about 40x; 100x needs all 568k reads)
  K2  KPC2 (K. pneumoniae) chromosome 500 kb, target 30x          K3  KPC2 chromosome another 500 kb, target 10x
  H4  HG002 chr20 1 Mb, target 100x (runs 0428+0503 give only ~9x)   H5  HG002 chr20 another 1 Mb, target 3x
+ 5% distractor reads per organism from outside the windows.  Reads outside the windows are never added, so the depth inside each window is the depth of the bank there.
Causal like a live run: each read (random arrival order) queries a bank of earlier reads' chunks (HNSW, K=10, top 5 kept, sim>=0.85, slope-aware prefilter); rule K=3 ranks, V consistent matches, slope chain tol 0.1.
Two crowd settings: ON (drop a chunk whose best minus 10th neighbour similarity gap <= 0.08, the current rule) and OFF.  Truth = same organism, chromosome, strand, aligned extents overlap >= 100 bases.
Reports per window: precision, recall by overlap length; cross-organism false pairs.   usage: mix_test.py   env: ENC (default overlap_enc_v4.pt), STRIDE (500), THREADS, SMOKE=1
-> results/nirai_seeder_mix_test.txt, votes in /data/nirai/mix/"""
import os, sys, re, glob, time, pickle, collections, numpy as np, pod5, torch
sys.path.append(os.path.expanduser('~/rawsamble_work/pylibs')); import faiss
SMOKE = os.environ.get('SMOKE') == '1'; ENC = os.environ.get('ENC', 'overlap_enc_v4.pt'); STRIDE = int(os.environ.get('STRIDE', 500)); TH = int(os.environ.get('THREADS', 20)); CH = 2000; K = 10; KEEP = 5
torch.set_num_threads(TH); faiss.omp_set_num_threads(TH); rng = np.random.default_rng(int(os.environ.get('SEED', 0))); R0 = os.path.expanduser('~/rawsamble_work/')
OUT = open(os.path.expanduser('~/thusumbu_repo/results/nirai_seeder_mix_test' + ('_smoke' if SMOKE else '') + '.txt'), 'a'); os.makedirs('/data/nirai/mix', exist_ok=True)
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); OUT.write(s + '\n'); OUT.flush()
WINDOWS = [('M1', 'melb2', 'chromosome_1', 1_500_000, 2_000_000, 100), ('K2', 'kpc2', 'chromosome', 1_000_000, 1_500_000, 30), ('K3', 'kpc2', 'chromosome', 3_000_000, 3_500_000, 10),
           ('H4', 'human', 'chr20', 20_000_000, 21_000_000, 100), ('H5', 'human', 'chr20', 40_000_000, 41_000_000, 3),
           ('Y6', 'yeast', 'chrIV', 1_150_000, 1_530_000, 30)]   # Y6 = yeast chrIV last 25% (never used in v5 training; yeast never seen by v4)
if SMOKE: WINDOWS = [(w, o, c, lo, lo + 100_000, 5) for w, o, c, lo, hi, d in WINDOWS]
ONLY = [x for x in os.environ.get('ONLY', '').split(',') if x]; TAG = os.environ.get('TAG', '')   # ONLY=K3 keeps just those windows (isolation test); TAG names the result files
if ONLY: WINDOWS = [w for w in WINDOWS if w[0] in ONLY]
t0 = time.time(); POOL = {'melb2': [], 'kpc2': [], 'human': [], 'yeast': []}   # (id, chrom, strand, start, end, pod5 path)
# ---- melb2: truth from minimap2 of the public hac calls
best = {}
for l in open(R0 + 'melb2/fc200k/run/calls_truth.paf'):
    c = l.split('\t'); r = c[0]; m = int(c[9])
    if int(c[11]) >= 20 and (int(c[3]) - int(c[2])) >= 0.5 * int(c[1]) and (r not in best or m > best[r][0]): best[r] = (m, c[4], c[5], int(c[7]), int(c[8]))
MEL = R0 + 'melb2/fc200k/stream/sorted.pod5'
for r, (m, st, ch, a, b) in best.items(): POOL['melb2'].append((r, ch, st, a, b, MEL))
# ---- KPC2: labels from Dorado moves + minimap2
lab = pickle.load(open(R0 + 'kpc2_pool/moves/labels.pkl', 'rb')); KP = R0 + 'kpc2_pool/pooled.pod5'
for r, v in lab.items():
    ok = v['base_ref'][v['base_ref'] >= 0]
    if len(ok) >= 50: POOL['kpc2'].append((r, v['chrom'], v['strand'], int(ok.min()), int(ok.max()), KP))
del lab
# ---- human: labels per pod5 file, runs 0428 + 0503
for ld, pd in (('/data/nirai/hg002_labels_0428/', '/data/nirai/hg002_0428/pod5_pass/'), ('/data/nirai/hg002_labels_0503/', '/data/nirai/hg002_0503/pod5_pass/')):
    fs = sorted(glob.glob(ld + '*.pkl'))[:(4 if SMOKE else 10 ** 9)]
    for f in fs:
        L = pickle.load(open(f, 'rb')); pf = pd + os.path.basename(f)[:-4] + '.pod5'
        for r, v in L.items():
            if len(v['ref']) >= 5 and (v['chrom'] == 'chr20' or rng.random() < 0.02): POOL['human'].append((r, v['chrom'], v['strand'], int(v['ref'].min()), int(v['ref'].max()), pf))
# ---- yeast: labels per pod5 file (hg002_label.py format), sacCer3
for f in sorted(glob.glob('/data/nirai/yeast_labels/*.pkl')):
    L = pickle.load(open(f, 'rb')); pf = '/data/nirai/yeast/raw/ygDNA_raw_1/pod5_skip_1/' + os.path.basename(f)[:-4] + '.pod5'
    for r, v in L.items():
        if len(v['ref']) >= 5: POOL['yeast'].append((r, v['chrom'], v['strand'], int(v['ref'].min()), int(v['ref'].max()), pf))
P(f'\n=== mix test, weights {ENC}, stride {STRIDE}, smoke {int(SMOKE)}: pools melb2 {len(POOL["melb2"])}, kpc2 {len(POOL["kpc2"])}, human {len(POOL["human"])} reads ({time.time()-t0:.0f}s) ===')
# ---- windows at target depth
sel = {}; wid = {}; WSTAT = {}; orgof = {}
for w, org, ch, lo, hi, target in WINDOWS:
    cand = [x for x in POOL[org] if x[1] == ch and x[3] < hi and x[4] > lo and x[0] not in sel]; rng.shuffle(cand); tot = 0
    for x in cand:
        sel[x[0]] = x; wid[x[0]] = w; orgof[x[0]] = org; tot += min(x[4], hi) - max(x[3], lo)
        if tot >= target * (hi - lo): break
    n = sum(1 for r in wid if wid[r] == w); WSTAT[w] = (org, tot / (hi - lo), n); P(f'window {w}: {org} {ch}:{lo}-{hi}, target {target}x, reached {tot/(hi-lo):.1f}x with {n} reads')
for org in POOL:
    nw = sum(1 for r in orgof if orgof[r] == org)
    if nw == 0: continue
    wins = [(w[2], w[3], w[4]) for w in WINDOWS if w[1] == org]
    out = [x for x in POOL[org] if x[0] not in sel and not any(x[1] == c and x[3] < h and x[4] > l for c, l, h in wins)]
    for i in rng.permutation(len(out))[:max(1, int(0.05 * nw))]: sel[out[i][0]] = out[i]; wid[out[i][0]] = 'D-' + org; orgof[out[i][0]] = org
order = [sel[r] for r in sel]; rng.shuffle(order); N = len(order); P(f'total reads {N} (window reads + 5% distractors), random arrival order')
# ---- signals
by_pod = collections.defaultdict(list)
for x in order: by_pod[x[5]].append(x[0])
sig = {}
for pf, ids in by_pod.items():
    with pod5.Reader(pf) as rd:
        for rec in rd.reads(selection=ids): x = rec.signal.astype(np.float32); m = np.median(x); sig[str(rec.read_id)] = np.clip((x - m) / (1.4826 * np.median(np.abs(x - m)) + 1e-6), -4, 4).astype(np.float16)
order = [x for x in order if x[0] in sig]; N = len(order); P(f'signals loaded for {N} reads ({time.time()-t0:.0f}s)')
ORG = orgof
# ---- encoder + causal bank
src = open(os.path.expanduser('~/thusumbu_repo/scripts/overlap_train.py')).read(); ns = {}
exec(re.search(r'class Enc\(nn\.Module\):.*?\n(?=net = )', src, re.S).group(0), {'nn': torch.nn, 'F': torch.nn.functional, 'torch': torch}, ns)
net = ns['Enc'](); net.load_state_dict(torch.load(R0 + 'melb2/moves/' + ENC)); net.eval()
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
EXACT = os.environ.get('EXACT') == '1'; SIMMIN = float(os.environ.get('SIMMIN', 0.85))   # EXACT=1: brute-force search (test of the HNSW approximation); SIMMIN: similarity cutoff for stored votes
class Exact:
    def __init__(s): s.B = None; s.ntotal = 0
    def add(s, E): s.B = torch.tensor(E) if s.B is None else torch.cat([s.B, torch.tensor(E)]); s.ntotal = len(s.B)
    def search(s, E, K):
        S, I = torch.topk(torch.tensor(E) @ s.B.T, min(K, s.ntotal), dim=1); S, I = S.numpy(), I.numpy()
        if S.shape[1] < K: S = np.pad(S, ((0, 0), (0, K - S.shape[1])), constant_values=-9); I = np.pad(I, ((0, 0), (0, K - I.shape[1])), constant_values=-1)
        return S, I
index = faiss.IndexHNSWFlat(64, 32, faiss.METRIC_INNER_PRODUCT); index.hnsw.efConstruction = 80; index.hnsw.efSearch = 64
if EXACT: index = Exact()
bank_rd, bank_c = [], []; votes_all = {}
for n, x in enumerate(order):
    s = sig[x[0]].astype(np.float32); cs = np.arange(CH // 2, len(s) - CH // 2, STRIDE)
    if len(cs) == 0: continue
    with torch.no_grad(): E = net(torch.tensor(np.stack([s[c - CH // 2: c + CH // 2] for c in cs]))[:, None]).numpy()
    if index.ntotal:
        S, I = index.search(E, K); votes = collections.defaultdict(list)
        for qi in range(len(cs)):
            gap = float(S[qi][0] - S[qi][K - 1])
            for rk in range(KEEP):
                t = I[qi][rk]
                if t >= 0 and S[qi][rk] >= SIMMIN: votes[bank_rd[t]].append((int(cs[qi]), bank_c[t], rk, float(S[qi][rk]), gap))
        keep = {j: np.array(vv, np.float32) for j, vv in votes.items() if len(vv) >= 3 and slope([(a[0], a[1]) for a in vv]) >= 3}
        if keep: votes_all[n] = keep
    index.add(E); bank_rd += [n] * len(cs); bank_c += [int(c) for c in cs]
    if n % 5000 == 0: P(f'  read {n}/{N}, bank {len(bank_c)}, {time.time()-t0:.0f}s')
pickle.dump(dict(votes=votes_all, order=[(x[0], x[1], x[2], x[3], x[4]) for x in order], wid=[wid[x[0]] for x in order]), open('/data/nirai/mix/votes' + TAG + ('_smoke' if SMOKE else '') + '.pkl', 'wb'))
# ---- score
orgs = np.array([ORG[x[0]] for x in order]); chs = np.array([x[1] for x in order]); sts = np.array([x[2] for x in order]); st_ = np.array([x[3] for x in order]); en_ = np.array([x[4] for x in order]); wi = np.array([wid[x[0]] for x in order])
grp = np.array([f'{o}|{c}|{s}' for o, c, s in zip(orgs, chs, sts)]); TI, TJ, TO = [], [], []
for g in np.unique(grp):
    ix = np.flatnonzero(grp == g)
    for p in range(1, len(ix)):
        e = ix[:p]; ov = np.minimum(en_[e], en_[ix[p]]) - np.maximum(st_[e], st_[ix[p]]); m = ov >= 100
        if m.any(): TI.append(np.full(int(m.sum()), ix[p])); TJ.append(e[m]); TO.append(ov[m])
TI, TJ, TO = np.concatenate(TI), np.concatenate(TJ), np.concatenate(TO); P(f'true causal pairs (overlap >= 100): {len(TI)}')
cnt = []   # (i, j, count with crowd ON, count with crowd OFF)
for i, tg in votes_all.items():
    for j, vv in tg.items():
        u = [(int(a[0]), int(a[1])) for a in vv if a[2] < 3]; uon = [(int(a[0]), int(a[1])) for a in vv if a[2] < 3 and a[4] > 0.08]
        cnt.append((i, j, slope(uon) if len(uon) >= 3 else 0, slope(u) if len(u) >= 3 else 0))
cnt = np.array(cnt); P(f'candidate pairs {len(cnt)} ({time.time()-t0:.0f}s)')
code = lambda a, b: a.astype(np.int64) * N + b; tcode = code(TI, TJ); bins = [(300, 500), (500, 1000), (1000, 2000), (2000, 10 ** 9)]; wins = [w[0] for w in WINDOWS]
for name, col in (('crowd ON (gap > 0.08)', 2), ('crowd OFF', 3)):
    for V in (3, 4, 5):
        rep = cnt[cnt[:, col] >= V]; ri, rj = rep[:, 0].astype(int), rep[:, 1].astype(int)
        ok = (grp[ri] == grp[rj]) & (np.minimum(en_[ri], en_[rj]) - np.maximum(st_[ri], st_[rj]) >= 100); cross = (orgs[ri] != orgs[rj]).mean() * 100 if len(ri) else 0
        P(f'{name} V={V}: reported {len(rep)} precision {100*ok.mean():.1f}% cross-organism pairs {cross:.2f}% | per window (query read in window): ' + ' '.join(f'{w}: prec {100*ok[wi[ri] == w].mean():.0f}%' for w in wins if (wi[ri] == w).any()))
        found = np.isin(tcode, code(ri, rj)); lines = []
        for w in wins:
            m = wi[TI] == w
            if m.sum() < 30: continue
            lines.append(f'{w}: ' + '/'.join(f'{100*found[m & (TO >= a) & (TO < b)].mean():.0f}' if (m & (TO >= a) & (TO < b)).sum() >= 20 else '-' for a, b in bins))
        P('    recall % by window at overlap 300-500/500-1k/1-2k/2k+:  ' + ' | '.join(lines))
P('MIX_DONE')
