"""Deeper-run payoff on melb2: first 200,000 reads (~43x, public hac calls).  Cross-fitted v2 seeder (4 models, each never saw its quarter of the genome) -> overlap records -> triage rule at D=5 and 10 ->
variant calling at the SAME real bases vs first-come / random, next to the Rawsamble rule and the oracle (true positions from minimap2 of the public calls).
Stage 1 (cached): for each model q: embed ALL reads (stride 500), search chunks of EARLIER reads (blocks of 400; exact faiss), only for reads whose aligned midpoint lies in quarter q (unaligned reads: index%4).
Needs melb2/prep200k.sh output (melb2/fc200k).   usage: triage_seeder_deep_melb2.py [D ...] -> results/nirai_triage_seeder_payoff_melb2_200k.txt"""
import os, sys, re, pickle, collections, numpy as np, pod5, torch
sys.path.append(os.path.expanduser('~/rawsamble_work/pylibs')); import faiss
W = os.path.expanduser('~/rawsamble_work/melb2/'); R = W + 'fc200k/'; os.environ['TRUTH'] = W + 'truth/ATCC_17802__202309/'
sys.path.insert(0, '/home/sgomathi/thusumbu/experiments/experiment_038_rawsamble_replication/scripts'); import var_eval_lib as V
sys.path.insert(0, os.path.expanduser('~/thusumbu_repo')); from nirai.triage import read_paf, triage, EVENTS_PER_BASE
DS = [int(x) for x in sys.argv[1:]] or [5, 10]; CH = 2000; STRIDE = 500; BLOCK = 400; TOL = 0.1; K = 3; VV = 3; TAU = 0.25; WIN = 1000; BIN = 100
torch.set_num_threads(16); faiss.omp_set_num_threads(16)
OUT = open(os.path.expanduser('~/thusumbu_repo/results/nirai_triage_seeder_payoff_melb2_200k.txt'), 'a')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); OUT.write(s + '\n'); OUT.flush()
names, qlen, recs0 = read_paf(R + 'run/online.paf'); N = len(names); arr = {r: i for i, r in enumerate(names)}
clen = {l.split()[0]: int(l.split()[1]) for l in open(W + 'truth/ATCC_17802__202309/reference.fna.fai')}
best = {}
for l in open(R + 'run/calls_truth.paf'):
    c = l.split('\t'); r = c[0]; m = int(c[9])
    if r not in best or m > best[r][0]: best[r] = (m, c[4], c[5], int(c[7]), int(c[8]), int(c[1]), int(c[3]) - int(c[2]))
quarter = np.arange(N) % 4
for r, b in best.items():
    if r in arr: quarter[arr[r]] = min(3, int(((b[3] + b[4]) / 2) / clen[b[2]] * 4))
P(f'\n=== melb2 first {N} reads; reads per quarter {np.bincount(quarter).tolist()} ===')
cachef = R + 'moves_recs_K3V3.pkl'
if not os.path.exists(cachef):
    src = open(os.path.expanduser('~/thusumbu_repo/scripts/overlap_train.py')).read(); ns = {}
    exec(re.search(r'class Enc\(nn\.Module\):.*?\n(?=net = )', src, re.S).group(0), {'nn': torch.nn, 'F': torch.nn.functional, 'torch': torch}, ns); sig = {}
    with pod5.Reader(R + 'stream/sorted.pod5') as rd:
        for rec in rd.reads(selection=names):
            x = rec.signal.astype(np.float32); m = np.median(x); sig[str(rec.read_id)] = np.clip((x - m) / (1.4826 * np.median(np.abs(x - m)) + 1e-6), -4, 4).astype(np.float16)
    P(f'signals {len(sig)}')
    def chain(v):
        v = sorted(set((x, y) for x, y, _ in v)); bst = []
        for a in range(len(v)):
            m = [v[a]]
            for b in range(a + 1, len(v)):
                di, dj = v[b][0] - v[a][0], v[b][1] - v[a][1]
                if di > 0 and dj > 0 and abs(dj - di) <= TOL * di + 600: m.append(v[b])
            if len(m) > len(bst): bst = m
        return bst
    out = {r: [] for r in names}
    for q in range(4):
        net = ns['Enc'](); net.load_state_dict(torch.load(W + f'moves/overlap_enc_cv{q}.pt')); net.eval(); index = faiss.IndexFlatIP(64); RID = []; votes = collections.defaultdict(list); CPl = []
        for b0 in range(0, N, BLOCK):
            E, rr, cc = [], [], []
            with torch.no_grad():
                for i in range(b0, min(N, b0 + BLOCK)):
                    x = sig[names[i]]; cs = np.arange(CH // 2, len(x) - CH // 2, STRIDE)
                    if len(cs): E.append(net(torch.tensor(np.stack([x[c - CH // 2: c + CH // 2].astype(np.float32) for c in cs]))[:, None]).numpy()); rr += [i] * len(cs); cc += list(cs)
            if not E: continue
            E = np.ascontiguousarray(np.concatenate(E), dtype=np.float32)
            if index.ntotal:
                sel = np.array([quarter[i] == q for i in rr])
                if sel.any():
                    D_, I_ = index.search(E[sel], K); RIDa = np.array(RID); CPa = np.array(CPl); rsel = np.array(rr)[sel]; csel = np.array(cc)[sel]
                    for u in range(len(rsel)):
                        for rk in range(K):
                            t = I_[u, rk]
                            if t >= 0: votes[(int(rsel[u]), int(RIDa[t]))].append((int(csel[u]), int(CPa[t]), rk))
            index.add(E); RID += rr; CPl += cc
            if (b0 // BLOCK) % 100 == 0: P(f'  model {q} block {b0 // BLOCK}/{N // BLOCK}: bank {index.ntotal}, pairs {len(votes)}')
        for (i, j), v in votes.items():
            if len(v) < VV: continue
            c = chain(v)
            if len(c) >= VV:
                r = names[i]; ns_ = len(sig[r]); lo = max(0, min(x[0] for x in c) - CH // 2); hi = min(ns_, max(x[0] for x in c) + CH // 2); out[r].append((names[j], int(lo * qlen[r] / ns_), int(hi * qlen[r] / ns_)))
        P(f'model {q} done: pairs so far {sum(len(v) for v in out.values())}')
    pickle.dump(out, open(cachef, 'wb'))
sr = pickle.load(open(cachef, 'rb')); P(f'seeder: {sum(len(v) for v in sr.values())} pairs, {sum(1 for v in sr.values() if v)} reads with a record')
fq = {}
with open(R + 'stream/hac.fastq') as f:
    while True:
        h = f.readline()
        if not h: break
        s, p, q_ = f.readline(), f.readline(), f.readline(); fq[h[1:].split()[0]] = h + s + p + q_
keep = [i for i, n in enumerate(names) if n in fq]; real = np.array([len(fq[names[i]].split('\n')[1]) for i in keep]); nb = np.array([qlen[r] / EVENTS_PER_BASE for r in names]); P(f'{len(keep)} reads with public calls, {real.sum()/1e6:.0f} Mb')
def oracle(D, short_always):
    cov = {(c, s): np.zeros(clen[c] // BIN + 2, np.int32) for c in clen for s in '+-'}; chosen = np.zeros(N, bool)
    for i, r in enumerate(names):
        b = best.get(r); ok = b is not None and b[6] >= 0.5 * b[5]
        if not ok or (short_always and nb[i] < 1000): chosen[i] = True
        else:
            _, st, ch, ts, te, *_ = b; nW = max(1, -(-qlen[r] // WIN)); k = np.clip((np.arange(nW) + .5) * WIN / qlen[r], 0, 1)
            pos = ts + k * (te - ts) if st == '+' else te - k * (te - ts); c = cov[(ch, st)]; td = c[np.clip((pos // BIN).astype(int), 0, len(c) - 1)]
            chosen[i] = np.maximum(0, D - np.minimum(td, D)).mean() / D >= TAU
        if chosen[i] and best.get(r) is not None:
            _, st, ch, ts, te, *_ = best[r]; cov[(ch, st)][ts // BIN: te // BIN + 1] += 1
    return chosen
OUTD = R + 'ds/'; os.makedirs(OUTD, exist_ok=True)
def score(sel, tag):
    d = OUTD + tag; os.makedirs(d, exist_ok=True)
    with open(d + '/reads.fastq', 'w') as o: o.writelines(fq[names[keep[j]]] for j in sel)
    r = V.score(d + '/reads.fastq', d, threads=16); r['Mb'] = real[sel].sum() / 1e6; return r
def line(label, r): P(f"{label:<44}{r['Mb']:6.0f} Mb  depth {r['mean_depth']:5.1f}x | SNP F1 {r['SNP']['F1']:6.2f} | indel F1 {r['indel']['F1']:6.2f}")
def at_bases(order, b): return order[: int(np.searchsorted(np.cumsum(real[order]), b)) + 1]
rng = np.random.default_rng(1); line('ALL reads', score(np.arange(len(keep)), 'all'))
for D in DS:
    arms = {'POLICY (real Rawsamble rule)': triage(names, qlen, recs0, D), 'ORACLE-long (true overlaps, shorts always basecalled)': oracle(D, True),
            'SEEDER-long (learned overlaps, shorts always basecalled)': triage(names, qlen, sr, D, length_correct=False), 'SEEDER-all (learned overlaps decide shorts too)': triage(names, qlen, sr, D, length_correct=False, min_bases=0)}
    for lab, ch in arms.items():
        sel = np.array([j for j, i in enumerate(keep) if ch[i]]); b = real[sel].sum(); tag = f'{lab.split()[0]}{D}'
        P(f'-- D={D} {lab}: chosen {100*ch.mean():.1f}% of reads, saving {100*(1-b/real.sum()):.1f}% of bases')
        line(f'  {lab.split()[0]}', score(sel, tag)); line('  first-come, same bases', score(at_bases(np.arange(len(keep)), b), tag + '_fc'))
        rr = [score(at_bases(rng.permutation(len(keep)), b), f'{tag}_r{k}') for k in range(2)]
        P(f"{'  random, same bases (mean of 2)':<44}{np.mean([x['Mb'] for x in rr]):6.0f} Mb  depth {np.mean([x['mean_depth'] for x in rr]):5.1f}x | SNP F1 {np.mean([x['SNP']['F1'] for x in rr]):6.2f} | indel F1 {np.mean([x['indel']['F1'] for x in rr]):6.2f}")
P('DEEP_MELB2_DONE')
