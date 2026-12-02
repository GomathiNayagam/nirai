"""Deeper-run payoff test: learned overlap seeder (v2, trained on melb2 only, so zero-shot here) inside the triage rule on the pooled KPC2 stream (31,222 reads, 271 Mb, 44.6x, 4 flow cells).
Stage 1 (cached): embed all reads (chunks of 2000 samples, stride 1000), search the chunks of EARLIER reads (blocks of 400 reads; reads in the same block do not see each other, like a mini-batch), exact inner-product search with faiss,
keep pairs with >= V consistent chunk matches (top-3 neighbours, tol 0.1 + 600 samples).  Stage 2: nirai.triage.triage with those overlaps (no length correction) at D=5 and 10, variant calling (var_eval_lib, KPC2 truth),
compared with first-come and random subsets of the SAME real bases.  Earlier numbers for the Rawsamble rule (POLICY/ORIGINAL) are in kpc2_pool/policy_replay.txt (all reads: 99.97 SNP F1, indel 92.41).
usage: triage_seeder_kpc2_payoff.py [D ...] (default 5 10)  -> results/nirai_triage_seeder_payoff_kpc2.txt"""
import os, sys, re, pickle, collections, numpy as np, pod5, torch
sys.path.append(os.path.expanduser('~/rawsamble_work/pylibs')); import faiss
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)).rsplit('/scripts', 1)[0])
import var_eval_lib as V
from nirai.triage import read_paf, triage
DS = [int(x) for x in sys.argv[1:]] or [5, 10]; CH = 2000; STRIDE = 1000; BLOCK = 400; TOL = 0.1; K = 3; ARMS = (3, 4)
torch.set_num_threads(16); faiss.omp_set_num_threads(16); R0 = os.path.expanduser('~/rawsamble_work/'); PD = R0 + 'kpc2_pool/'
OUT = open(os.path.expanduser('~/thusumbu_repo/results/nirai_triage_seeder_payoff_kpc2.txt'), 'a')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); OUT.write(s + '\n'); OUT.flush()
names, qlen, recs0 = read_paf(PD + 'online.paf'); N = len(names)
cache = {a: PD + f'moves/seeder_recs_V{a}.pkl' for a in ARMS}
if not all(os.path.exists(c) for c in cache.values()):
    src = open(os.path.dirname(os.path.abspath(__file__)) + '/overlap_train.py').read(); ns = {}
    exec(re.search(r'class Enc\(nn\.Module\):.*?\n(?=net = )', src, re.S).group(0), {'nn': torch.nn, 'F': torch.nn.functional, 'torch': torch}, ns)
    net = ns['Enc'](); net.load_state_dict(torch.load(R0 + 'melb2/moves/overlap_enc_v2.pt')); net.eval(); sig = {}
    with pod5.Reader(PD + 'pooled.pod5') as rd:
        for rec in rd.reads(selection=names):
            x = rec.signal.astype(np.float32); m = np.median(x); sig[str(rec.read_id)] = np.clip((x - m) / (1.4826 * np.median(np.abs(x - m)) + 1e-6), -4, 4).astype(np.float16)
    P(f'\n=== KPC2 pooled {N} reads: signals loaded {len(sig)}; seeder search (stride {STRIDE}, blocks of {BLOCK}) ===')
    index = faiss.IndexFlatIP(64); RID = []; CP = []; votes = collections.defaultdict(list)
    for b0 in range(0, N, BLOCK):
        E, rr, cc = [], [], []
        with torch.no_grad():
            for i in range(b0, min(N, b0 + BLOCK)):
                x = sig[names[i]]; cs = np.arange(CH // 2, len(x) - CH // 2, STRIDE)
                if len(cs) == 0: continue
                E.append(net(torch.tensor(np.stack([x[c - CH // 2: c + CH // 2].astype(np.float32) for c in cs]))[:, None]).numpy()); rr += [i] * len(cs); cc += list(cs)
        if not E: continue
        E = np.ascontiguousarray(np.concatenate(E), dtype=np.float32)
        if index.ntotal:
            D_, I_ = index.search(E, K); RIDa = np.array(RID); CPa = np.array(CP)
            for q in range(len(E)):
                for rk in range(K):
                    t = I_[q, rk]
                    if t >= 0: votes[(rr[q], int(RIDa[t]))].append((cc[q], int(CPa[t]), rk))
        index.add(E); RID += rr; CP += cc
        if (b0 // BLOCK) % 10 == 0: P(f'  block {b0 // BLOCK}/{N // BLOCK}: bank {index.ntotal} chunks, {len(votes)} candidate pairs')
    def chain(v):
        v = sorted(set((x, y) for x, y, _ in v)); best = []
        for a in range(len(v)):
            m = [v[a]]
            for b in range(a + 1, len(v)):
                di, dj = v[b][0] - v[a][0], v[b][1] - v[a][1]
                if di > 0 and dj > 0 and abs(dj - di) <= TOL * di + 600: m.append(v[b])
            if len(m) > len(best): best = m
        return best
    out = {a: {r: [] for r in names} for a in ARMS}
    for (i, j), v in votes.items():
        if len(v) < min(ARMS): continue
        c = chain(v)
        for a in ARMS:
            if len(c) >= a:
                r = names[i]; ns_ = len(sig[r]); lo = max(0, min(x[0] for x in c) - CH // 2); hi = min(ns_, max(x[0] for x in c) + CH // 2); f = qlen[r] / ns_
                out[a][r].append((names[j], int(lo * f), int(hi * f)))
    for a in ARMS: pickle.dump(out[a], open(cache[a], 'wb')); P(f'V={a}: pairs {sum(len(v) for v in out[a].values())}, reads with a record {sum(1 for v in out[a].values() if v)}')
sr = {a: pickle.load(open(cache[a], 'rb')) for a in ARMS}
fq = {}
with open(PD + 'pooled.fastq') as f:
    rec = []
    for l in f:
        rec.append(l)
        if len(rec) == 4: fq[rec[0][1:].split()[0]] = ''.join(rec); rec = []
keep = [i for i, n in enumerate(names) if n in fq]; real = np.array([len(fq[names[i]].split('\n')[1]) for i in keep]); P(f'{len(keep)} reads with basecalls, {real.sum()/1e6:.0f} Mb')
def score(sel, tag):
    d = PD + 'ds/seeder_' + tag; os.makedirs(d, exist_ok=True)
    with open(d + '/reads.fastq', 'w') as o: o.writelines(fq[names[keep[i]]] for i in sel)
    r = V.score(d + '/reads.fastq', d, threads=16); r['Mb'] = real[sel].sum() / 1e6; return r
def line(label, r): P(f"{label:<44}{r['Mb']:6.0f} Mb  depth {r['mean_depth']:5.1f}x | SNP F1 {r['SNP']['F1']:6.2f} | indel P {r['indel']['P']:6.2f} R {r['indel']['R']:6.2f} F1 {r['indel']['F1']:6.2f}")
def at_bases(order, b): return order[: int(np.searchsorted(np.cumsum(real[order]), b)) + 1]
rng = np.random.default_rng(1); P('(reference: all reads 271 Mb 44.6x SNP F1 99.97 indel F1 92.41; Rawsamble rule numbers in kpc2_pool/policy_replay.txt)')
for D in DS:
    for a in ARMS:
        for lab, kw in (('long', {}), ('all', {'min_bases': 0})):
            ch = triage(names, qlen, sr[a], D, length_correct=False, **kw); sel = np.array([j for j, i in enumerate(keep) if ch[i]]); b = real[sel].sum(); tag = f'V{a}{lab}D{D}'
            P(f'-- SEEDER V={a} ({"shorts always basecalled" if lab == "long" else "decides shorts too"}) D={D}: chosen {100*ch.mean():.1f}% of reads, saving {100*(1-b/real.sum()):.1f}% of bases')
            line('  seeder', score(sel, tag)); line('  first-come, same bases', score(at_bases(np.arange(len(keep)), b), tag + '_fc'))
            rr = [score(at_bases(rng.permutation(len(keep)), b), f'{tag}_r{k}') for k in range(2)]
            P(f"{'  random, same bases (mean of 2)':<44}{np.mean([x['Mb'] for x in rr]):6.0f} Mb  depth {np.mean([x['mean_depth'] for x in rr]):5.1f}x | SNP F1 {np.mean([x['SNP']['F1'] for x in rr]):6.2f} | indel F1 {np.mean([x['indel']['F1'] for x in rr]):6.2f}")
P('KPC2_PAYOFF_DONE')
