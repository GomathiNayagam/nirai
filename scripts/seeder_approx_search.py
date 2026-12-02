"""Does approximate nearest-neighbour search cost the seeder recall or precision?  melb2 first N reads (arrival order, causal bank), v2 encoder, K=3, V=3, tol 0.1.
Runs the exact faiss index (IndexFlatIP) and an HNSW index (IndexHNSWFlat, M=32, efConstruction 80, efSearch=EF) side by side on the SAME encodings; times each search separately.
Truth = aligned reference extents of reads (same strand, overlap >= 100 bases counts as true; labels.pkl, reads with labels only).
Reports per index: reported pairs, precision, recall by true overlap length, search seconds, mean search ms per read; and the share of exact pairs HNSW also finds.
usage: seeder_approx_search.py [N] [EF] [THREADS] -> results/nirai_seeder_approx_search_melb2.txt"""
import os, sys, re, time, pickle, collections, numpy as np, pod5, torch
sys.path.append(os.path.expanduser('~/rawsamble_work/pylibs')); import faiss
N = int(sys.argv[1]) if len(sys.argv) > 1 else 20000; EF = int(sys.argv[2]) if len(sys.argv) > 2 else 64; TH = int(sys.argv[3]) if len(sys.argv) > 3 else 4
torch.set_num_threads(TH); faiss.omp_set_num_threads(TH); W = os.path.expanduser('~/rawsamble_work/melb2/'); CH = 2000; STRIDE = 500; K = 3; V = 3; TOL = 0.1
OUT = open(os.path.expanduser('~/thusumbu_repo/results/nirai_seeder_approx_search_melb2.txt'), 'a')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); OUT.write(s + '\n'); OUT.flush()
src = open(os.path.expanduser('~/thusumbu_repo/scripts/overlap_train.py')).read(); ns = {}
exec(re.search(r'class Enc\(nn\.Module\):.*?\n(?=net = )', src, re.S).group(0), {'nn': torch.nn, 'F': torch.nn.functional, 'torch': torch}, ns)
net = ns['Enc'](); net.load_state_dict(torch.load(W + 'moves/overlap_enc_v2.pt')); net.eval()
ids = [l.strip() for l in open(W + 'fc50k/stream/ids_first50000.txt')][:N]; pos = {r: i for i, r in enumerate(ids)}
lab = pickle.load(open(W + 'moves/labels.pkl', 'rb')); ext = {}
for r in ids:
    if r in lab:
        v = lab[r]; ok = v['base_ref'] >= 0; ext[pos[r]] = (v['chrom'], v['strand'], int(v['base_ref'][ok].min()), int(v['base_ref'][ok].max()))
def consistent(v):
    v = sorted(set(v)); best = 0
    for a in range(len(v)):
        c = 1
        for b in range(a + 1, len(v)):
            di, dj = v[b][0] - v[a][0], v[b][1] - v[a][1]
            if di > 0 and dj > 0 and abs(dj - di) <= TOL * di + 600: c += 1
        best = max(best, c)
    return best
idx = {'exact': faiss.IndexFlatIP(64)}; h = faiss.IndexHNSWFlat(64, 32, faiss.METRIC_INNER_PRODUCT); h.hnsw.efConstruction = 80; h.hnsw.efSearch = EF; idx['hnsw'] = h
bank_rd, bank_c = [], []; tsearch = {k: 0.0 for k in idx}; tadd = {k: 0.0 for k in idx}; rep = {k: set() for k in idx}; n = 0
P(f'\n=== approximate search test: {N} reads, v2, K={K} V={V}, HNSW M=32 efSearch={EF}, {TH} threads ===')
with pod5.Reader(W + 'fc50k/stream/sorted.pod5') as rd:
    for rec in rd.reads():
        r = str(rec.read_id)
        if r not in pos: continue
        n += 1; x = rec.signal.astype(np.float32); m = np.median(x); x = np.clip((x - m) / (1.4826 * np.median(np.abs(x - m)) + 1e-6), -4, 4).astype(np.float32); cs = np.arange(CH // 2, len(x) - CH // 2, STRIDE)
        if len(cs):
            with torch.no_grad(): E = net(torch.tensor(np.stack([x[c - CH // 2: c + CH // 2] for c in cs]))[:, None]).numpy()
            for k, ix in idx.items():
                if ix.ntotal:
                    t0 = time.time(); S, I = ix.search(E, K); tsearch[k] += time.time() - t0; votes = collections.defaultdict(list)
                    for qi in range(len(cs)):
                        for t in I[qi]:
                            if t >= 0: votes[bank_rd[t]].append((int(cs[qi]), bank_c[t]))
                    for j, v in votes.items():
                        if len(v) >= V and consistent(v) >= V: rep[k].add((n, j))
                t0 = time.time(); ix.add(E); tadd[k] += time.time() - t0
            bank_rd += [n] * len(cs); bank_c += [int(c) for c in cs]
        if n % 5000 == 0: P(f'  {n} reads, bank {len(bank_c)}, search seconds so far: ' + ', '.join(f'{k} {v:.0f}' for k, v in tsearch.items()))
        if n >= N: break
# truth (reads numbered from 1 in arrival order)
tp = {}; keys = sorted(ext)
for ai, i in enumerate(keys):
    for j in keys[:ai]:
        a, b = ext[i], ext[j]
        if a[0] == b[0] and a[1] == b[1]:
            o = min(a[3], b[3]) - max(a[2], b[2])
            if o > 0: tp[(i + 1, j + 1)] = o
for k in idx:
    R = {p for p in rep[k] if p[0] - 1 in ext and p[1] - 1 in ext}; pr = np.mean([tp.get(p, 0) >= 100 for p in R]); rc = lambda a, b: 100 * np.mean([p in R for p, o in tp.items() if a <= o < b])
    P(f'{k:<6} reported {len(rep[k]):>7} (labelled {len(R)}) precision {100*pr:5.1f}% | recall 300-500 {rc(300,500):5.1f}  500-1000 {rc(500,1000):5.1f}  1-2kb {rc(1000,2000):5.1f}  2kb+ {rc(2000,1e9):5.1f} | search {tsearch[k]:.0f}s = {1000*tsearch[k]/n:.1f} ms/read, add {tadd[k]:.0f}s')
P(f'share of exact pairs also found by HNSW {100*len(rep["exact"] & rep["hnsw"])/max(1,len(rep["exact"])):.1f}%; HNSW-only pairs {len(rep["hnsw"]-rep["exact"])}')
P('APPROX_DONE')
