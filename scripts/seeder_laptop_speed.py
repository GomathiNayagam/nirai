"""Laptop test of the learned overlap seeder: speed and memory under a small CPU/RAM cap (run it with taskset on 4 cores and a systemd MemoryMax of 8 GB).
Streams melb2 first N reads in arrival order, one read at a time like a live run: read signal -> normalise -> encode chunks (2000 samples, stride 500) -> exact search of the bank of EARLIER reads (faiss) -> vote (K=3, V=3) -> add chunks to bank.
Reports time per stage, per-read latency by bank size, reads per second vs how fast the run produced them, peak memory.  usage: seeder_laptop_speed.py [N] [THREADS] [ENC]  -> results/nirai_seeder_laptop_speed_melb2.txt"""
import os, sys, re, time, resource, collections, numpy as np, pod5, torch
sys.path.append(os.path.expanduser('~/rawsamble_work/pylibs')); import faiss
N = int(sys.argv[1]) if len(sys.argv) > 1 else 50000; TH = int(sys.argv[2]) if len(sys.argv) > 2 else 4; ENC = sys.argv[3] if len(sys.argv) > 3 else 'overlap_enc_v2.pt'
torch.set_num_threads(TH); faiss.omp_set_num_threads(TH); W = os.path.expanduser('~/rawsamble_work/melb2/'); CH = 2000; STRIDE = 500; K = 3; V = 3; TOL = 0.1
OUT = open(os.path.expanduser('~/thusumbu_repo/results/nirai_seeder_laptop_speed_melb2.txt'), 'a')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); OUT.write(s + '\n'); OUT.flush()
src = open(os.path.expanduser('~/thusumbu_repo/scripts/overlap_train.py')).read(); ns = {}
exec(re.search(r'class Enc\(nn\.Module\):.*?\n(?=net = )', src, re.S).group(0), {'nn': torch.nn, 'F': torch.nn.functional, 'torch': torch}, ns)
net = ns['Enc'](); net.load_state_dict(torch.load(W + 'moves/' + ENC)); net.eval()
ids = [l.strip() for l in open(W + 'fc50k/stream/ids_first50000.txt')][:N]; pos = {r: i for i, r in enumerate(ids)}
if os.environ.get('IDX') == 'hnsw': index = faiss.IndexHNSWFlat(64, 32, faiss.METRIC_INNER_PRODUCT); index.hnsw.efConstruction = 80; index.hnsw.efSearch = 64
else: index = faiss.IndexFlatIP(64)
bank_rd = []; bank_c = []
T = collections.defaultdict(float); lat = []; nchunk = 0; t_all = time.time(); sig_s = 0
def consistent(v):
    v = sorted(set(v)); best = 0
    for a in range(len(v)):
        c = 1
        for b in range(a + 1, len(v)):
            di, dj = v[b][0] - v[a][0], v[b][1] - v[a][1]
            if di > 0 and dj > 0 and abs(dj - di) <= TOL * di + 600: c += 1
        best = max(best, c)
    return best
P(f'\n=== laptop test: {N} reads, {TH} threads, {ENC}, encoder params {sum(p.numel() for p in net.parameters())}, index ' + os.environ.get('IDX', 'exact') + ' ===')
n = 0; rd = pod5.Reader(W + 'fc50k/stream/sorted.pod5'); order = []
for rec in rd.reads():
    r = str(rec.read_id)
    if r not in pos: continue
    t0 = time.time(); x = rec.signal.astype(np.float32); sig_s += len(x) / 5000; m = np.median(x); x = np.clip((x - m) / (1.4826 * np.median(np.abs(x - m)) + 1e-6), -4, 4).astype(np.float32); t1 = time.time(); T['read+normalise'] += t1 - t0
    cs = np.arange(CH // 2, len(x) - CH // 2, STRIDE); n += 1
    if len(cs):
        with torch.no_grad(): E = net(torch.tensor(np.stack([x[c - CH // 2: c + CH // 2] for c in cs]))[:, None]).numpy()
        t2 = time.time(); T['encode'] += t2 - t1
        if index.ntotal:
            S, I = index.search(E, K); t3 = time.time(); T['search'] += t3 - t2; votes = collections.defaultdict(list)
            for qi in range(len(cs)):
                for t in I[qi]:
                    if t >= 0: votes[bank_rd[t]].append((int(cs[qi]), bank_c[t]))
            nrep = sum(1 for v in votes.values() if len(v) >= V and consistent(v) >= V); T['vote'] += time.time() - t3
        t4 = time.time(); index.add(E); bank_rd += [n] * len(cs); bank_c += [int(c) for c in cs]; T['add'] += time.time() - t4; nchunk += len(cs)
    lat.append(time.time() - t0)
    if n % 5000 == 0: P(f'  {n} reads, bank {index.ntotal} chunks, wall {time.time()-t_all:.0f}s, mean latency last 5000 reads {1000*np.mean(lat[-5000:]):.1f} ms, peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.2f} GB')
    if n >= N: break
wall = time.time() - t_all; lat = np.array(lat)
P(f'total wall {wall:.0f}s for {n} reads = {n/wall:.0f} reads/s; mean latency {1000*lat.mean():.1f} ms, p50 {1000*np.median(lat):.1f}, p95 {1000*np.percentile(lat,95):.1f}, p99 {1000*np.percentile(lat,99):.1f}, last 5000 reads mean {1000*lat[-5000:].mean():.1f} ms')
P('time by stage: ' + ', '.join(f'{k} {v:.0f}s ({100*v/wall:.0f}%)' for k, v in T.items()))
P(f'signal covered: {sig_s/3600:.1f} h of single-pore signal; run produced these reads in ~ the first {50000/568000*67.6:.1f} h of a 67.6 h, 568k-read run (read rate there ~{568000/(67.6*3600):.1f} reads/s); our rate {n/wall:.0f} reads/s')
P(f'bank {index.ntotal} chunks = {index.ntotal*64*4/1e6:.0f} MB; peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.2f} GB')
P('LAPTOP_DONE')
