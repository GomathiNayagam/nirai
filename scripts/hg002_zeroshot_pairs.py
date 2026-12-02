"""Zero-shot pair test of the learned overlap seeder (v2, trained on melb2 only) on HG002 PromethION reads (run 20230428, pass reads, ligation kit, human).
Human depth in this run is only ~3x, so a whole-genome bank has almost no true overlaps.  Test set = ALL reads aligned to one chromosome (CHROM, default chr20; ~3x there) plus DISTRACTOR reads from the other chromosomes
(random share DISTR of them), so the bank also holds sequence that does not belong to the test region.  Reads are processed in file order (file index = run time), causal bank (earlier reads only), HNSW (M=32, efSearch 64), K=3, V=3, tol 0.1.
Truth = aligned extents from hg002_label.py labels (same chromosome and strand, overlap >= 100 bases counts as true).  Recall is computed over pairs of CHROM reads only.  Rawsamble is NOT included yet.
Saves raw votes (K=10 search, top-5 kept: chunk positions, rank, similarity, crowd gap) to /data/nirai/hg002_time/zs_votes.pkl; rules are scored offline by hg002_zeroshot_eval.py.
usage: hg002_zeroshot_pairs.py [CHROM] [DISTR] [NFILES] -> results/nirai_seeder_hg002_zeroshot.txt"""
import os, sys, re, glob, time, pickle, collections, numpy as np, pod5, torch
sys.path.append(os.path.expanduser('~/rawsamble_work/pylibs')); import faiss
CHROM = sys.argv[1] if len(sys.argv) > 1 else 'chr20'; DISTR = float(sys.argv[2]) if len(sys.argv) > 2 else 0.1; NF = int(sys.argv[3]) if len(sys.argv) > 3 else 10 ** 9
TH = int(os.environ.get('THREADS', 20)); torch.set_num_threads(TH); faiss.omp_set_num_threads(TH); CH = 2000; STRIDE = int(os.environ.get('STRIDE', 500)); K = 10; KEEP = 5; V = 3; TOL = 0.1; rng = np.random.default_rng(0)
LAB = '/data/nirai/hg002_labels_0428/'; POD = '/data/nirai/hg002_0428/pod5_pass/'; ENC = os.path.expanduser('~/rawsamble_work/melb2/moves/' + os.environ.get('ENC', 'overlap_enc_v2.pt'))
OUT = open(os.path.expanduser('~/thusumbu_repo/results/nirai_seeder_hg002_zeroshot.txt'), 'a')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); OUT.write(s + '\n'); OUT.flush()
src = open(os.path.expanduser('~/thusumbu_repo/scripts/overlap_train.py')).read(); ns = {}
exec(re.search(r'class Enc\(nn\.Module\):.*?\n(?=net = )', src, re.S).group(0), {'nn': torch.nn, 'F': torch.nn.functional, 'torch': torch}, ns)
net = ns['Enc'](); net.load_state_dict(torch.load(ENC)); net.eval()
files = sorted(glob.glob(LAB + '*.pkl'), key=lambda f: int(f.rsplit('_', 1)[1].split('.')[0]))[:NF]
def consistent(v):
    v = sorted(set(v)); best = 0
    for a in range(len(v)):
        c = 1
        for b in range(a + 1, len(v)):
            di, dj = v[b][0] - v[a][0], v[b][1] - v[a][1]
            if di > 0 and dj > 0 and abs(dj - di) <= TOL * di + 600: c += 1
        best = max(best, c)
    return best
def consistent_slope(v, tol=0.1, slack=600, smin=0.55, smax=1.8):
    """chain check that allows a different speed ratio (slope dj/di) per read pair: anchor x, second anchor y fixes the slope, count matches near that line"""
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
if os.environ.get('PREFILTER') == 'slope': consistent = consistent_slope
index = faiss.IndexHNSWFlat(64, 32, faiss.METRIC_INNER_PRODUCT); index.hnsw.efConstruction = 80; index.hnsw.efSearch = 64
bank_rd, bank_c = [], []; ext = []; inreg = []; rep = set(); allvotes = {}; n = 0; t0 = time.time(); nreg_bases = 0; tot_len = []
P(f'\n=== HG002 zero-shot, v2 (melb2-trained), region {CHROM}, distractor share {DISTR}, {len(files)} label files, HNSW, {TH} threads ===')
for fi, lf in enumerate(files):
    lab = pickle.load(open(lf, 'rb')); name = os.path.basename(lf)[:-4]
    sel = [r for r, v in lab.items() if v['chrom'] == CHROM or rng.random() < DISTR]
    if not sel: continue
    with pod5.Reader(POD + name + '.pod5') as rd:
        for rec in rd.reads(selection=sel):
            r = str(rec.read_id); v = lab[r]; n += 1; x = rec.signal.astype(np.float32); m = np.median(x); x = np.clip((x - m) / (1.4826 * np.median(np.abs(x - m)) + 1e-6), -4, 4).astype(np.float32)
            ext.append((v['chrom'], v['strand'], int(v['ref'].min()), int(v['ref'].max()))); inreg.append(v['chrom'] == CHROM); tot_len.append(len(x))
            if v['chrom'] == CHROM: nreg_bases += int(v['ref'].max() - v['ref'].min())
            cs = np.arange(CH // 2, len(x) - CH // 2, STRIDE)
            if len(cs) == 0: continue
            with torch.no_grad(): E = net(torch.tensor(np.stack([x[c - CH // 2: c + CH // 2] for c in cs]))[:, None]).numpy()
            if index.ntotal:
                S, I = index.search(E, K); votes = collections.defaultdict(list)
                for qi in range(len(cs)):
                    gap = float(S[qi][0] - S[qi][K - 1])
                    for rk in range(KEEP):
                        t = I[qi][rk]
                        if t >= 0 and S[qi][rk] >= float(os.environ.get('SIMMIN', 0.85)): votes[bank_rd[t]].append((int(cs[qi]), bank_c[t], rk, float(S[qi][rk]), gap))
                keep = {j: np.array(vv, np.float32) for j, vv in votes.items() if len(vv) >= 3 and consistent([(x[0], x[1]) for x in vv]) >= 3}
                if keep: allvotes[n - 1] = keep
            index.add(E); bank_rd += [n - 1] * len(cs); bank_c += [int(c) for c in cs]
    if fi % 20 == 0: P(f'  file {fi}/{len(files)}: reads {n}, bank {len(bank_c)}, reported pairs {len(rep)}, {time.time()-t0:.0f}s')
clen = {'chr20': 64444167}.get(CHROM, 1)
P(f'reads in bank {n}; region reads {sum(inreg)}; region depth ~{nreg_bases/clen:.2f}x; read length samples median {np.median(tot_len):.0f}; pairs with >=3 raw votes {sum(len(v) for v in allvotes.values())}')
pickle.dump(dict(votes=allvotes, ext=ext, inreg=inreg, tot_len=tot_len, chrom=CHROM), open(os.environ.get('VOTES', '/data/nirai/hg002_time/zs_votes.pkl'), 'wb'))
P('HG002ZERO_DONE')
