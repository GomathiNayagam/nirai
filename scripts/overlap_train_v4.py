"""v4 of the learned overlap seeder = v3 recipe with WIDER stretch augmentation (env STRETCH_LO/HI, default 0.65-1.6, was 0.8-1.3), init from v3.  v3 text: fine-tune v2 on HUMAN PromethION reads (HG002 run 20230428, labels from hg002_label.py) mixed with the melb2 bacterial loci, so it does not forget bacteria.
Same encoder, loss (InfoNCE, same reference position in different reads = positive; same read 300-800 bases away = hard negative) and augmentation as overlap_train.py.  Half of every batch comes from melb2 (chromosome_1 last 25% held out as before),
half from HG002 reads on TRAIN_CHROMS.  chr20 is NEVER used (it is the exam: hg002_zeroshot_pairs.py with ENC=overlap_enc_v3.pt).  Labels keep every 10th aligned base; positions between are linearly interpolated.
usage: overlap_train_v4.py [steps]  env: THREADS, INIT (default v2 weights), ENC (output name)   -> melb2/moves/$ENC, results/nirai_overlap_seeder_v4.txt"""
import os, sys, time, glob, pickle, re, collections, numpy as np, pod5, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(int(os.environ.get('THREADS', 20))); rng = np.random.default_rng(0); torch.manual_seed(0)
W = os.path.expanduser('~/rawsamble_work/melb2/'); STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 6000; CH = 2000; B = 96
ENC = os.environ.get('ENC', 'overlap_enc_v4.pt'); INIT = os.environ.get('INIT', 'overlap_enc_v3.pt'); SLO = float(os.environ.get('STRETCH_LO', 0.65)); SHI = float(os.environ.get('STRETCH_HI', 1.6)); TRAIN_CHROMS = os.environ.get('TRAIN_CHROMS', 'chr15,chr16,chr17,chr18,chr19,chr21,chr22').split(',')
LAB = '/data/nirai/hg002_labels_0428/'; POD = '/data/nirai/hg002_0428/pod5_pass/'; MAXF = int(os.environ.get('MAXF', 10 ** 9))
OUT = open(os.path.expanduser('~/thusumbu_repo/results/nirai_overlap_seeder_v4.txt'), 'a')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); OUT.write(s + '\n'); OUT.flush()
def norm16(x): m = np.median(x); return np.clip((x - m) / (1.4826 * np.median(np.abs(x - m)) + 1e-6), -4, 4).astype(np.float16)
# ---- melb2 (as in overlap_train.py)
t0 = time.time(); lab = pickle.load(open(W + 'moves/labels.pkl', 'rb')); clen = {l.split()[0]: int(l.split()[1]) for l in open(W + 'truth/ATCC_17802__202309/reference.fna.fai')}; TEST_LO = int(0.75 * clen['chromosome_1'])
sigM = {}
with pod5.Reader(W + 'fc50k/stream/sorted.pod5') as rd:
    for rec in rd.reads(selection=list(lab)): sigM[str(rec.read_id)] = norm16(rec.signal.astype(np.float32))
RM = {}
for r, v in lab.items():
    ok = v['base_ref'] >= 0; ref = v['base_ref'][ok]; s = v['base_sample'][ok]; o = np.argsort(ref, kind='stable'); ref, s = ref[o], s[o]; u = np.r_[True, np.diff(ref) > 0]; RM[r] = (ref[u], s[u].astype(np.float32), v['chrom'], v['strand'])
P(f'\n=== v4 fine-tune (stretch {SLO}-{SHI}): init {INIT}, steps {STEPS}, melb2 reads {len(sigM)} ({time.time()-t0:.0f}s) ===')
# ---- HG002 reads on the training chromosomes
RH, sigH = {}, {}
files = sorted(glob.glob(LAB + '*.pkl'), key=lambda f: int(f.rsplit('_', 1)[1].split('.')[0]))[:MAXF]
for f in files:
    L = pickle.load(open(f, 'rb')); sel = [r for r, v in L.items() if v['chrom'] in TRAIN_CHROMS and len(v['ref']) >= 5]
    if not sel: continue
    for r in sel:
        v = L[r]; o = np.argsort(v['ref'], kind='stable'); ref, s = v['ref'][o], v['sample'][o]; u = np.r_[True, np.diff(ref) > 0]; RH[r] = (ref[u], s[u].astype(np.float32), v['chrom'], v['strand'])
    with pod5.Reader(POD + os.path.basename(f)[:-4] + '.pod5') as rd:
        for rec in rd.reads(selection=sel): sigH[str(rec.read_id)] = norm16(rec.signal.astype(np.float32))
RH = {r: v for r, v in RH.items() if r in sigH}; P(f'HG002 training reads {len(RH)} on {TRAIN_CHROMS} ({time.time()-t0:.0f}s)')
def build(R):
    idx = collections.defaultdict(list)
    for r, (ref, s, ch, st) in R.items():
        for b in range(int(ref[0]) // 500, int(ref[-1]) // 500 + 1): idx[(ch, st, b)].append(r)
    return idx
IDX = {'M': build(RM), 'H': build(RH)}; SRC = {'M': (RM, sigM), 'H': (RH, sigH)}; NAMES = {k: list(v[0]) for k, v in SRC.items()}
def in_test_m(ch, p): return ch == 'chromosome_1' and TEST_LO - 3000 <= p
def center(k, r, p):
    R, sig = SRC[k]; ref, s, *_ = R[r]; c = int(np.interp(p, ref, s)); return c if CH // 2 <= c <= len(sig[r]) - CH // 2 and ref[0] - 100 <= p <= ref[-1] + 100 else None
def chunk_aug(k, r, c):
    sig = SRC[k][1]; f = float(np.exp(rng.uniform(np.log(SLO), np.log(SHI)))); L = int(CH * f); a = c - L // 2 + int(rng.integers(-20, 21))
    if a < 0 or a + L > len(sig[r]): return None
    x = np.interp(np.linspace(0, L - 1, CH), np.arange(L), sig[r][a:a + L].astype(np.float32))
    if rng.random() < 0.8: x = x + rng.normal(0, rng.uniform(0, 0.5), CH)
    return (x * rng.uniform(0.9, 1.1) + rng.normal(0, 0.1)).astype(np.float32)
def sample_one(k):
    R = SRC[k][0]; names = NAMES[k]; idx = IDX[k]
    while True:
        a = names[rng.integers(len(names))]; ref, s, ch, st = R[a]; p = int(rng.integers(ref[0], ref[-1]))
        if k == 'M' and (in_test_m(ch, p) or in_test_m(ch, p + 800) or in_test_m(ch, p - 800)): continue
        cands = [r for r in idx[(ch, st, p // 500)] if r != a]
        if not cands: continue
        b = cands[rng.integers(len(cands))]; ca, cb = center(k, a, p), center(k, b, p); q = p + int(rng.choice([-1, 1]) * rng.integers(300, 800)); cn = center(k, b, q)
        if ca is None or cb is None or cn is None: continue
        x, y, z = chunk_aug(k, a, ca), chunk_aug(k, b, cb), chunk_aug(k, b, cn)
        if x is None or y is None or z is None: continue
        return x, y, z
def sample_batch():
    X, Y, Z = [], [], []
    for i in range(B):
        x, y, z = sample_one('M' if i % 2 == 0 else 'H'); X.append(x); Y.append(y); Z.append(z)
    return torch.tensor(np.stack(X))[:, None], torch.tensor(np.stack(Y))[:, None], torch.tensor(np.stack(Z))[:, None]
src = open(os.path.expanduser('~/thusumbu_repo/scripts/overlap_train.py')).read(); ns = {}
exec(re.search(r'class Enc\(nn\.Module\):.*?\n(?=net = )', src, re.S).group(0), {'nn': nn, 'F': F, 'torch': torch}, ns)
net = ns['Enc'](); net.load_state_dict(torch.load(W + 'moves/' + INIT)); net.train()
opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=STEPS); t1 = time.time()
for step in range(STEPS):
    x, y, z = sample_batch(); e = net(torch.cat([x, y, z])); a, b, n = e[:B], e[B:2 * B], e[2 * B:]
    la = a @ torch.cat([b, n]).T / 0.07; lb = b @ torch.cat([a, n]).T / 0.07; tgt = torch.arange(B)
    loss = F.cross_entropy(la, tgt) + F.cross_entropy(lb, tgt); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    if step % 200 == 0 or step == STEPS - 1: P(f'step {step} loss {loss.item():.3f} acc {(la.argmax(1) == tgt).float().mean().item():.2f} {time.time()-t1:.0f}s')
    if step % 1000 == 999: torch.save(net.state_dict(), W + 'moves/' + ENC)
torch.save(net.state_dict(), W + 'moves/' + ENC); P('V4_TRAIN_DONE')
