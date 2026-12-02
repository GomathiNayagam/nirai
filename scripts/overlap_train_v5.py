"""v5 of the learned overlap seeder: ONE encoder trained on several organisms at once (bacteria, human, yeast), trained from scratch (INIT empty) so that a left-out organism is really unseen.
Same encoder, loss (InfoNCE: same reference position in different reads = positive; same read 300-800 bases away = hard negative) and augmentation (stretch 0.65-1.6, noise, gain) as v4.
Sources (each gets an equal share of every batch; env EXCLUDE drops some for leave-one-organism-out runs):
  bact  = melb2 (V. parahaemolyticus), last 25% of chromosome_1 held out (+-3 kb), as in all earlier versions
  human = HG002 PromethION runs 0428 + 0503 (labels from hg002_label.py), chromosomes TRAIN_CHROMS only; chr20 is never used (it is the exam)
  yeast = S. cerevisiae pooled gDNA (Zenodo 18860968, sacCer3 labels from hg002_label.py), last 25% of chrIV held out (+-3 kb)
Reads are spread over the run (evenly spaced label files) and capped per source (MAXREADS_*), so memory stays bounded; signals are kept as float16.
usage: overlap_train_v5.py [steps]   env: THREADS, ENC (output name, default overlap_enc_v5.pt), EXCLUDE (e.g. human or human,yeast), INIT (default none), MAXREADS_HUMAN / MAXREADS_YEAST, STRETCH_LO/HI, SMOKE=1 (tiny test)
 -> melb2/moves/$ENC, results/nirai_overlap_seeder_v5.txt"""
import os, sys, time, glob, pickle, re, collections, numpy as np, pod5, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(int(os.environ.get('THREADS', 20))); rng = np.random.default_rng(0); torch.manual_seed(0)
W = os.path.expanduser('~/rawsamble_work/melb2/'); STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 9000; CH = 2000; B = 96
SMOKE = os.environ.get('SMOKE') == '1'; ENC = os.environ.get('ENC', 'overlap_enc_v5_smoke.pt' if SMOKE else 'overlap_enc_v5.pt'); INIT = os.environ.get('INIT', ''); EXCL = set(x for x in os.environ.get('EXCLUDE', '').split(',') if x)
SLO = float(os.environ.get('STRETCH_LO', 0.65)); SHI = float(os.environ.get('STRETCH_HI', 1.6)); TRAIN_CHROMS = os.environ.get('TRAIN_CHROMS', 'chr15,chr16,chr17,chr18,chr19,chr21,chr22').split(',')
MAXR = {'human': int(os.environ.get('MAXREADS_HUMAN', 300 if SMOKE else 110000)), 'yeast': int(os.environ.get('MAXREADS_YEAST', 300 if SMOKE else 60000))}
HUMAN_SETS = [('/data/nirai/hg002_labels_0428/', '/data/nirai/hg002_0428/pod5_pass/'), ('/data/nirai/hg002_labels_0503/', '/data/nirai/hg002_0503/pod5_pass/')]
YEAST_SET = ('/data/nirai/yeast_labels/', '/data/nirai/yeast/raw/ygDNA_raw_1/pod5_skip_1/')
OUT = open(os.path.expanduser('~/thusumbu_repo/results/nirai_overlap_seeder_v5.txt'), 'a')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); OUT.write(s + '\n'); OUT.flush()
def norm16(x): m = np.median(x); return np.clip((x - m) / (1.4826 * np.median(np.abs(x - m)) + 1e-6), -4, 4).astype(np.float16)
def prep(ref, s):
    o = np.argsort(ref, kind='stable'); ref, s = ref[o], s[o]; u = np.r_[True, np.diff(ref) > 0]; return ref[u], s[u].astype(np.float32)
SRC = {}; t0 = time.time()
P(f'\n=== v5 training: steps {STEPS}, exclude {sorted(EXCL) or "none"}, init {INIT or "scratch"}, stretch {SLO}-{SHI}, smoke {int(SMOKE)} ===')
# ---- bacteria: melb2
if 'bact' not in EXCL:
    lab = pickle.load(open(W + 'moves/labels.pkl', 'rb')); clen = {l.split()[0]: int(l.split()[1]) for l in open(W + 'truth/ATCC_17802__202309/reference.fna.fai')}; TEST_LO = int(0.75 * clen['chromosome_1'])
    names = list(lab)[:300] if SMOKE else list(lab); sig = {}
    with pod5.Reader(W + 'fc50k/stream/sorted.pod5') as rd:
        for rec in rd.reads(selection=names): sig[str(rec.read_id)] = norm16(rec.signal.astype(np.float32))
    R = {}
    for r in names:
        if r not in sig: continue
        v = lab[r]; ok = v['base_ref'] >= 0; ref, s = prep(v['base_ref'][ok], v['base_sample'][ok]); R[r] = (ref, s, v['chrom'], v['strand'])
    SRC['bact'] = (R, sig, lambda ch, p: ch == 'chromosome_1' and TEST_LO - 3000 <= p); P(f'bact: {len(R)} reads ({time.time()-t0:.0f}s)')
def load_sets(sets, chroms, maxreads):
    """evenly spaced label files from every (label dir, pod5 dir); fill up to maxreads reads, every file contributing the same share"""
    files = []
    for ld, pd in sets:
        fs = sorted(glob.glob(ld + '*.pkl'), key=lambda f: int(f.rsplit('_', 1)[1].split('.')[0])); files.append([(f, pd + os.path.basename(f)[:-4] + '.pod5') for f in fs])
    R, sig = {}, {}; prm = np.random.default_rng(1)
    for x in files: prm.shuffle(x)            # files spread over the whole run, in random order
    order = [x[k] for k in range(max(len(y) for y in files)) for x in files if k < len(x)]   # interleave the label sets
    seen = set()
    for f, pf in order:
        if f in seen or len(R) >= maxreads or not os.path.exists(pf): continue
        seen.add(f); L = pickle.load(open(f, 'rb')); sel = [r for r, v in L.items() if (chroms is None or v['chrom'] in chroms) and len(v['ref']) >= 5]
        if not sel: continue
        sel = sel[:max(0, maxreads - len(R))]
        for r in sel: R[r] = (*prep(L[r]['ref'], L[r]['sample']), L[r]['chrom'], L[r]['strand'])
        with pod5.Reader(pf) as rd:
            for rec in rd.reads(selection=sel): sig[str(rec.read_id)] = norm16(rec.signal.astype(np.float32))
    return {r: v for r, v in R.items() if r in sig}, sig, len(seen)
if 'human' not in EXCL:
    R, sig, nfiles = load_sets(HUMAN_SETS, set(TRAIN_CHROMS), MAXR['human']); SRC['human'] = (R, sig, lambda ch, p: False); P(f'human: {len(R)} reads from {nfiles} files on {TRAIN_CHROMS} ({time.time()-t0:.0f}s)')
if 'yeast' not in EXCL:
    R, sig, nfiles = load_sets([YEAST_SET], None, MAXR['yeast']); clen_y = {}
    for r, (ref, s, ch, st) in R.items(): clen_y[ch] = max(clen_y.get(ch, 0), int(ref[-1]))
    LO_Y = int(0.75 * 1531933)   # sacCer3 chrIV length
    SRC['yeast'] = (R, sig, lambda ch, p: ch == 'chrIV' and LO_Y - 3000 <= p); P(f'yeast: {len(R)} reads from {nfiles} files ({time.time()-t0:.0f}s)')
assert SRC, 'no source left'
IDX = {}; NAMES = {}
for k, (R, sig, _) in SRC.items():
    idx = collections.defaultdict(list)
    for r, (ref, s, ch, st) in R.items():
        for b in range(int(ref[0]) // 500, int(ref[-1]) // 500 + 1): idx[(ch, st, b)].append(r)
    IDX[k] = idx; NAMES[k] = list(R)
def center(k, r, p):
    R, sig, _ = SRC[k]; ref, s, *_ = R[r]; c = int(np.interp(p, ref, s)); return c if CH // 2 <= c <= len(sig[r]) - CH // 2 and ref[0] - 100 <= p <= ref[-1] + 100 else None
def chunk_aug(k, r, c):
    sig = SRC[k][1]; f = float(np.exp(rng.uniform(np.log(SLO), np.log(SHI)))); L = int(CH * f); a = c - L // 2 + int(rng.integers(-20, 21))
    if a < 0 or a + L > len(sig[r]): return None
    x = np.interp(np.linspace(0, L - 1, CH), np.arange(L), sig[r][a:a + L].astype(np.float32))
    if rng.random() < 0.8: x = x + rng.normal(0, rng.uniform(0, 0.5), CH)
    return (x * rng.uniform(0.9, 1.1) + rng.normal(0, 0.1)).astype(np.float32)
def sample_one(k, tries=100000):
    R, _, in_test = SRC[k]; names = NAMES[k]; idx = IDX[k]
    for _ in range(tries):
        a = names[rng.integers(len(names))]; ref, s, ch, st = R[a]; p = int(rng.integers(ref[0], ref[-1]))
        if in_test(ch, p) or in_test(ch, p + 800) or in_test(ch, p - 800): continue
        cands = [r for r in idx[(ch, st, p // 500)] if r != a]
        if not cands: continue
        b = cands[rng.integers(len(cands))]; ca, cb = center(k, a, p), center(k, b, p); q = p + int(rng.choice([-1, 1]) * rng.integers(300, 800)); cn = center(k, b, q)
        if ca is None or cb is None or cn is None: continue
        x, y, z = chunk_aug(k, a, ca), chunk_aug(k, b, cb), chunk_aug(k, b, cn)
        if x is None or y is None or z is None: continue
        return x, y, z
    raise RuntimeError(f'source {k}: no positive pairs found (too few reads or too little depth)')
KEYS = list(SRC)
def sample_batch():
    X, Y, Z = [], [], []
    for i in range(B):
        x, y, z = sample_one(KEYS[i % len(KEYS)]); X.append(x); Y.append(y); Z.append(z)
    return torch.tensor(np.stack(X))[:, None], torch.tensor(np.stack(Y))[:, None], torch.tensor(np.stack(Z))[:, None]
src = open(os.path.expanduser('~/thusumbu_repo/scripts/overlap_train.py')).read(); ns = {}
exec(re.search(r'class Enc\(nn\.Module\):.*?\n(?=net = )', src, re.S).group(0), {'nn': nn, 'F': F, 'torch': torch}, ns)
net = ns['Enc']()
if INIT: net.load_state_dict(torch.load(W + 'moves/' + INIT))
net.train(); opt = torch.optim.AdamW(net.parameters(), 2e-3 if not INIT else 1e-3, weight_decay=1e-4); sch = torch.optim.lr_scheduler.OneCycleLR(opt, opt.param_groups[0]['lr'], total_steps=STEPS); t1 = time.time()
for step in range(STEPS):
    x, y, z = sample_batch(); e = net(torch.cat([x, y, z])); a, b, n = e[:B], e[B:2 * B], e[2 * B:]
    la = a @ torch.cat([b, n]).T / 0.07; lb = b @ torch.cat([a, n]).T / 0.07; tgt = torch.arange(B)
    loss = F.cross_entropy(la, tgt) + F.cross_entropy(lb, tgt); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    if step % 200 == 0 or step == STEPS - 1:
        with torch.no_grad(): ps = ' '.join(f'{k} {(la.argmax(1) == tgt)[i::len(KEYS)].float().mean().item():.2f}' for i, k in enumerate(KEYS))
        P(f'step {step} loss {loss.item():.3f} acc {(la.argmax(1) == tgt).float().mean().item():.2f} ({ps}) {time.time()-t1:.0f}s')
    if step % 1000 == 999: torch.save(net.state_dict(), W + 'moves/' + ENC)
torch.save(net.state_dict(), W + 'moves/' + ENC); P('V5_TRAIN_DONE')
