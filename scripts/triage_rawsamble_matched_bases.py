"""Fair frontier check (melb2 first 50,000 reads): the Rawsamble rule (nirai.triage.triage on online.paf) tuned to keep the SAME number of bases as the seeder arms, then variant calling.
Needed because the seeder arms keep fewer bases than the Rawsamble rule at D=3/5, so F1 numbers are not comparable until bases are matched.  Targets: 36.8 Mb (seeder K3V3 D=3), 45.2 (D=5), 41.0 (crowd K3V4 D=3), 48.6 (crowd K3V4 D=5).
Search: tau in a grid at D=3 and D=5 (length correction as in the packaged policy for D>=5), pick the setting whose bases are closest to the target.   -> results/nirai_triage_rawsamble_matched_bases_melb2.txt"""
import os, sys, numpy as np
W = os.path.expanduser('~/rawsamble_work/melb2/'); os.environ['TRUTH'] = W + 'truth/ATCC_17802__202309/'
sys.path.insert(0, '/home/sgomathi/thusumbu/experiments/experiment_038_rawsamble_replication/scripts'); import var_eval_lib as V
sys.path.insert(0, os.path.expanduser('~/thusumbu_repo')); from nirai.triage import read_paf, triage
OUT = open(os.path.expanduser('~/thusumbu_repo/results/nirai_triage_rawsamble_matched_bases_melb2.txt'), 'a')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); OUT.write(s + '\n'); OUT.flush()
names, qlen, recs = read_paf(W + 'fc50k/run/online.paf'); fq = {}
with open(W + 'fc50k/stream/first50000_hac.fastq') as f:
    while True:
        h = f.readline()
        if not h: break
        s, p, q = f.readline(), f.readline(), f.readline(); fq[h[1:].split()[0]] = h + s + p + q
keep = [i for i, n in enumerate(names) if n in fq]; real = np.array([len(fq[names[i]].split('\n')[1]) for i in keep])
def mb(ch): return real[[j for j, i in enumerate(keep) if ch[i]]].sum() / 1e6
def score(ch, tag):
    d = W + 'gate_eval/matched/' + tag; os.makedirs(d, exist_ok=True); sel = [j for j, i in enumerate(keep) if ch[i]]
    with open(d + '/reads.fastq', 'w') as o: o.writelines(fq[names[keep[j]]] for j in sel)
    r = V.score(d + '/reads.fastq', d, threads=8); r['Mb'] = real[sel].sum() / 1e6; return r
P('\n=== Rawsamble rule with bases matched to the seeder arms (melb2 first 50k; reference: all reads 56.1 Mb SNP F1 99.60 indel 77.92) ===')
for target, ref in ((36.8, 'seeder K3V3 D=3: SNP F1 98.33 indel 72.11'), (41.0, 'seeder+crowd K3V4 D=3: 99.03 / 73.17'), (45.2, 'seeder K3V3 D=5: 99.39 / 76.01'), (48.6, 'seeder+crowd K3V4 D=5: 99.52 / 76.83')):
    best = None
    for D in (1, 2, 3, 5):
        for tau in (0.05, 0.1, 0.15, 0.25, 0.35, 0.5, 0.7, 0.9):
            ch = triage(names, qlen, recs, D, tau=tau); m = mb(ch)
            if best is None or abs(m - target) < abs(best[0] - target): best = (m, D, tau, ch)
    m, D, tau, ch = best; r = score(ch, f'{target}'); P(f"target {target} Mb ({ref}) -> Rawsamble rule D={D} tau={tau}: {r['Mb']:.1f} Mb | SNP F1 {r['SNP']['F1']:.2f} | indel F1 {r['indel']['F1']:.2f}")
P('MATCHED_DONE')
