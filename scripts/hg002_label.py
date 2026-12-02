"""Signal-position labels for HG002 PromethION reads (for the zero-shot test of the overlap seeder).  Per pod5 file: Dorado fast v5.2.0 CPU --emit-moves, minimap2 to GRCh38 (no-alt), keep primary alignments with mapq >= 20 and >= 50% of the read aligned.
Stores, per read, every 10th aligned base as (reference position, signal sample) so a reference position can be turned into a signal position (linear interpolation).  Resumable: skips files whose output exists.
usage: hg002_label.py DIR_OF_POD5 OUT_DIR [N_FILES]"""
import os, sys, glob, pickle, subprocess, numpy as np, pysam
D = '/home/sgomathi/rawsamble_work/dorado_dl/bin/bin/dorado'; M = '/home/sgomathi/rawsamble_work/dorado_dl/models/dna_r10.4.1_e8.2_400bps_fast@v5.2.0'; REF = os.environ.get('REF', '/data/nirai/ref/GRCh38_map-ont.mmi')
src, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True); files = sorted(glob.glob(src + '/*.pod5'), key=lambda f: int(f.rsplit('_', 1)[1].split('.')[0]))
if len(sys.argv) > 3: files = files[:int(sys.argv[3])]
tmp = out + '/tmp'; os.makedirs(tmp, exist_ok=True); STEP = 10
for f in files:
    name = os.path.basename(f)[:-5]; o = f'{out}/{name}.pkl'
    if os.path.exists(o): continue
    sam, fq, al = f'{tmp}/{name}.sam', f'{tmp}/{name}.fq', f'{tmp}/{name}.al.sam'
    subprocess.run(f'taskset -c {os.environ.get("CORES", "0-23")} {D} basecaller {M} {f} --device cpu --emit-moves -b 64 --disable-read-splitting > {sam} 2> {tmp}/{name}.err', shell=True, check=True)
    info = {}
    with open(fq, 'w') as w:
        for r in pysam.AlignmentFile(sam, 'r', check_sq=False):
            mv = r.get_tag('mv'); stride = mv[0]; ts = r.get_tag('ts') if r.has_tag('ts') else 0; mv = np.array(mv[1:], np.int8); starts = ts + stride * np.flatnonzero(mv)
            if len(starts) != len(r.query_sequence): continue
            info[r.query_name] = (r.get_tag('ns') if r.has_tag('ns') else 0, starts.astype(np.int32)); w.write(f'@{r.query_name}\n{r.query_sequence}\n+\n{"".join(chr(q + 33) for q in r.query_qualities)}\n')
    subprocess.run(f'minimap2 -a -x map-ont -t {os.environ.get("MMT", "8")} --secondary=no {REF} {fq} > {al} 2> {tmp}/{name}.mm2.err', shell=True, check=True)
    res = {}; n_all = 0
    for r in pysam.AlignmentFile(al, 'r'):
        if r.is_unmapped or r.is_secondary or r.is_supplementary or r.query_name not in info: continue
        n_all += 1; ns, starts = info[r.query_name]; L = len(starts)
        if r.mapping_quality < 20 or r.query_alignment_length < 0.5 * L: continue
        ref = np.full(L, -1, np.int32)
        for q, t in r.get_aligned_pairs(matches_only=True): ref[(L - 1 - q) if r.is_reverse else q] = t
        ok = np.flatnonzero(ref >= 0); ok = ok[::STEP]
        res[r.query_name] = dict(chrom=r.reference_name, strand='-' if r.is_reverse else '+', n_samples=ns, ref=ref[ok], sample=starts[ok])
    pickle.dump(res, open(o + '.tmp', 'wb')); os.rename(o + '.tmp', o)
    for x in (sam, fq, al): os.remove(x)
    print(f'{name}: called {len(info)}, primary aligned {n_all}, kept {len(res)}', flush=True)
print('LABEL_DONE', flush=True)
