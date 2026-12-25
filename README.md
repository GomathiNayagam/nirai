# Nirai

Nirai decides, from raw nanopore signal alone, which reads are worth basecalling. The decision uses no basecalls and no reference, and it does not need to know the organism. After basecalling, it can also correct the calls by letting overlapping reads vote.

- **Triage (redundancy):** once a region of the sample is already covered to the depth you want, further reads of it are put on the back burner. A small neural network (the *seeder*) finds overlaps between reads directly from the signal, and a causal rule uses only earlier reads to decide each new one.
- **Gate (quality):** predicts from the first 0.4 to 1 s of a read whether it will be a low-quality read, so it need not be basecalled.
- **Merge (better calls from overlapping reads):** after basecalling, overlapping reads from both strands vote on each other's letters. In deep runs this brings single reads of Dorado's fast model close to hac on average, but not assemblies or variant calls. See *Merge* below.
- **Nirai Stack (joint calling, research prototype, library only):** calls the bases of one stretch of DNA from the signals of several overlapping reads at once. The seeder finds the partner reads, DTW lines their signals up, and a small network reads them together and uses each partner's DTW cost to decide how far to trust it. See *Nirai Stack* below.

Scope: ONT R10.4.1 (5 kHz, 400 bases/s) and newer, recorded POD5 files. Status: research prototype. Nirai does not eject reads from the pore (no Read Until).

## Install

```
git clone https://github.com/GomathiNayagam/nirai && cd nirai
pip install .                 # gate and PAF triage: numpy pandas scikit-learn pod5 joblib
pip install ".[seeder]"       # + torch: signal-based triage (recommended)
pip install ".[fast]"         # + faiss-cpu: faster search for large runs
pip install ".[fast,merge]"   # + pysam: everything `nirai run` can use (merge also needs a C compiler and minimap2)
pytest -q                     # optional: run the tests (pip install ".[dev]")
```

The frozen model weights (seeder 1.3 MB, gate CNN 160 KB, Stack 2.5 MB) ship inside the package.

## Use

**Everything in one command** (recorded POD5 files; [Dorado](https://github.com/nanoporetech/dorado) must be installed):

```
nirai run run/pod5/ -o out --dorado /path/to/dorado --model fast
```

This runs the quality gate, the seeder and triage, Dorado on the kept reads only, and the merge. `out/` holds `merged.fasta` (final reads), `calls.bam` (Dorado's own calls), `decisions.tsv`, `overlaps.tsv` and `summary.json` (counts and seconds per stage). `--model hac` or `sup` works the same way, `-D 10` is the setting for variant calling or assembly, `--no-merge` stops after Dorado. The gate switches itself on only for native-barcode kits, where it was validated (`--gate on|off` overrides). The stages can also be run one by one, as below.

Triage from POD5 files, listed in arrival order:

```
nirai triage --pod5 run/pod5/*.pod5 -D 5 -o decisions.tsv
```

`decisions.tsv` has one line per read: `basecall` or `back_burner`. Basecall the first group now and the second only if you need more depth later.

- `-D` is the wanted same-strand depth per position. The rule counts overlaps on the same strand only, so `-D 5` gives roughly 10x total. Use 5 by default and **10 when the reads go to variant calling or assembly** (44x *K. pneumoniae*: D=5 skips 49% of bases and loses indel accuracy, D=10 skips 30% and stays at the all-reads indel F1; two-species assembly needed D=10).
- Search is approximate (HNSW, M=16, efConstruction=100) by default: on 10,000 reads it found 99.4% of the pairs the exact search finds, gave the same decision for 99.8% of reads and ran 2.4 times faster. The index stores its vectors in 8 bits per number, with one fixed scale for every run and organism: on 31,422 *K. pneumoniae* reads (44x) it found the same share of true overlaps as 32-bit storage (54.7% and 54.6%, precision 98.7% for both), with the same decision for 98.4% of reads and a peak memory of 3.9 instead of 5.5 GB. `Seeder(compact=False)` gives 32-bit storage. `--exact` gives exact search. It needs `faiss-cpu` (`pip install ".[fast]"`); without it the exact search runs.
- `--index-chosen-only`: only reads chosen for basecalling join the search bank. The index is smaller and faster, but slightly less data is skipped. On 44x *K. pneumoniae* (31,422 reads, one run per setting): at D=5 index time falls from 24.8 to 12.9 ms per read, peak memory from 4.0 to 2.7 GB, and the data kept rises from 50.9 to 53.7%; at D=10, 23.7 to 16.5 ms, 3.9 to 2.9 GB, and 70.0 to 71.6%. SNP F1 is unchanged and indel F1 is within 0.4 points (89.4 and 89.9 at D=5, 92.8 and 92.5 at D=10). Useful with fast models, live runs and low-memory devices; with hac on a CPU the extra basecalling costs more time than the index saves, so it is off by default. (An earlier version of this page said 57% kept at D=5; that test did not feed the new decisions back into the index.)
- Reads shorter than about 1 kb are always basecalled (they cost little and carry little overlap information). `--min-bases 0` turns this off.
- `--min-score` (default 1.0) is the seeder's pair score needed to call an overlap. Lower values find more overlaps with lower precision.
- `--batch` (default 400): reads of one batch do not see each other, as in a live run.

**Amplicon libraries (16S, ITS, other short fragments).** If you know the library is an amplicon library, add `--amplicon`:

```
nirai triage --pod5 run/pod5/*.pod5 --amplicon -o decisions.tsv          # D=10, --sim 0.8
nirai abundance --decisions decisions.tsv --labels labels.tsv              # labels.tsv: read_id<TAB>species for the basecalled reads
```

The genomic rule builds overlap chains and finds few skippable reads when thousands of reads carry the same sequence. `--amplicon` instead counts how many earlier chosen reads already hold near-identical chunks and skips a read when that count reaches `-D`. For every skipped read `decisions.tsv` lists its nearest chosen reads; `nirai abundance` counts each skipped read as the majority group of those neighbours, so the abundance table stays close to the all-reads table. Measured on one ZymoBIOMICS D6305 16S run (30,000 reads, one replicate, 8 species): D=5 skips 73% of reads and the abundance is 3.3 points from the all-reads result (sum of absolute differences), D=10 skips 62% (2.3 points); wrong group on 4.6% of the skipped reads (mostly *E. coli* vs *Salmonella*). The all-reads result is itself 28.8 points from the certificate (PCR and primer bias); this does not fix that. Against Dorado hac it saves compute; against Dorado fast the front end costs about as much as it saves. Not tested: other amplicon libraries, a threshold sweep other than 0.8/0.9, rare species. Do not use it on genomic data (6% of bases saved at best). `--amplicon` also works in `nirai watch`.

Gate (scalar-feature model; train it on pass and fail folders of a run with known labels):

```
nirai train-gate --pass-dir run/pod5_pass --fail-dir run/pod5_fail -o gate.joblib
nirai gate --model gate.joblib run/pod5/*.pod5 --keep 0.98 -o gate.tsv          # median-anchored threshold is the default
nirai triage --pod5 run/pod5/*.pod5 -D 5 --gate gate.tsv -o decisions.tsv    # reads the gate marked skip are not basecalled
```

`--keep 0.98` sets the threshold from the run itself (no labels): it keeps about 98% of reads and follows the quality of the run.

Triage from a Rawsamble / RawHash2 `--online` overlap file instead of the seeder:

```
nirai triage --paf online.paf -D 5 -o decisions.tsv
```

### Python

```python
from nirai.seeder import Seeder
from nirai.triage import triage

s = Seeder()                                   # frozen weights, pair score >= 1.0
recs = {}
for names, signals in batches:                 # reads in arrival order (raw signal arrays)
    recs.update(s.add_reads(names, signals))
chosen = triage(all_names, s.qlen, recs, D=5, length_correct=False)   # boolean array
```

Defaults: the conv layers run once per read (`run_once=True`, windows every 480 samples, score scaled by 480/500 so the threshold keeps its meaning), one search per block of reads, approximate (HNSW M=16, efConstruction=100, efSearch 128) when faiss is installed. `Seeder(run_once=False)` gives the original per-window setting; `Seeder(hnsw_ef=0)` gives exact search; `Seeder(k=50, rank=50)` raises the neighbours kept per chunk (needed only for chain rules on amplicon data; `--amplicon` does not use it). `index=` on `add_reads` / `add_reads_chains` (a list of bool, or a function of the search result) keeps reads out of the bank.

The 1.0 s CNN gate is on the command line too: `nirai gate --cnn run/pod5/*.pod5 -o gate.tsv` (label-free median-anchored threshold, keep 0.98; native-barcode R10.4.1 runs only; the first ~800 reads are warm-up and always basecalled). It was tested on several species and on PromethION data (AUC 0.8-0.94, weaker on rapid-barcode runs: 0.64); the share of low-quality reads it catches at 98% good reads kept varies a lot between runs (about 17% to 66%) and is small in pass-heavy runs. The gate CNN is also available as `nirai.gate_cnn.load_cnn_gate("nirai/data/gate_cnn_1.0s.pt")`.

### Live mode (watch a folder)

```
nirai watch /path/to/pod5_folder -o decisions.tsv -D 5 [--gate] [--amplicon] [--index-chosen-only] [--stack 3] [--telemetry t.jsonl]
```

`--gate` puts the CNN gate in front of triage; `--stack N` calls up to N skipped reads per file with Nirai Stack (research prototype, written to `decisions.tsv.stack.fa`); `--telemetry` writes one JSON line per file (stage times, counts) for a dashboard (`tools/telemetry_server.py`).

Watches a folder that the sequencer software fills with POD5 files. When a file has stayed unchanged for `--settle` seconds (default 2) and opens, every read in it gets a decision (`basecall` or `back_burner`), appended to the output TSV with the time from "file finished" to "decision". Decisions use only earlier reads, the same rule as `nirai triage`. It stops after `--idle-exit` seconds with no new file (default: runs until you stop it).

To try it without a sequencer, replay a recorded run into a folder: `python3 tools/replay_pod5.py SORTED.pod5 folder --reads-per-file 400 --reads-per-second 2.3 --files 10`.

What was tested: a replay of 4,000 melb2 reads (10 files of 400, sped up to 20 reads/s) on 6 cores. Every file got its decisions 1.3-2.6 s after the settle wait ended (so about 3-5 s after the file was finished, with the default 2 s settle). Not tested: a real MinKNOW run, files of 4,000 reads, long runs, or what happens at deep coverage. This mode only writes decisions; it does not eject reads (no Read Until).

## How the seeder works

Every read is cut into 2000-sample chunks (stride 500). A 333k-parameter 1D CNN turns each chunk into a 64-number vector; chunks from the same genome position, in different reads, get similar vectors. A new read is searched against the chunks of all earlier reads. A pair of reads is an overlap when at least three chunk matches lie on one line (relative speed 0.55 to 1.8). The pair score is the sum of (similarity - 0.70) over that chain, and pairs with a score of 1.0 or more are used. The triage rule then estimates the depth in each 1 kb window of the new read from overlaps with already-chosen reads and chooses the read if the average shortfall against `-D` is at least 25%.

The network was trained on bacterial reads only; everything below is zero-shot.

## What to expect

Measured on recorded runs, replaying reads in arrival order:

| Test | Result |
|---|---|
| *K. pneumoniae*, 44x, 4 flow cells | `-D 5` skips 43 to 53% of bases, `-D 10` 24 to 35%; SNP F1 within 0.02 of all reads; indel F1 at or above first-come at the same bases |
| Rare genome (a second species at 6x and 20x added to the above) | the rare genome keeps about its full depth, where first-come and random subsets lose part of it |
| Regions at 21x on an 11x background | the over-covered regions lose 23% of their reads, the rest 8% (first-come: both 7%); no position drops below 5x |
| Pair precision of the overlaps | 91 to 98% on bacterial mixes, 86% on yeast (nuclear), 72% on human chr20 |

### Assembly: eleven read sets, one genome

The 44x *K. pneumoniae* KPC2 run (Dorado hac reads), assembled with Flye `--nano-hq` at the same settings and compared with the known genome (one chromosome, three plasmids). Random and first-come sets hold the same number of bases as the triage set they are compared with. One Flye run per set.

| Reads | Bases (Mb) | Chromosome closed | Plasmids closed (of 3) | Genome covered | Errors per 100 kb | *S. aureus* contigs |
|---|---|---|---|---|---|---|
| All | 270.7 | yes | 3 | 100% | 0.5 | 0 |
| **Triage `-D 5`** | 135.8 | yes | 1 | 100% | 2.2 | **14 (0.77 Mb)** |
| Random 1 | 135.8 | yes | 2 | 100% | 1.1 | 0 |
| Random 2 | 135.8 | yes | 2 | 100% | 2.4 | 0 |
| Random 3 | 135.8 | yes | 2 | 99.96% | 1.1 | 0 |
| First-come | 135.8 | yes | 3 | 100% | 0.8 | 0 |
| **Triage `-D 3`** | 109.8 | yes | 3 | 100% | 1.0 | **19 (1.12 Mb)** |
| Random 1 | 109.9 | yes | 3 | 100% | 2.5 | 1 (0.02 Mb) |
| Random 2 | 109.9 | yes | 2 | 99.97% | 2.1 | 0 |
| Random 3 | 109.9 | yes | 2 | 100% | 1.9 | 0 |
| First-come | 109.9 | yes | 3 | 100% | 1.5 | 0 |

- **For the main genome, triage does no clear harm and gives no clear gain.** Half the data is enough here however it is picked, and the differences in errors and plasmids go both ways (worse than most at D=5, best at D=3).
- **Triage keeps rare DNA.** This public run holds a little DNA from other bacteria, mostly *Staphylococcus aureus* (probably reads from other samples on the flow cells; not confirmed). Triage at D=5 kept 47% of the KPC2 bases but about 99% of the bases that match no KPC2 sequence, without being told which is which.
- **It is not only an effect of the assembler's settings.** Normal Flye drops low-depth DNA, so the main sets were repeated with `--meta`, which does not. *S. aureus* sequence recovered: all reads 0.56 Mb, triage 1.11 Mb (D=5) and 0.86 Mb (D=3), random halves 0.10 to 0.13 Mb (D=5) and 0 to 0.09 Mb (D=3). These are partial genomes (about 2.8 Mb in full) at only 3 to 8x, so expect errors in them.
- **For a pure isolate this is a side effect to watch:** contamination becomes easier to see in the assembly, so check small low-depth contigs. Kept reads also no longer show the true species proportions.

## Limits

- The seeder finds roughly half of the true overlaps and reports them shorter than they are, so Nirai under-estimates depth and skips less than a perfect overlap finder would (about 20% of what it could in one test). Errors are on the safe side: it keeps extra reads, it does not lose coverage.
- Yeast: precision is good but recall of long overlaps is low (29%), so savings will be small there. Human repeats produce false overlaps (precision 72% on chr20).
- Short reads (under about 1 kb) are not triaged. Samples with very low depth gain little; Nirai helps when a run would otherwise reach well above the depth you need.
- The gate transfers weakly to a new run and organism; use the per-run threshold (`--keep`) and check the share of reads it flags.
- Everything runs on recorded POD5 files; there is no live integration with the sequencer.

## Merge

```
nirai triage --pod5 run/pod5/*.pod5 -D 10 -o decisions.tsv
grep -w basecall decisions.tsv | cut -f1 > keep.txt
dorado basecaller fast run/pod5 --read-ids keep.txt --emit-moves > calls.bam
nirai merge --calls calls.bam -o merged.fasta
```

Each read is called once by Dorado. [minimap2](https://github.com/lh3/minimap2) then compares the letters of all called reads with each other, Nirai lines up the overlapping ones, turns those from the opposite strand around, and takes a vote at every position, weighted by base quality. No reference and no training. FASTQ works too.

**Why both strands (new in 0.7.0).** A basecaller's repeated mistakes mostly depend on the strand. On 44x *K. pneumoniae*, where a vote of 8 same-strand fast reads was wrong, the opposite strand was right 97% of the time.

Average identity to the reference (aligned part of the reads, same reads in each row):

| Data | fast | fast + merge, same strand (old) | fast + merge, both strands | hac | hac + merge, both strands |
|---|---|---|---|---|---|
| *K. pneumoniae*, D=10, 15,458 reads | 90.95% | 95.37% | **97.34%** | 97.32% | **99.71%** |
| *S. dysgalactiae*, 10,000-read two-species mix, 220 reads with hac calls | 91.45% | 94.78% | **96.71%** | 97.42% | not tested |
| *S. pyogenes*, the rarer species of that mix, 1,510 reads (hac: 25 reads only) | 91.81% | 92.50% | **94.61%** | 97.85% | not tested |

The median *K. pneumoniae* read is still better with hac (98.21%) than with fast + merge (97.75%).

**Against sup (24 Dec 2026).** Public hac and sup calls of the same reads (NanoVarBench, SRA), next to our own newer hac calls. *K. pneumoniae* 44x, triage D=10, the same 14,968 reads in each row; assembly = Flye, one run per row.

| Reads | Identity per read | Errors per 1,000 letters | Reads without any error | Assembly errors per 100 kb |
|---|---|---|---|---|
| public hac | 96.36% | 36.4 | 0.2% | 3.0 |
| our hac | 97.32% | 26.8 | 0.6% | 0.5 |
| public sup | 97.88% | 21.2 | 1.4% | **0.2** |
| fast + merge | 97.40% | 26.0 | 0% | 152 (16 partners, before the filter was added) |
| **public hac + merge** | **99.49%** | **5.1** | 3.8% | 6.3 |
| **our hac + merge** | **99.72%** | **2.8** | 14.0% | 2.0 |
| public sup + merge | 99.79% | 2.1 | 24.4% | 0.9 |

- Per read, hac + merge has about 4 times fewer errors than sup (both public), because merge combines several reads and sup sees only one.
- **This does not carry over to assemblies.** Merging first made the assembly slightly worse for all three (hac 0.5 to 2.0, sup 0.2 to 0.9). The assembler already combines the reads itself.
- 95% of these reads had 6 or more partners. For the 586 reads without a partner, sup is slightly better (88.75 vs 88.41%).
- One genome. The public sup calls may come from an older model than today's sup.

**Related work.** Correcting reads from their overlaps is an established idea ([Canu](https://github.com/marbl/canu), [Racon](https://github.com/isovic/racon), [HERRO](https://github.com/lbcb-sci/herro), which is also in Dorado as `dorado correct`). Merge is a small, training-free version of it that runs on a CPU. The new part of Nirai is the overlap search in raw signal before basecalling.

Settings:
- `--strands same` is the old way: the seeder's same-strand overlaps, from `nirai triage --overlaps overlaps.tsv`. It is faster and less accurate. It is also used, with a message, when minimap2 is missing and an overlaps file is given.
- `--max-partners` (default 8): 16 gave +0.1 points on *K. pneumoniae* and nothing on the strep mix.
- `--earlier-only` uses only partners that arrived before the read, as in a live run. It needs `--overlaps`, which holds the arrival order.

Limits of merge:
- **Do not assemble merged reads, and do not call variants or resistance genes from them.** Use Dorado's own calls (`calls.bam`), best with hac. *K. pneumoniae*, D=10, Flye, errors per 100 kb: fast 134, fast + merge 152 with both strands (260 with one strand), hac 0.5. Wrong letters fall (48 to 29) but extra and missing letters rise (86 to 123), because fast miscounts runs of one letter on both strands. Genes with an intact reading frame: fast 55%, fast + merge 43%, hac 98%. (Both-strand figures are with up to 16 partners, before the filter for related species was added.) Indel F1 also fell when variants were called from merged reads (measured with the same-strand version).
- **Closely related species in one sample:** reads of the rarer species can take letters from the common one. An overlap is therefore dropped when the two reads differ more than their own base qualities explain. In the strep mix (about 90% identical genomes) this cut the *S. pyogenes* reads that got worse by more than 0.5 points from 13.6% to 0.7%, but 93 of 1,510 (6%) still ended up closer to the other species (1 with fast alone, 4 with `--strands same`). For mixed strains or rare species, use Dorado's own calls or `--strands same`. The cutoff was chosen on this mix; a second mix is shown below.
- Merged reads share information, so they are not independent observations. A minority variant can be outvoted.
- It does little in shallow runs, and nothing for reads without partners.

**Closely related species, second test (24 Dec 2026).** *K. pneumoniae* + *K. variicola* (about 95% identical), fast reads, one species common and 2,500 reads of the other. Neither species was used to choose the cutoff, and it was not changed (0.70).

| Rare species | | fast | merge, no filter | merge, released filter | hac |
|---|---|---|---|---|---|
| *K. variicola*, 1,857 reads | identity | 92.46% | 95.07% | **96.36%** | 98.24% |
| | worse than fast by more than 0.5 points | - | 4.7% | **0.9%** | 0.2% |
| | closer to the other species | 2% | 31% | **11%** | 2% |
| *K. pneumoniae*, 1,705 reads | identity | 90.72% | 93.87% | **94.83%** | 97.10% |
| | worse than fast by more than 0.5 points | - | 5.9% | **0.7%** | 0.2% |
| | closer to the other species | 2% | 42% | **13%** | 2% |

The cutoff holds on this mix (0.80 and 0.60 were both worse on average identity), and the common species loses at most 0.06 points. The problem is reduced, not solved: 11 to 13% of the rare reads still end up closer to the wrong species. hac + merge was not tested on this mix.

## Nirai Stack (joint calling of overlapping reads; research prototype)

**For better calls from overlapping reads, use *Merge* above:** it is faster and more accurate than Stack (Stack 85.9% on the same 40 reads). Stack stays in the package as a research prototype.

### What it does

Gate and triage decide which reads to basecall. Stack is the third arm: it calls the bases itself, and it does so from several overlapping reads at once instead of one read at a time. Reads of the same stretch of DNA carry independent noise, so calling them together removes part of it.

Steps for one stretch of the backbone read:

1. **Partners.** The seeder finds other reads that overlap the stretch and gives a rough start position in each (`start_from_chain`).
2. **Align.** Banded DTW lines each partner signal up with the backbone signal. The DTW cost (mean mismatch per point) says how well the two signals agree.
3. **Call.** A 620k-parameter network (shared conv encoder, a fusion over reads, a 2-layer BiGRU, CTC) reads the backbone plus up to 3 partners and writes the bases. Each partner's DTW cost is an input, so the network can learn to trust a badly aligned partner less.

Stack needs no reference and no basecalls. It is a library module (`nirai.stack`), not part of the command line. Needs `pip install ".[seeder]"`; the banded DTW is a small C function compiled on first use (a slow pure-Python version is the fallback).

### How to use

**Whole read** (this is what the whole-read table below measures):

```python
from nirai.seeder import Seeder
from nirai.stack import StackCaller

seeder = Seeder()
seeder.add_reads(names, signals)                  # the bank: all reads you have (raw signal arrays)
caller = StackCaller()
name, signal = names[0], signals[0]               # the read to call (the backbone)
found = seeder.partners(name, signal, min_score=0.5)       # [(partner name, score, span start, span end, slope, intercept)]
partners = [(signals[names.index(n)], lo, hi, sl, ic) for n, sc, lo, hi, sl, ic in found]
bases, info = caller.call_read(signal, partners)  # info = dict(windows=..., mean_partners=...)
```

**Reusing triage's overlap pass (no second search).** `Seeder.add_reads_chains(names, signals)` does the same search and chaining as `add_reads` but keeps each pair's slope and intercept. Triage uses the pairs with S >= 1.0; Stack gets its partners from the same list with `partners_from_chains(chains, name, min_score=1.0)` (forward pairs plus reversed pairs). On 2,997 reads (4 cores) the overlap pass costs 0.11 s/read and a separate `partners()` search 0.54 s/read on top; on 60 Klebsiella reads (6x pathogen in a 20x relative) identity was 84.78% (S >= 0.5) and 84.53% (S >= 1.0) against 84.91% with the separate search. 60 reads, one mix, one run: see `results/nirai_stack_speed_and_reuse.md` in nirai-dev. Not yet checked: that the S >= 1.0 list is identical to `add_reads` output on a large bank (the unit test checks a small case).

`call_read` cuts the read into windows of 1,200 samples (about 100 bases) every 900 samples (`stride=900`). For each window it takes the first 3 partners (best seeder score first) whose span covers the window, aligns them with DTW on 4 threads, calls all windows in batches, and keeps the middle 900 samples of each call. `stride=600, max_align=8` gives the earlier setting (same output, 2.1 times slower). Windows 900 against 600 apart, only 3 partners aligned: 0.62 s against 1.31 s per 98k-sample read on 4 cores (60 Klebsiella reads, one mix), identity 84.07% against 84.89%. Windows with no partner are called from the backbone alone. The weights are `stack_read_v1.pt`. Calls are in the backbone read's direction (same strand partners only, as the seeder finds).

**One window** (the 80-base model, `stack_v1.pt`):

```python
from nirai.stack import StackCaller, start_from_chain
caller = StackCaller()
# sb0, sb1: a window of about 1,000 samples inside the backbone
# partners: [(raw signal of a partner read, coarse start sample of the window in that read), ...]
bases, info = caller.call(backbone, sb0, sb1, partners, max_partners=3)   # info = dict(costs=[...], used=int)
```

Notes:
- With no usable partner you get a single-read call (`info["used"] == 0`).
- The seeder bank holds all reads in memory (about 1.5 million windows for 46,000 reads); depth matters, see the limits.
- Speed (rough, 4 CPU cores, not a benchmark): the test runs scored two models per read and took about 20 reads per minute on the 1.1 kb-average melb2 reads and about 5 per minute on KPC2, where reads are longer and nearly every window has 3 partners. Speed work since: see the call_read note below (0.62 s per 98k-sample read on 4 cores).

### What was measured

Seeder v4 supplied the partners and the rough starts. Nothing from the reference was used at test time.

**Windows of 80 bases** (accuracy = 1 - edit distance / 80, 4 reads, windows where the seeder found at least 3 partners):

| Test | single-read model | Stack, cost hidden | Stack, cost input | Stack, 3 lowest-cost partners |
|---|---|---|---|---|
| V. parahaemolyticus, 322 windows (held-out region, thin ~10x stream) | 83.8% | 84.1% | 86.5% | 87.0% |
| K. pneumoniae, 759 windows (44x, organism never seen in training) | 80.0% | 79.5% | 83.0% | 84.3% |

**Whole reads** (windows of about 100 bases tiled with half overlap, central half of each call kept; pooled accuracy = 1 - total edit distance / total length against the reference stretch; Dorado fast, same stretches, for scale):

| Test | single-read model | Stack | Dorado fast |
|---|---|---|---|
| V. parahaemolyticus, 200 held-out reads, 1.07 Mb | 82.9% | 87.9% | 92.9% |
| K. pneumoniae, 150 reads, 2.42 Mb (44x, new genome for the models) | 79.2% | 86.2% | 91.0% |

Stack has 29% and 34% fewer errors than the single-read model in the same pipeline, and it is still about 5 points below Dorado fast. Do not read this as a replacement for a basecaller. The claim is the relative gain from sharing signal across reads.

### Limits

- Accuracy is far from a normal basecaller (Dorado hac is about 97-98%).
- Trained on one bacterial genome. The single-read comparison model uses the same data, steps and pipeline.
- Depth matters: at 44x, 98% of windows had all 3 partners; in the thin 10x stream only 65%, and in windows without partners Stack is a single-read caller.
- One run per genome, no repeated seeds. No speed or energy measurement yet (DTW and the seeder bank search dominate the cost).
- The whole-read result was produced by the research script; the package's `call_read` was checked against it on 40 reads (87.77% in both, same partners) and `Seeder.partners` against the research seeder search on 15 reads (identical partners, slopes and spans).

## Research goals

### A bigger role for the seeder

Seeder overlaps already help after basecalling. Identity per read on *K. pneumoniae* (44x, D=10, 15,458 reads):

| | no correction | seeder overlaps (same strand, found in raw signal) | minimap2 overlaps (both strands, found in called letters) |
|---|---|---|---|
| fast | 90.95% | 95.37% | 97.34% |
| hac | 97.32% | 99.18% | 99.71% |

For hac, the seeder's overlaps alone remove about 70% of the errors, and minimap2's about 90%. minimap2 does better because it sees both strands and works on finished letters. The seeder sees one strand and finds about half of the true overlaps, but it does so before any basecalling. The question is **how much can be learned from raw-signal overlaps before basecalling?** These are ideas, not results:

1. **Both strands from signal.** The two strands of one piece of DNA give different signals, so this needs new training on reads from both strands with known positions. If it works, one search could serve both triage and merge, and triage would see the full depth instead of about half. It may fail. The present seeder weights stay as they are.
2. **Choose the basecalling model per read.** The seeder knows the depth before basecalling, so well-covered reads could get a cheaper model plus merge, and reads with few partners a better one.
3. **Correct reads during the run,** with the overlaps triage has already found.

### The seeder on a GPU

**Why.** Dorado runs on GPUs, but Nirai's own steps run on the CPU. Every time and energy saving reported here is for a CPU. By our estimate from published GPU speeds, hac on a small GPU is so fast that today's CPU triage would cost more than it saves.

**What has to move.** Per read, the seeder's network takes about 28 ms and its search index about 24 ms on 4 cores. The network is the easy part. The index (HNSW in FAISS) has no GPU version and grows with every read.

**Plan.**
1. Test an IVF index, which FAISS supports on GPUs and which can take new reads. On the CPU, with 10,000 *K. pneumoniae* reads, it gave the same decision as HNSW for 98.5% of reads. Its groups must be fixed once from the training species and never refitted to a run or organism.
2. Move the network and the index to the GPU, then measure time and energy next to Dorado on the same GPU.
3. **Pass mark:** the full 44x *K. pneumoniae* stream (31,422 reads) in under about 3 minutes and 12 kJ on a T4-class GPU, against about 26 minutes and 138 kJ on 4 CPU cores (both CPU figures scaled from another run). Above that, running hac on every read is cheaper.

## Layout

`nirai/` package (`seeder.py`, `triage.py`, `gate.py`, `gate_cnn.py`, `stack.py`, `merge.py`, `pipeline.py`, `cli.py`), `nirai/data/` frozen weights, `tests/`.

## Licence

Apache-2.0, see `LICENSE`.
