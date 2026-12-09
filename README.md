# Nirai

Nirai decides, from raw nanopore signal alone, which reads are worth basecalling. It never looks at basecalls or a reference, and it does not need to know the organism.

- **Triage (redundancy):** once a region of the sample is already covered to the depth you want, further reads of it are put on the back burner. A small neural network (the *seeder*) finds overlaps between reads directly from the signal, and a causal rule uses only earlier reads to decide each new one.
- **Gate (quality):** predicts from the first 0.4 to 1 s of a read whether it will be a low-quality read, so it need not be basecalled.
- **Stack (joint calling, research prototype, library only):** calls the bases of one stretch of DNA from the signals of several overlapping reads at once. The seeder finds the partner reads, DTW lines their signals up, and a small network reads them together and uses each partner's DTW cost to decide how far to trust it. See *Stack* below.

Scope: ONT R10.4.1 (5 kHz, 400 bases/s) and newer, recorded POD5 files. Status: research prototype. Nirai writes decisions to a table; it does not eject reads from the pore (no Read Until).

## Install

```
git clone https://github.com/GomathiNayagam/nirai && cd nirai
pip install .                 # gate and PAF triage: numpy pandas scikit-learn pod5 joblib
pip install ".[seeder]"       # + torch: signal-based triage (recommended)
pip install ".[fast]"         # + faiss-cpu: faster search for large runs
pytest -q                     # optional: run the tests (pip install ".[dev]")
```

The frozen model weights (seeder 1.3 MB, gate CNN 160 KB, Stack 2.5 MB) ship inside the package.

## Use

Triage from POD5 files, listed in arrival order:

```
nirai triage --pod5 run/pod5/*.pod5 -D 5 -o decisions.tsv
```

`decisions.tsv` has one line per read: `basecall` or `back_burner`. Basecall the first group now and the second only if you need more depth later.

- `-D` is the wanted same-strand depth per position. The rule counts overlaps on the same strand only, so `-D 5` gives roughly 10x total. Use 5 by default and 10 when you need more depth for variant calling.
- Reads shorter than about 1 kb are always basecalled (they cost little and carry little overlap information). `--min-bases 0` turns this off.
- `--min-score` (default 1.0) is the seeder's pair score needed to call an overlap. Lower values find more overlaps with lower precision.
- `--batch` (default 400): reads of one batch do not see each other, as in a live run.

Gate (scalar-feature model; train it on pass and fail folders of a run with known labels):

```
nirai train-gate --pass-dir run/pod5_pass --fail-dir run/pod5_fail -o gate.joblib
nirai gate --model gate.joblib run/pod5/*.pod5 --keep 0.98 --anchor median -o gate.tsv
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

Defaults: the conv layers run once per read (`run_once=True`, windows every 480 samples, score scaled by 480/500 so the threshold keeps its meaning), exact search done once per block of reads. `Seeder(run_once=False)` gives the original per-window setting; `Seeder(hnsw_ef=256)` turns on approximate (HNSW) search, which is much faster on large banks (about 99.8% of the useful neighbours found) but uses more memory (8 GB at 271 Mb of signal).

The gate CNN is available as `nirai.gate_cnn.load_cnn_gate("nirai/data/gate_cnn_1.0s.pt")`.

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

## Limits

- The seeder finds roughly half of the true overlaps and reports them shorter than they are, so Nirai under-estimates depth and skips less than a perfect overlap finder would (about 20% of what it could in one test). Errors are on the safe side: it keeps extra reads, it does not lose coverage.
- Yeast: precision is good but recall of long overlaps is low (29%), so savings will be small there. Human repeats produce false overlaps (precision 72% on chr20).
- Short reads (under about 1 kb) are not triaged. Samples with very low depth gain little; Nirai helps when a run would otherwise reach well above the depth you need.
- The gate transfers weakly to a new run and organism; use the per-run threshold (`--keep`) and check the share of reads it flags.
- Everything runs on recorded POD5 files; there is no live integration with the sequencer.

## Stack (joint calling of overlapping reads; research prototype)

Idea: when several reads cover the same stretch, call it from all of their signals together instead of one read at a time. Stack is a library module (`nirai.stack`), not part of the command line, and it calls windows of about 80 bases, not whole reads.

```python
from nirai.stack import StackCaller, start_from_chain
caller = StackCaller()
# backbone: raw signal of one read; sb0, sb1: a window of about 1,000 samples in it;
# partners: (raw signal, coarse start sample of the window in that partner), e.g. from seeder matches via start_from_chain
bases, info = caller.call(backbone, sb0, sb1, [(partner_signal, start), ...])
```

Steps: banded DTW (a small C function, compiled on first use; a slow pure-Python version is the fallback) aligns each partner to the window and gives its DTW cost; the up to 3 partners with the lowest cost go, with the backbone, into a 620k-parameter network that also receives each partner's cost. Needs `pip install ".[seeder]"`.

What was measured (accuracy = 1 - edit distance / 80 against the reference, 4 reads, on windows where the seeder found at least 3 partners; seeder v4 supplies the partners and coarse starts, nothing from the reference is used at test time):

| Test | single-read model | Stack, cost hidden | Stack, cost input | Stack, 3 lowest-cost partners |
|---|---|---|---|---|
| V. parahaemolyticus, 322 windows (held-out region, thin ~10x stream) | 83.8% | 84.1% | 86.5% | 87.0% |
| K. pneumoniae, 759 windows (44x, organism never seen in training) | 80.0% | 79.5% | 83.0% | 84.3% |

With perfect alignment the gain is larger (88-90% with 4 reads). Limits: trained on one bacterial genome; windows of 80 bases, accuracy per window not per read; the seeder found at least 3 partners for only 21% of windows in the thin 10x stream and 76% at 44x, so depth matters; the single-read comparison model is trained on the same genome; no speed or energy measurement; no basecalls for whole reads yet.

## Layout

`nirai/` package (`seeder.py`, `triage.py`, `gate.py`, `gate_cnn.py`, `stack.py`, `cli.py`), `nirai/data/` frozen weights, `tests/`.

## Licence

Apache-2.0, see `LICENSE`.
