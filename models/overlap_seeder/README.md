# Overlap seeder weights

Research weights, not a packaged tool. Each file is a 333k-parameter 1D CNN (class `Enc` in `scripts/overlap_train.py`) that maps a 2000-sample signal chunk (~160 bases) to a 64-d unit vector.

## Frozen prototype: `overlap_enc_v4.pt` (frozen 2 Dec 2026)
- sha256 `9ae424098684cf5245c192ec72d5637709af514c13c9b8d070e136f4ce7b9881`
- Recipe: v2 -> v3 (fine-tune on melb2 + HG002 human reads) -> v4 (wider stretch augmentation 0.65-1.6, 6000 steps; `scripts/overlap_train_v4.py`).
- Training data: melb2 (*V. parahaemolyticus*, last 25% of chromosome_1 held out) + HG002 PromethION run 20230428 on chr15-19, 21, 22. chr20 never used. Never saw yeast, *K. pneumoniae* or any other organism.
- Why v4 and not v5: v5 (trained from scratch on bacteria + human + yeast) was not better on any test, including yeast (`results/nirai_seeder_mix_simcut.txt`, `results/nirai_overlap_seeder_v5.txt`).
- Search settings used in all v4 tests: HNSW (M=32, efC 80, efS 64), K=10, top 5 stored, crowd filter (gap > 0.08), slope-consistent chain of >= V chunk matches, stride 500 samples. The similarity cutoff for a stored match is a run-time setting: 0.85 was too strict for new organisms; 0.70 recovers recall (KPC2 2 kb+ 66% -> 96%) but lowers precision on human (repeats). See `results/nirai_seeder_mix_simcut.txt`, `results/nirai_seeder_hg002_slope.txt`, `results/nirai_seeder_hg002_chain_score.txt`.
- Known limit: on human chr20 precision at scale is 70-80% at best (repeats); open problem.

## Older versions
- `overlap_enc.pt` v1 (3000 steps, no augmentation); `overlap_enc_v2.pt` v2 (stretch/noise augmentation, melb2 only).
- `overlap_enc_cv{0..3}.pt`: v2 settings with quarter q of EVERY chromosome held out (cross-fitting for the triage payoff test).

Status: research prototype. Results are in `results/nirai_overlap_seeder_*.txt`, `results/nirai_seeder_*.txt` and `results/nirai_triage_seeder_*.txt`.
