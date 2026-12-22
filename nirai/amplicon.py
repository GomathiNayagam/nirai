"""Amplicon mode (`nirai triage --amplicon`, `nirai watch --amplicon`): triage for samples where nearly all reads come from a few short, identical-start fragments (16S, ITS, other amplicons).

Why a separate rule: genomic triage builds overlap chains between a read and earlier reads. In an amplicon library thousands of reads carry the same sequence, the chunk grids of the reads line up
(every read starts at the same primer), and the chain rule saturates: it found only about a quarter as many skippable reads as this rule did. Here the depth of a read is simply how many
near-identical chunks the bank already holds.

    depth(read) = median over its 2000-sample chunks of the number of earlier CHOSEN reads' chunks with cosine similarity >= `sim` (among the nearest `k`)
    skip the read when depth >= D;  otherwise basecall it and add its chunks to the bank (the bank holds chosen reads only)

For every skipped read the nearest chosen reads (most matching chunks first) are reported, so abundance can be corrected after basecalling: skipped reads are counted as the species of
their neighbours (see `correct_abundance`). Tested on one ZymoBIOMICS D6305 16S run (30,000 reads, one replicate): D=5, sim 0.8 skips 73% of reads and puts the abundance within 3.3 points
(sum of absolute differences over 8 species) of the all-reads result; D=10 skips 62% (2.3 points); the all-reads result itself is 28.8 points from the certificate (PCR/primer bias, not fixed here).
It does NOT work on genomic data (about 6% saved at best): use the default mode there. Reads of one call do not see each other.
"""
import collections
import numpy as np


class AmpliconTriage:
    def __init__(self, D=10, sim=0.8, k=64, hnsw_ef=128, min_bases=0, weights=None, threads=None, n_partners=5):
        from .seeder import Seeder, SAMPLES_PER_BASE
        self.sd = Seeder(weights, threads=threads, hnsw_ef=0); self.sd._faiss = None     # only the encoder is used; the bank below holds chosen reads only
        self.D, self.sim, self.k, self.min_bases, self.n_partners, self.spb = D, sim, k, min_bases, n_partners, SAMPLES_PER_BASE
        self.names = []; self.rid = []; self.n = 0; self.bank = []; self.qlen = {}; self.chosen = {}
        try:
            import faiss
            if hnsw_ef: self._ix = faiss.IndexHNSWFlat(64, 16, faiss.METRIC_INNER_PRODUCT); self._ix.hnsw.efConstruction = 100; self._ix.hnsw.efSearch = hnsw_ef
            else: self._ix = faiss.IndexFlatIP(64)      # exact
        except Exception: self._ix = None

    def _search(self, E):
        if self._ix is not None: return self._ix.search(E, self.k)
        import torch
        B = torch.from_numpy(np.concatenate(self.bank)); s, i = (torch.from_numpy(E) @ B.T).topk(min(self.k, len(B)), dim=1); return s.numpy(), i.numpy()

    def push(self, names, signals):
        """-> list of (name, chosen, depth, [neighbour read names]) in the order given; neighbours only for skipped reads"""
        emb = []
        for nm, sg in zip(names, signals):
            self.qlen[nm] = int(len(sg) / self.spb); emb.append(self.sd._embed(sg)[0])
        cat = [j for j, E in enumerate(emb) if len(E)]; res = {}
        if self.n and cat:
            Dd, Ii = self._search(np.ascontiguousarray(np.concatenate([emb[j] for j in cat]), np.float32)); off = np.r_[0, np.cumsum([len(emb[j]) for j in cat])]; rid = np.array(self.rid)
            for a, j in enumerate(cat):
                d, ii = Dd[off[a]:off[a + 1]], Ii[off[a]:off[a + 1]]; m = (d >= self.sim) & (ii >= 0); depth = float(np.median(m.sum(1)))
                res[j] = (depth, [self.names[r] for r, _ in collections.Counter(rid[ii[m]]).most_common(self.n_partners)] if depth >= self.D else [])
        out = []
        for j, nm in enumerate(names):
            short = self.min_bases and self.qlen[nm] < self.min_bases
            depth, nb = res.get(j, (0.0, []))
            keep = bool(short or depth < self.D); out.append((nm, keep, depth, [] if keep else nb))
        for (nm, keep, _, _), E in zip(out, emb):
            self.chosen[nm] = keep
            if keep and len(E):
                self.names.append(nm); self.rid += [len(self.names) - 1] * len(E); self.n += len(E)
                if self._ix is not None: self._ix.add(E)
                else: self.bank.append(E)
        return out


def correct_abundance(decisions, labels):
    """Abundance after basecalling the chosen reads. decisions: {read: (chosen, [neighbour reads])}; labels: {chosen read: group, e.g. species from your own classifier}.
    Every skipped read is counted as the majority group of its labelled neighbours (not counted if it has none). Returns (counts of kept reads only, counts corrected for skipped reads)."""
    kept = collections.Counter(labels[r] for r, (c, _) in decisions.items() if c and r in labels); corr = collections.Counter(kept)
    for r, (c, nb) in decisions.items():
        if c: continue
        v = collections.Counter(labels[n] for n in nb if n in labels)
        if v: corr[v.most_common(1)[0][0]] += 1
    return kept, corr
