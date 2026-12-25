import argparse, sys
import numpy as np


def main(argv=None):
    ap = argparse.ArgumentParser(prog="nirai", description="Pre-basecalling triage for nanopore signal (R10.4.1+)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train-gate", help="train the pass/fail gate from pass and fail POD5 folders")
    t.add_argument("--pass-dir", nargs="+", required=True); t.add_argument("--fail-dir", nargs="+", required=True)
    t.add_argument("--prefix", default="0.4s", choices=["0.4s", "0.8s", "2s", "4s"]); t.add_argument("--pass-recall", type=float, default=0.95)
    t.add_argument("--max-reads", type=int, default=None, help="per POD5 file, for quick tests"); t.add_argument("-o", "--out", required=True)
    g = sub.add_parser("gate", help="score POD5 files: basecall or skip each read")
    g.add_argument("--model"); g.add_argument("pod5", nargs="+"); g.add_argument("-o", "--out", required=True)
    g.add_argument("--threshold", type=float, default=None, help="fixed score threshold (default: the one saved with the model)")
    g.add_argument("--keep", type=float, default=None, help="label-free per-run threshold: keep this fraction of reads (e.g. 0.98). Overrides --threshold")
    g.add_argument("--warmup", type=int, default=300, help="with --keep: reads scored before the first decision (decisions then released)")
    g.add_argument("--no-rolling", action="store_true", help="with --keep: do not update the threshold along the run")
    g.add_argument("--anchor", choices=["quantile", "median"], default="median", help="with --keep: 'median' (default) cuts at the recent median minus a fixed offset, so it still catches fails when quality really degrades; 'quantile' cuts at the (1-keep) quantile of recent scores")
    g.add_argument("--cnn", action="store_true", help="use the built-in 1.0 s CNN gate instead of --model; label-free median-anchored threshold, --keep default 0.98. Native-barcode R10.4.1 runs only"); g.add_argument("--cnn-weights", default=None, help="with --cnn: path to other CNN gate weights")
    g.add_argument("--kit", choices=["native", "rapid", "ligation"], default="native", help="with --cnn")
    g.add_argument("--offset-warmup", type=int, default=3000, help="with --anchor median: reads used to learn the offset")
    ab = sub.add_parser("abundance", help="amplicon mode: correct group counts for skipped reads, from `nirai triage --amplicon` decisions and a labels file for the basecalled reads")
    ab.add_argument("--decisions", required=True); ab.add_argument("--labels", required=True, help="TSV read_id<TAB>group (species, OTU...) for the reads that were basecalled")
    w = sub.add_parser("watch", help="live mode: watch a folder for finished POD5 files and write a decision for every read (does not eject reads)")
    w.add_argument("folder"); w.add_argument("-o", "--out", required=True); w.add_argument("-D", type=int, default=None); w.add_argument("--tau", type=float, default=0.25)
    w.add_argument("--min-score", type=float, default=1.0); w.add_argument("--min-bases", type=int, default=1000); w.add_argument("--window", type=int, default=1000)
    w.add_argument("--settle", type=float, default=2.0, help="seconds a file must stay unchanged before it counts as finished"); w.add_argument("--poll", type=float, default=1.0)
    w.add_argument("--idle-exit", type=float, default=None, help="stop after this many seconds without a new file (default: run until stopped)")
    w.add_argument("--amplicon", action="store_true", help="amplicon library (16S, ITS...): density rule instead of overlap chains; -D then defaults to 10"); w.add_argument("--sim", type=float, default=0.8, help="with --amplicon: chunk similarity counted as the same sequence")
    w.add_argument("--index-chosen-only", action="store_true", help="only reads chosen for basecalling join the search bank (smaller, faster; keeps more reads)"); w.add_argument("--exact", action="store_true", help="exact search instead of HNSW")
    w.add_argument("--gate", action="store_true", help="CNN gate in front of triage (native-barcode R10.4.1)"); w.add_argument("--kit", choices=["native", "rapid", "ligation"], default="native")
    w.add_argument("--stack", type=int, default=0, help="call up to this many skipped reads per file with Nirai Stack (research prototype; slow)"); w.add_argument("--telemetry", help="JSON-lines file, one record per finished file")
    w.add_argument("--max-reads", type=int, default=None, help="stop after this many reads")
    r = sub.add_parser("triage", help="redundancy triage: from POD5 signal with the built-in seeder (--pod5), or from an online Rawsamble/RawHash2 PAF (--paf); reads in arrival order")
    r.add_argument("--pod5", nargs="+", help="POD5 files in arrival order; overlaps come from the learned seeder (needs torch). Uses the validated setting: pair score >= --min-score, no length correction")
    r.add_argument("--min-score", type=float, default=1.0, help="with --pod5: seeder pair score needed to report an overlap")
    r.add_argument("--batch", type=int, default=400, help="with --pod5: reads per search batch (reads of one batch do not see each other)")
    r.add_argument("--paf"); r.add_argument("-D", type=int, default=None, help="wanted same-strand depth (default 5; 10 with --amplicon). Use 10 when the reads go to variant calling or assembly")
    r.add_argument("--amplicon", action="store_true", help="amplicon library (16S, ITS...): skip reads whose sequence the bank already holds -D times; writes the nearest chosen reads of every skipped read (for `nirai abundance`). Not for genomic data")
    r.add_argument("--sim", type=float, default=0.8, help="with --amplicon: chunk similarity counted as the same sequence")
    r.add_argument("--index-chosen-only", action="store_true", help="only reads chosen for basecalling join the search bank: about 20% faster front end and a smaller bank, but more reads are kept (51% -> 57% of bases at D=5 on 44x)"); r.add_argument("--exact", action="store_true", help="exact search instead of HNSW (slower, same decisions for 99.8% of reads)"); r.add_argument("--tau", type=float, default=0.25)
    r.add_argument("--window", type=int, default=1000)
    r.add_argument("--min-bases", type=int, default=1000, help="reads shorter than this are always basecalled and not triaged (0 = off)")
    r.add_argument("--groups", help="TSV read_id<TAB>group (e.g. barcode): depth is counted within each group separately")
    r.add_argument("--short-reads", choices=["basecall", "drop"], default="basecall", help="what to do with reads under --min-bases: basecall them (default) or drop them (whole-genome sequencing only)")
    r.add_argument("--length-correct", choices=["auto", "on", "off"], default="auto", help="divide estimated depth by the overlap recall for the read length (auto: on when D>=5)"); r.add_argument("--gate", help="decisions.tsv from `nirai gate`; reads marked skip are not eligible")
    r.add_argument("--overlaps", help="with --pod5: also write the overlaps found, for `nirai merge` (no second search needed)")
    r.add_argument("-o", "--out", required=True)
    m_ = sub.add_parser("merge", help="improve base calls (Dorado fast or hac) with the calls of overlapping reads from both strands")
    m_.add_argument("--overlaps", help="overlaps file of `nirai triage --overlaps`; needed only for --strands same and --earlier-only"); m_.add_argument("--calls", required=True, help="Dorado BAM/SAM (best with --emit-moves; needs pysam) or FASTQ(.gz) of the basecalled reads"); m_.add_argument("-o", "--out", required=True, help="merged reads, FASTA")
    m_.add_argument("--max-partners", type=int, default=8, help="partners voting per position"); m_.add_argument("--min-score", type=float, default=1.0, help="seeder pair score needed for a partner")
    m_.add_argument("--earlier-only", action="store_true", help="use only partners that arrived before the read, as in a live run (default: all basecalled partners)"); m_.add_argument("--threads", type=int, default=4)
    m_.add_argument("--strands", choices=["both", "same"], default="both", help="both (default): partners from both strands, found by comparing the called letters with minimap2; same: the seeder's same-strand overlaps (faster, less accurate)"); m_.add_argument("--minimap2", default="minimap2", help="path of the minimap2 program")
    n_ = sub.add_parser("run", help="everything in one command: gate -> triage -> Dorado on the kept reads -> merge")
    n_.add_argument("pod5", nargs="+", help="POD5 files or folders (sorted by the time of their first read)"); n_.add_argument("-o", "--out", required=True, help="new output folder"); n_.add_argument("-D", type=int, default=5, help="wanted same-strand depth; use 10 for variant calling or assembly")
    n_.add_argument("--dorado", default="dorado", help="path of the Dorado program"); n_.add_argument("--model", default="fast", help="Dorado model name or folder: fast, hac, sup, or a path"); n_.add_argument("--device", default="auto", help="passed to Dorado: auto, cpu, cuda:0 ..."); n_.add_argument("--batchsize", type=int, default=0, help="passed to Dorado (0 = Dorado decides)")
    n_.add_argument("--gate", choices=["auto", "on", "off"], default="auto", help="CNN quality gate; auto = only for native-barcode kits, where it was validated"); n_.add_argument("--no-merge", action="store_true"); n_.add_argument("--max-partners", type=int, default=8)
    n_.add_argument("--index-chosen-only", action="store_true"); n_.add_argument("--threads", type=int, default=4, help="threads for the seeder and merge (Dorado uses its own setting)")
    a = ap.parse_args(argv)
    if getattr(a, "overlaps", None) and a.cmd == "triage" and (a.amplicon or not a.pod5): ap.error("--overlaps works with --pod5 and without --amplicon")
    if a.cmd == "train-gate":
        from .gate import train, save_model
        m = train(a.pass_dir, a.fail_dir, a.prefix, a.pass_recall, a.max_reads); save_model(m, a.out); c = m["cv"]
        print(f"trained on {c['n_pass']} pass / {c['n_fail']} fail reads from {c['n_files']} files; grouped-CV AUC {c['auc']:.3f}; "
              f"at the saved threshold {c['pass_kept']*100:.0f}% of pass kept, {c['fail_rejected']*100:.0f}% of fail rejected")
    elif a.cmd == "gate":
        from .gate import load_model, score_pod5
        if a.cnn:
            import pod5 as p5
            from .gate_cnn import LiveGate
            lg = LiveGate(a.cnn_weights, a.kit, a.keep or 0.98); cnt = [0, 0]
            with open(a.out, "w") as o:
                o.write("read_id\tscore\tdecision\n")
                for f in a.pod5:
                    with p5.Reader(f) as rd:
                        names, wins = [], []
                        def flush():
                            d = lg.push(names, wins)
                            for x in names: o.write(f"{x}\t{lg.scores.get(x, float('nan')):.4f}\t{d[x]}\n"); cnt[0] += 1; cnt[1] += d[x] == "skip"
                            names.clear(); wins.clear()
                        for rec in rd.reads():
                            names.append(str(rec.read_id)); wins.append(rec.signal[:5000].astype(np.float32) * rec.calibration.scale)
                            if len(names) >= 400: flush()
                        if names: flush()
            n, k = cnt; print(f"{n} reads scored, {k} marked skip ({k/max(n,1)*100:.1f}%); the first ~800 reads are warm-up and always basecalled"); return
        if not a.model: ap.error("gate needs --model or --cnn")
        m = load_model(a.model); n = k = 0
        with open(a.out, "w") as o:
            o.write("read_id\tscore\tdecision\n")
            if a.keep:
                from .gate import CalibratedGate
                cg = CalibratedGate(a.keep, a.warmup, rolling=not a.no_rolling, anchor=a.anchor, offset_warmup=a.offset_warmup); stream = (x for rid, s, _ in score_pod5(m, a.pod5, -1e9) for x in cg.push(rid, s))
                import itertools
                for rid, s, d in itertools.chain(stream, cg.flush()):
                    o.write(f"{rid}\t{s:.4f}\t{d}\n"); n += 1; k += d == "skip"
            else:
                for rid, s, d in score_pod5(m, a.pod5, a.threshold):
                    o.write(f"{rid}\t{s:.4f}\t{d}\n"); n += 1; k += d == "skip"
        print(f"{n} reads scored, {k} marked skip ({k/max(n,1)*100:.1f}%)")
    elif a.cmd == "watch":
        from .watch import watch
        from .seeder import Seeder
        D = a.D or (10 if a.amplicon else 5); lg = None
        if a.gate:
            from .gate_cnn import LiveGate
            lg = LiveGate(kit=a.kit)
        n, k = watch(a.folder, a.out, D, a.tau, a.window, a.min_bases, a.min_score, settle=a.settle, poll=a.poll, idle_exit=a.idle_exit, seeder=None if (a.amplicon or not a.exact) else Seeder(min_score=a.min_score, hnsw_ef=0),
                     amplicon=a.amplicon, sim=a.sim, chosen_only=a.index_chosen_only, gate=lg, stack=a.stack, telemetry=a.telemetry, max_reads=a.max_reads)
        print(f"stopped: {n} reads, {k} chosen for basecalling")
    elif a.cmd == "run":
        from .pipeline import run
        run(a.pod5, a.out, a.D, a.dorado, a.model, a.device, a.gate, not a.no_merge, a.max_partners, a.batchsize, a.threads, a.index_chosen_only)
    elif a.cmd == "merge":
        from .merge import merge_file
        if not a.overlaps and (a.strands == "same" or a.earlier_only): ap.error("--strands same and --earlier-only need --overlaps")
        s = merge_file(a.overlaps, a.calls, a.out, a.max_partners, a.min_score, a.earlier_only, a.threads, a.strands, a.minimap2)
        print(f"{s['reads']} reads merged ({s['strands']} strand{'s' * (s['strands'] == 'both')}), {s['with_partner']} had a partner ({s['with_partner']/max(s['reads'],1)*100:.1f}%), {s['mean_partners']:.2f} partners per base on average; {s['passed_through']} reads not in the overlap file passed through unchanged")
    elif a.cmd == "abundance":
        import collections
        from .amplicon import correct_abundance
        dec = {}
        for l in list(open(a.decisions))[1:]:
            c = l.rstrip("\n").split("\t"); dec[c[0]] = (c[1] == "basecall", [x for x in (c[2].split(",") if len(c) > 2 else []) if x])
        lab = dict(l.rstrip("\n").split("\t")[:2] for l in open(a.labels)); kept, corr = correct_abundance(dec, lab); tk, tc = sum(kept.values()), sum(corr.values())
        print("group\tkept_only_%\tcorrected_%")
        for g_ in sorted(corr, key=corr.get, reverse=True): print(f"{g_}\t{100*kept.get(g_,0)/max(tk,1):.1f}\t{100*corr[g_]/max(tc,1):.1f}")
    elif a.pod5 and a.amplicon:
        import pod5 as p5
        from .amplicon import AmpliconTriage
        at = AmpliconTriage(D=a.D or 10, sim=a.sim, min_bases=0); names, sigs = [], []; res = []
        def flush_a():
            if names: res.extend(at.push(names, sigs)); names.clear(); sigs.clear()
        for f in a.pod5:
            with p5.Reader(f) as rd:
                for rec in rd.reads():
                    names.append(str(rec.read_id)); sigs.append(rec.signal)
                    if len(names) >= a.batch: flush_a()
        flush_a()
        with open(a.out, "w") as o:
            o.write("read_id\tdecision\tnearest_chosen_reads\n")
            for n_, c, d, nb in res: o.write(f"{n_}\t{'basecall' if c else 'back_burner'}\t{','.join(nb)}\n")
        print(f"{len(res)} reads, {sum(c for _, c, _, _ in res)} chosen for basecalling ({sum(c for _, c, _, _ in res)/max(len(res),1)*100:.1f}% of reads); amplicon mode, D={a.D or 10}, sim {a.sim}")
    elif a.pod5:
        from .triage import triage, StreamTriage
        from .seeder import Seeder
        import pod5 as p5
        a.D = a.D or 5; gd = dict(l.rstrip("\n").split("\t")[::2] for l in list(open(a.gate))[1:]) if a.gate else {}
        names, sigs = [], []; sd = Seeder(min_score=a.min_score, hnsw_ef=0 if a.exact else 128); recs = {}; order = []; got = {}
        st = StreamTriage(a.D, a.tau, a.window, a.min_bases, False, a.short_reads) if a.index_chosen_only else None; chains = {}
        def add(nm, sg, index=None):
            if not a.overlaps: return sd.add_reads(nm, sg, index=index)
            from .seeder import recs_from_chains      # same search, but keeps where each overlap lies on the partner
            c = sd.add_reads_chains(nm, sg, min_score=a.min_score, index=index); chains.update(c); return recs_from_chains(c, sd.nsamples, a.min_score)
        def flush():
            if not names: return
            if st is None: recs.update(add(names, sigs))
            else:      # chosen-only bank: the decision is made right after the search, and only chosen reads are added
                nm = list(names); el = [gd.get(n, "basecall") != "skip" for n in nm]; res = []
                def decide(r_):
                    if not res: res.extend(st.push(nm, sd.qlen, r_, el))
                    return [c for _, c in res]
                recs.update(add(nm, sigs, decide)); decide(recs); got.update(res)
            names.clear(); sigs.clear()
        for f in a.pod5:
            with p5.Reader(f) as rd:
                for rec in rd.reads():
                    order.append(str(rec.read_id)); names.append(order[-1]); sigs.append(rec.signal)
                    if len(names) >= a.batch: flush()
        flush(); elig = np.array([gd.get(n, "basecall") != "skip" for n in order]) if a.gate else None
        ch = np.array([got[n] for n in order]) if st is not None else triage(order, sd.qlen, recs, a.D, a.tau, a.window, elig, a.min_bases, False, a.short_reads, None)
        with open(a.out, "w") as o:
            o.write("read_id\tdecision\n")
            for n, c in zip(order, ch): o.write(f"{n}\t{'basecall' if c else 'back_burner'}\n")
        if a.overlaps:
            from .merge import write_overlaps
            write_overlaps(a.overlaps, order, sd.nsamples, chains)
        print(f"{len(order)} reads, {int(ch.sum())} chosen for basecalling ({ch.mean()*100:.1f}% of reads)")
    else:
        if not a.paf: ap.error("triage needs --pod5 or --paf")
        a.D = a.D or 5
        from .triage import read_paf, triage
        names, qlen, recs = read_paf(a.paf); elig = None
        if a.gate:
            dec = dict(l.rstrip("\n").split("\t")[::2] for l in list(open(a.gate))[1:])
            elig = np.array([dec.get(n, "basecall") != "skip" for n in names])
        ch = triage(names, qlen, recs, a.D, a.tau, a.window, elig, a.min_bases, {'auto': None, 'on': True, 'off': False}[a.length_correct], a.short_reads, (lambda g: np.array([g.get(n, '') for n in names]))(dict(l.rstrip('\n').split('\t')[:2] for l in open(a.groups))) if a.groups else None)
        with open(a.out, "w") as o:
            o.write("read_id\tdecision\n")
            for n, c in zip(names, ch): o.write(f"{n}\t{'basecall' if c else 'back_burner'}\n")
        print(f"{len(names)} reads, {int(ch.sum())} chosen for basecalling ({ch.mean()*100:.1f}% of reads)")


if __name__ == "__main__":
    sys.exit(main())
