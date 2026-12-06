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
    g.add_argument("--model", required=True); g.add_argument("pod5", nargs="+"); g.add_argument("-o", "--out", required=True)
    g.add_argument("--threshold", type=float, default=None, help="fixed score threshold (default: the one saved with the model)")
    g.add_argument("--keep", type=float, default=None, help="label-free per-run threshold: keep this fraction of reads (e.g. 0.98). Overrides --threshold")
    g.add_argument("--warmup", type=int, default=300, help="with --keep: reads scored before the first decision (decisions then released)")
    g.add_argument("--no-rolling", action="store_true", help="with --keep: do not update the threshold along the run")
    g.add_argument("--anchor", choices=["quantile", "median"], default="quantile", help="with --keep: 'quantile' (default) cuts at the (1-keep) quantile of recent scores; 'median' cuts at the recent median minus a fixed offset, so it still catches fails when quality really degrades")
    g.add_argument("--offset-warmup", type=int, default=3000, help="with --anchor median: reads used to learn the offset")
    r = sub.add_parser("triage", help="redundancy triage: from POD5 signal with the built-in seeder (--pod5), or from an online Rawsamble/RawHash2 PAF (--paf); reads in arrival order")
    r.add_argument("--pod5", nargs="+", help="POD5 files in arrival order; overlaps come from the learned seeder (needs torch). Uses the validated setting: pair score >= --min-score, no length correction")
    r.add_argument("--min-score", type=float, default=1.0, help="with --pod5: seeder pair score needed to report an overlap")
    r.add_argument("--batch", type=int, default=400, help="with --pod5: reads per search batch (reads of one batch do not see each other)")
    r.add_argument("--paf"); r.add_argument("-D", type=int, default=5, help="wanted same-strand depth"); r.add_argument("--tau", type=float, default=0.25)
    r.add_argument("--window", type=int, default=1000)
    r.add_argument("--min-bases", type=int, default=1000, help="reads shorter than this are always basecalled and not triaged (0 = off)")
    r.add_argument("--groups", help="TSV read_id<TAB>group (e.g. barcode): depth is counted within each group separately")
    r.add_argument("--short-reads", choices=["basecall", "drop"], default="basecall", help="what to do with reads under --min-bases: basecall them (default) or drop them (whole-genome sequencing only)")
    r.add_argument("--length-correct", choices=["auto", "on", "off"], default="auto", help="divide estimated depth by the overlap recall for the read length (auto: on when D>=5)"); r.add_argument("--gate", help="decisions.tsv from `nirai gate`; reads marked skip are not eligible")
    r.add_argument("-o", "--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "train-gate":
        from .gate import train, save_model
        m = train(a.pass_dir, a.fail_dir, a.prefix, a.pass_recall, a.max_reads); save_model(m, a.out); c = m["cv"]
        print(f"trained on {c['n_pass']} pass / {c['n_fail']} fail reads from {c['n_files']} files; grouped-CV AUC {c['auc']:.3f}; "
              f"at the saved threshold {c['pass_kept']*100:.0f}% of pass kept, {c['fail_rejected']*100:.0f}% of fail rejected")
    elif a.cmd == "gate":
        from .gate import load_model, score_pod5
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
    elif a.pod5:
        from .triage import triage
        from .seeder import Seeder
        import pod5 as p5
        names, sigs = [], []; sd = Seeder(min_score=a.min_score); recs = {}
        def flush():
            if names: recs.update(sd.add_reads(names, sigs)); names.clear(); sigs.clear()
        order = []
        for f in a.pod5:
            with p5.Reader(f) as rd:
                for rec in rd.reads():
                    order.append(str(rec.read_id)); names.append(order[-1]); sigs.append(rec.signal)
                    if len(names) >= a.batch: flush()
        flush(); elig = None
        if a.gate:
            dec = dict(l.rstrip("\n").split("\t")[::2] for l in list(open(a.gate))[1:]); elig = np.array([dec.get(n, "basecall") != "skip" for n in order])
        ch = triage(order, sd.qlen, recs, a.D, a.tau, a.window, elig, a.min_bases, False, a.short_reads, None)
        with open(a.out, "w") as o:
            o.write("read_id\tdecision\n")
            for n, c in zip(order, ch): o.write(f"{n}\t{'basecall' if c else 'back_burner'}\n")
        print(f"{len(order)} reads, {int(ch.sum())} chosen for basecalling ({ch.mean()*100:.1f}% of reads)")
    else:
        if not a.paf: ap.error("triage needs --pod5 or --paf")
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
