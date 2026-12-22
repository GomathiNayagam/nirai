"""Live mode: watch a folder that MinKNOW (or any writer) fills with POD5 files, and write one decision per read as files finish.

A file counts as finished when its size has not changed for `settle` seconds and it opens. Files are handled in the order they appeared.
Each decision is appended to the output TSV as soon as its file is done (columns: read_id, decision, file, seconds from file finished to decision, reason).
Pipeline per file:  gate (CNN, optional)  ->  triage (genomic chains, or `amplicon=True`)  ->  Stack on a few skipped reads (optional).
Decisions use only earlier reads. Nothing is sent back to the sequencer: this does not eject reads. `telemetry` = path of a JSON-lines file with one record per finished file (stage times, counts)."""
import os, time, glob, json
import numpy as np


def watch(folder, out, D=5, tau=0.25, window=1000, min_bases=1000, min_score=1.0, batch=400, settle=2.0, poll=1.0, idle_exit=None, log=lambda m: print(m, flush=True), seeder=None,
          amplicon=False, sim=0.8, chosen_only=False, gate=None, stack=0, stack_out=None, telemetry=None, max_reads=None):
    import pod5 as p5
    from .triage import StreamTriage
    if amplicon:
        from .amplicon import AmpliconTriage
        at = AmpliconTriage(D=D, sim=sim, min_bases=0, hnsw_ef=128); sd = None
    else:
        from .seeder import Seeder, recs_from_chains, partners_from_chains
        sd = seeder or Seeder(min_score=min_score); st = StreamTriage(D, tau, window, min_bases)
    caller = None
    if stack and not amplicon:
        from .stack import StackCaller
        caller = StackCaller(); store = {}; chains_all = {}; fa = open(stack_out or (out + ".stack.fa"), "a")
    done = set(); seen_size = {}; n_reads = n_keep = n_gate = n_stack = 0; last_new = time.time(); tele = open(telemetry, "a") if telemetry else None
    with open(out, "a") as o:
        if o.tell() == 0: o.write("read_id\tdecision\tfile\tlatency_s\treason\n"); o.flush()
        while True:
            files = sorted(glob.glob(os.path.join(folder, "*.pod5")), key=lambda f: (os.path.getmtime(f), f)); ready = None
            for f in files:
                if f in done: continue
                size = os.path.getsize(f); first = seen_size.get(f)
                if first is None or first[0] != size: seen_size[f] = (size, time.time()); break   # still growing (or just seen): handle files in order, so wait
                if time.time() - first[1] >= settle: ready = f
                break
            if ready is None or (max_reads and n_reads >= max_reads):
                if (max_reads and n_reads >= max_reads) or (idle_exit is not None and time.time() - last_new > idle_exit): break
                time.sleep(poll); continue
            t_ready = seen_size[ready][1] + settle
            try:
                names, sigs, wins = [], [], []
                with p5.Reader(ready) as rd:
                    for rec in rd.reads(): names.append(str(rec.read_id)); sigs.append(rec.signal); wins.append(rec.signal[:5000].astype(np.float32) * rec.calibration.scale if gate else None)
            except Exception as e:      # not readable yet (still being finalised): try again later
                seen_size[ready] = (-1, time.time()); log(f"{ready}: not readable yet ({e})"); time.sleep(poll); continue
            T = dict(gate=0.0, seed=0.0, triage=0.0, stack=0.0); t0 = time.time()
            gd = gate.push(names, wins) if gate else {}; T["gate"] = time.time() - t0
            elig = [gd.get(n, "basecall") != "skip" for n in names]; res = []; why = {}
            if amplicon:
                t1 = time.time(); idx = [i for i, e in enumerate(elig) if e]; r = {n: (c, d, nb) for n, c, d, nb in at.push([names[i] for i in idx], [sigs[i] for i in idx])}
                for n, e in zip(names, elig):
                    if not e: res.append((n, False)); why[n] = "gate"
                    else: c, d, nb = r[n]; res.append((n, c)); why[n] = "" if c else "redundant:" + ",".join(nb)
                T["triage"] = time.time() - t1
            else:
                for k in range(0, len(names), batch):
                    nm, sg, el = names[k:k + batch], sigs[k:k + batch], elig[k:k + batch]; got = []; t1 = time.time()
                    def decide(recs):
                        if not got: got.extend(st.push(nm, sd.qlen, recs, el))
                        return [c for _, c in got]
                    if caller:
                        for n, s in zip(nm, sg): store[n] = s
                        ch = sd.add_reads_chains(nm, sg, index=decide if chosen_only else None); chains_all.update(ch); recs = recs_from_chains(ch, sd.nsamples)
                    else: recs = sd.add_reads(nm, sg, index=decide if chosen_only else None)
                    T["seed"] += time.time() - t1; t2 = time.time(); decide(recs); T["triage"] += time.time() - t2; res += got
                for (n, c), e in zip(res, elig): why[n] = "" if c else ("gate" if not e else "redundant")
            now = time.time(); ns = 0
            for r_, c in res: o.write(f"{r_}\t{'basecall' if c else 'back_burner'}\t{os.path.basename(ready)}\t{now - t_ready:.1f}\t{why.get(r_, '')}\n")
            if caller:                              # Stack on the first `stack` skipped reads of this file that have partners
                t3 = time.time()
                for r_, c in res:
                    if c or ns >= stack or why.get(r_) == "gate": continue
                    pt = [(store[p], lo, hi, sl, ic) for p, sc, lo, hi, sl, ic in partners_from_chains(chains_all, r_, 1.0) if p in store]
                    if not pt: continue
                    seq, info = caller.call_read(store[r_], pt); fa.write(f">{r_} partners={info['mean_partners']:.2f}\n{seq}\n"); fa.flush(); ns += 1
                T["stack"] = time.time() - t3; n_stack += ns
            o.flush(); done.add(ready); last_new = time.time(); n_reads += len(res); kept = sum(c for _, c in res); n_keep += kept; ng = sum(not e for e in elig); n_gate += ng
            log(f"{os.path.basename(ready)}: {len(res)} reads, {kept} to basecall, {ng} gate-skipped, decided {now - t_ready:.1f} s after the file was finished (total {n_reads} reads, {n_keep} to basecall)")
            if tele:
                ln = sum(len(s) for s in sigs); lk = sum(len(s) for s, (_, c) in zip(sigs, res) if c)
                tele.write(json.dumps(dict(t=time.time(), file=os.path.basename(ready), reads=len(res), basecall=kept, gate_skip=ng, redundant=len(res) - kept - ng, samples=ln, samples_basecall=lk, latency=now - t_ready, stack_reads=ns,
                                           total_reads=n_reads, total_basecall=n_keep, total_gate=n_gate, total_stack=n_stack, **{"s_" + k: round(v, 3) for k, v in T.items()})) + "\n"); tele.flush()
    return n_reads, n_keep
