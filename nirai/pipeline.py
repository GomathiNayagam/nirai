"""`nirai run`: the whole path on recorded POD5 files in one command: gate (optional) -> seeder + triage -> Dorado on the kept reads -> merge of overlapping calls.

Files written to the output folder: gate.tsv, decisions.tsv, overlaps.tsv, kept_ids.txt, calls.bam (or calls.fastq without pysam), merged.fasta, summary.json (counts and seconds per stage)."""
import glob, json, os, shutil, subprocess, time


def _pod5_files(paths):
    """files and folders -> list of POD5 files in arrival order (order of each file's first read in the run)"""
    import pod5
    fs = []
    for p in paths: fs += sorted(glob.glob(os.path.join(p, "**", "*.pod5"), recursive=True)) if os.path.isdir(p) else [p]
    if not fs: raise SystemExit("no POD5 files found")
    first = {}; kits = set()
    for f in fs:
        with pod5.Reader(f) as rd:
            r = next(rd.reads(), None)
            if r is None: continue
            first[f] = (r.run_info.acquisition_start_time.timestamp(), r.start_sample); kits.add((r.run_info.sequencing_kit or "").lower())
    return sorted(first, key=first.get), kits


def run(paths, out, D=5, dorado="dorado", model="fast", device="auto", gate="auto", do_merge=True, max_partners=8, batchsize=0, threads=4, chosen_only=False, dorado_args=()):
    from .cli import main
    if not (shutil.which(dorado) or os.path.isfile(dorado)): raise SystemExit(f"Dorado not found: {dorado} (give its path with --dorado)")
    os.makedirs(out, exist_ok=True); P = lambda f: os.path.join(out, f)
    if os.path.exists(P("decisions.tsv")): raise SystemExit(f"{out} already holds a run; choose another folder")
    if threads:
        import torch
        torch.set_num_threads(threads)
        try:
            import faiss
            faiss.omp_set_num_threads(threads)
        except ImportError: pass
    files, kits = _pod5_files(paths); native = bool(kits) and all("nbd" in k for k in kits); use_gate = gate == "on" or (gate == "auto" and native); S = dict(files=len(files), kits=sorted(kits), D=D, model=str(model), gate=use_gate, seconds={}); t = time.time()
    def lap(k):
        nonlocal t; S["seconds"][k] = round(time.time() - t, 1); t = time.time()
    if gate == "auto" and not native: print(f"gate off: it is validated for native-barcode kits only (kit here: {', '.join(kits) or 'unknown'}); --gate on forces it")
    if use_gate: main(["gate", "--cnn", *files, "-o", P("gate.tsv")]); lap("gate")
    main(["triage", "--pod5", *files, "-D", str(D), "-o", P("decisions.tsv"), *(["--overlaps", P("overlaps.tsv")] if do_merge else []), *(["--gate", P("gate.tsv")] if use_gate else []), *(["--index-chosen-only"] if chosen_only else [])]); lap("triage")
    dec = [l.rstrip("\n").split("\t") for l in list(open(P("decisions.tsv")))[1:]]; kept = [n for n, d in dec if d == "basecall"]; S.update(reads=len(dec), kept=len(kept))
    if use_gate: S["gate_skipped"] = sum(l.rstrip("\n").split("\t")[2] == "skip" for l in list(open(P("gate.tsv")))[1:])
    open(P("kept_ids.txt"), "w").write("\n".join(kept) + "\n")
    if kept:
        data = files[0]
        if len(files) > 1:      # Dorado takes one file or one folder
            data = P("pod5"); os.makedirs(data)
            for i, f in enumerate(files): os.symlink(os.path.abspath(f), os.path.join(data, f"{i:06d}_{os.path.basename(f)}"))
        try:
            import pysam      # noqa: F401  (BAM keeps the exact position of every base)
            calls, fmt = P("calls.bam"), ["--emit-moves"]
        except ImportError: calls, fmt = P("calls.fastq"), ["--emit-fastq"]
        cmd = [dorado, "basecaller", str(model), data, "--device", device, "--read-ids", P("kept_ids.txt"), *fmt, *(["--batchsize", str(batchsize)] if batchsize else []), *dorado_args]; print("running: " + " ".join(cmd), flush=True)
        with open(calls, "wb") as o, open(P("dorado.log"), "wb") as e: rc = subprocess.run(cmd, stdout=o, stderr=e).returncode
        if rc: raise SystemExit(f"Dorado failed (exit code {rc}); see {P('dorado.log')}")
        lap("basecalling")
        if do_merge:
            from .merge import merge_file
            S["merge"] = merge_file(P("overlaps.tsv"), calls, P("merged.fasta"), max_partners, threads=threads or 4); lap("merge")
    json.dump(S, open(P("summary.json"), "w"), indent=1); print(json.dumps(S)); return S
