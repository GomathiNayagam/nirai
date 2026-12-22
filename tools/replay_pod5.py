"""Replay a recorded POD5 file as a live run: write chunks of reads into a folder at a chosen rate, the way a sequencer would.
usage: python3 tools/replay_pod5.py SOURCE.pod5 DEST_FOLDER --reads-per-file 400 --reads-per-second 2.3 --files 10 [--ids arrival_order.txt]
Reads are taken in the order stored in SOURCE (use a file sorted by start time). Each file is written straight to its final name, so the watcher sees it grow."""
import argparse, os, subprocess, tempfile, time
import pod5 as p5

ap = argparse.ArgumentParser(); ap.add_argument("source"); ap.add_argument("dest"); ap.add_argument("--reads-per-file", type=int, default=400)
ap.add_argument("--reads-per-second", type=float, default=2.3, help="simulated rate; a MinION run gave about 2.3 reads/s in the first hours"); ap.add_argument("--files", type=int, default=10)
ap.add_argument("--ids", help="text file of read ids in the order they should arrive (e.g. sorted by start time); default: the order stored in SOURCE")
a = ap.parse_args(); os.makedirs(a.dest, exist_ok=True)
if a.ids: ids = [l.strip() for l in open(a.ids) if l.strip()][:a.reads_per_file * a.files]
else:
    with p5.Reader(a.source) as rd: ids = [str(r.read_id) for _, r in zip(range(a.reads_per_file * a.files), rd.reads())]
t0 = time.time()
for k in range(a.files):
    chunk = ids[k * a.reads_per_file:(k + 1) * a.reads_per_file]
    if not chunk: break
    due = t0 + (k + 1) * a.reads_per_file / a.reads_per_second           # a file is complete once its last read has "been sequenced"
    time.sleep(max(0, due - time.time()))
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as t: t.write("\n".join(chunk) + "\n")
    subprocess.run(["pod5", "filter", a.source, "--ids", t.name, "--output", os.path.join(a.dest, f"chunk_{k:04d}.pod5"), "--force-overwrite"], check=True, capture_output=True)
    os.unlink(t.name); print(f"{time.time()-t0:7.1f} s  wrote chunk_{k:04d}.pod5 ({len(chunk)} reads)", flush=True)
