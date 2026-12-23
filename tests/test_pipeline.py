import json, shutil, stat, sys
import numpy as np
import pytest
pytest.importorskip("torch"); pytest.importorskip("pysam")
from nirai import pipeline

STUB = '''#!%s
import sys, array, pysam
ids = open(sys.argv[sys.argv.index("--read-ids") + 1]).read().split()
with pysam.AlignmentFile("-", "wb", header={"HD": {"VN": "1.6"}}) as o:
    for n in ids:
        x = pysam.AlignedSegment(); x.query_name = n; x.query_sequence = "ACGT" * 50; x.query_qualities = pysam.qualitystring_to_array("5" * 200); x.flag = 4; o.write(x)
'''


def _pod5(path, ids, start):
    import datetime, uuid, pod5
    ri = pod5.RunInfo(acquisition_id="a", acquisition_start_time=datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc), adc_max=2047, adc_min=-2048, context_tags={}, experiment_name="", flow_cell_id="", flow_cell_product_code="", protocol_name="", protocol_run_id="", protocol_start_time=datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc), sample_id="", sample_rate=5000, sequencing_kit="sqk-rbk114-24", sequencer_position="", sequencer_position_type="", software="", system_name="", system_type="", tracking_id={})
    rng = np.random.default_rng(start)
    with pod5.Writer(path) as w:
        for i, n in enumerate(ids): w.add_read(pod5.Read(read_id=uuid.UUID(n), end_reason=pod5.EndReason(pod5.EndReasonEnum.UNKNOWN, False), calibration=pod5.Calibration(0, 0.2), pore=pod5.Pore(1, 1, "x"), run_info=ri, start_sample=start + i, read_number=i, median_before=0.0, signal=rng.integers(300, 700, 4000).astype(np.int16)))


@pytest.mark.skipif(not (shutil.which("cc") or shutil.which("gcc")), reason="no C compiler")
def test_run_does_every_stage_in_arrival_order(tmp_path, capsys):
    import uuid
    a, b = [[str(uuid.UUID(int=k * 100 + i)) for i in range(3)] for k in (1, 2)]; d = tmp_path / "in"; d.mkdir(); _pod5(d / "a_late.pod5", a, 5000); _pod5(d / "b_early.pod5", b, 0); s = tmp_path / "dorado"; s.write_text(STUB % sys.executable); s.chmod(s.stat().st_mode | stat.S_IEXEC); o = tmp_path / "out"
    pipeline.run([str(d)], str(o), dorado=str(s)); r = json.load(open(o / "summary.json"))
    assert [l.split("\t")[0] for l in open(o / "decisions.tsv")][1:] == b + a      # earlier file first, whatever its name
    assert r["reads"] == r["kept"] == r["merge"]["reads"] == 6 and not r["gate"] and "gate off" in capsys.readouterr().out and (o / "merged.fasta").read_text().count(">") == 6
    with pytest.raises(SystemExit): pipeline.run([str(d)], str(o), dorado=str(s))      # never overwrites a run
    with pytest.raises(SystemExit): pipeline.run([str(d)], str(tmp_path / "x"), dorado="/no/dorado")
