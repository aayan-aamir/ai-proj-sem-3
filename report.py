"""Build a printable report from a review run, without uploading any recording."""
import base64
import csv
from html import escape
import json
import math


def pct(v):
    return f"{float(v):.1%}" if math.isfinite(float(v)) else "—"


def table(columns, rows):
    head = "".join(f"<th>{escape(x)}</th>" for x in columns)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(x))}</td>" for x in row) + "</tr>" for row in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def build(out, source):
    with (out / "metrics.csv").open() as fh:
        rows = list(csv.DictReader(fh))

    def chart(name, alt):
        raw = base64.b64encode((out / name).read_bytes()).decode()
        return f'<img src="data:image/png;base64,{raw}" alt="{alt}">'

    def take(k):
        return [r for r in rows if r["take"] == k]

    def comparison(k):
        return table(["Method", "Input", "Hits", "Precision", "False flags", "FP / min / seat", "False seat-s"],
                     [[r["method"], r["motion"], r["detected"] + "/" + r["events"] if int(r["events"]) else "—",
                       pct(r["precision"]), r["false_flags"], f'{float(r["fp_per_min_per_student"]):.2f}',
                       r["false_sec"]] for r in take(k)])

    def change(k):
        m = {r["method"]:r for r in take(k) if r["motion"] == "with motion"}
        new, base = m["Review"], m["HMM"]
        return (f'{k} · Review minus HMM with motion &nbsp; {int(new["false_flags"])-int(base["false_flags"]):+d} false flags, '
                f'{float(new["false_sec"])-float(base["false_sec"]):+.1f} false seat-seconds'
                + (f', {int(new["detected"])-int(base["detected"]):+d} detected events' if int(new["events"]) else ""))

    cnn = []
    for exp in ("cross_C1_to_C3", "cross_C3_to_C1", "combined"):
        path = out / exp / "cnn_summary.json"
        if path.exists():
            d = json.loads(path.read_text())
            cnn.append([exp, d["split"], d["n_test"], pct(d["test_acc"])])
    calibration = (table(["Experiment", "Split", "Test crops", "Accuracy"], cnn) if cnn else
                   "<p>This run did not retrain the CNN. Cross-session accuracy requires a separate calibration run.</p>")
    by_kind = table(["Method", "Input", "Turn", "Lean", "Reach", "Under desk", "Actor hits", "Unmatched"],
                    [[r["method"], r["motion"], *[pct(r["recall_"+c]) for c in "TLRU"],
                      r["actor_hits"], r["actor_unmatched"]] for r in take("E-C")])
    with (out / "E-C_review_audit.csv").open() as fh:
        audit = list(csv.DictReader(fh))
    names = {"L":"Lean", "T":"Turn", "U":"Under desk", "R":"Reach"}
    audit_table = table(["Actor", "Action", "Label window (s)", "Unique matching interval (s)"],
                        [[r["seat"], names[r["kind"]], r["start"]+" – "+r["end"],
                          f'{float(r["actor_match_start"]):.1f} – {float(r["actor_match_end"]):.1f}'
                          if r["actor_match_start"] else "Missed"] for r in audit])
    doc = f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>Exam behaviour monitoring</title>
<style>
@page {{size:A4;margin:14mm}}
body{{font:15px/1.48 system-ui,sans-serif;color:#163040;max-width:900px;margin:28px auto;padding:0 16px}}
h1{{line-height:1.1;font-size:2.1em;margin:10px 0}} h2{{font-size:1.3em;margin:1em 0 .35em}}
small,b{{color:#06665d}}img{{width:100%;max-height:310px;object-fit:contain;display:block;margin:14px auto}}
table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:.89em}}
th,td{{text-align:right;padding:5px;border-bottom:1px solid #c8d3da}}td:first-child,th:first-child{{text-align:left}}
th{{background:#edf4f4;color:#005b58}}section{{margin-bottom:44px}}p{{margin:.6em 0}}
@media print{{body{{font-size:10pt;margin:0;padding:0}}section{{break-before:page;margin:0}}section:first-of-type{{break-before:auto}}img{{max-height:67mm}}}}
</style>
<section><small>CS-272 &nbsp; / &nbsp; ARTIFICIAL INTELLIGENCE</small>
<h1>Classroom exam behaviour monitoring</h1>
<p>In a staged two-seat exam, how often does a review system interrupt a human observer? We measure both the number of false alerts and how long they stay active. One second on two seats costs two seat-seconds.</p>
<p><b>Feature source</b> &nbsp; {escape(source)}</p>
<h2>E-B · Clean recording</h2>{comparison("E-B")}<p><b>{change("E-B")}</b></p>
<h2>E-C · Scripted exam</h2>{comparison("E-C")}<p><b>{change("E-C")}</b></p>
{chart("E-C_false_alarms.png", "False intervals and duration for E-C")}
<p>Hits count scripted events touched by an interval. Precision counts the share of intervals touching a scripted event. Lower false counts and shorter false durations are preferable. A dash marks an undefined measure.</p></section>
<section><small>02 &nbsp; / &nbsp; EVENT AUDIT</small><h1>Who was flagged?</h1>
<h2>E-C · Recall by scripted action</h2>{by_kind}
<p>Original matching allows one second early and two seconds late. A reach can match either participant. Each recall column measures timing overlap for that action. It does not test whether the explanation named the correct action.</p>
<h2>Review with motion · Stricter actor check</h2>{audit_table}
<p>This audit allows one distinct interval per scripted actor event with at least one second of actual overlap. A long alert gets credit at most once.</p>
{chart("E-C_review_timeline.png", "Review scores and labelled events")}
<p>Scores rank intervals for inspection. An elevated score cannot establish intent or misconduct.</p></section>
<section><small>03 &nbsp; / &nbsp; METHOD AND LIMITS</small><h1>How alerts are produced</h1>
<h2>Pose classification</h2><p>Fixed seat crops feed a CNN trained from scratch on five poses. C1 and C3 provide calibration crops. Cross-session tests use a separate recording. The combined model's within-session test uses the final 30% of each pose segment with a 1.5-second gap.</p>{calibration}
<h2>Temporal inference</h2><p>The hidden Markov model combines orientation and optional motion over time. E-A supplies labelled calibration sequences and threshold selection. The baseline compares forward filtering and Viterbi decoding. Rules accumulate evidence and decay it when cues disappear.</p>
<p>Review requires support from the forward score and local evidence over a centred 1.4-second window. It checks turns, lean-like poses and head-down posture with movement above the seat's typical desk-area level. Optical flow between seats is shared. It cannot identify whose hand moved.</p>
{chart("E-B_false_alarms.png", "False alarms on the clean control")}
<h2>Limits and responsible use</h2>
<p>Leaning can resemble ordinary writing. The desk can hide hands. A reach without a posture change may be missed. Only two staged seats and one camera setup were evaluated. E-C examples informed development, so an untouched new recording is needed for an independent generalisation estimate. Keep footage private and require human review.</p></section></html>"""
    (out / "report.html").write_text(doc, encoding="utf-8")
