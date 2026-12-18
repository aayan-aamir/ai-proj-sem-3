"""Fit the HMM on the tuning take, evaluate on the test takes, compare with the rule baseline, run the ablation.

    python evaluate.py --tune E-A --test E-C --clean E-B
Writes everything into results/.
"""
import argparse, os, csv, json, itertools
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *
from hmm import HMM, DiscreteHMM, seat_features, STATES, FEATS
from rules import rule_score
from evidence import motion_floor, guarded_score, describe, strict_matches

TOL_BEFORE, TOL_AFTER, MIN_LEN, BRIDGE = 1.0, 2.0, 1.0, 1.0


def load_take(root, take, with_cues=True):
    tdir = take_dir(root, take)
    f = dict(np.load(os.path.join(tdir, "features.npz")))
    ev = load_gt(tdir) if with_cues else []
    t, p = f["t"], f["probs"]
    if (t.ndim != 1 or len(t) < 2 or not np.all(np.diff(t) > 0) or p.ndim != 3
            or p.shape[0] != len(t) or p.shape[2] != 5 or not np.allclose(p.sum(2), 1, atol=.01)
            or not all(np.isfinite(f[k]).all() for k in ("t", "probs", "mgap", "mbelow"))
            or any(f[k].shape != p.shape[:2] or (f[k] < 0).any() for k in ("mgap", "mbelow"))):
        raise ValueError(f"{take}: invalid timestamps, probabilities or motion tracks")
    for e in ev:
        if (not 0 <= e["seat"] < p.shape[1] or e["target"] >= p.shape[1]
                or e["kind"] not in KIND_NAME or not t[0]-1 <= e["t0"] < e["t1"] <= t[-1]+1):
            raise ValueError(f"{take}: check labels and clap alignment for {e}")
    return f, ev


def frame_states(t, S, events):
    z = np.zeros((len(t), S), int)
    for e in events:
        m = (t >= e["t0"]) & (t <= e["t1"])
        code = {"T": 2, "L": 3, "R": 4, "U": 5}.get(e["kind"], 0)
        if e["suspicious"]:
            z[m, e["seat"]] = code
            if e["target"] >= 0 and e["kind"] == "R":
                z[m, e["target"]] = code
        else:
            z[m, e["seat"]] = np.maximum(z[m, e["seat"]], 1)
    return z


def to_flags(t, score, thr, min_len=MIN_LEN):
    on = score > thr
    out, i = [], 0
    while i < len(on):
        if on[i]:
            j = i
            while j + 1 < len(on) and on[j + 1]:
                j += 1
            out.append([t[i], t[j]]); i = j + 1
        else:
            i += 1
    merged = []
    for a, b in out:
        if merged and a - merged[-1][1] <= BRIDGE:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged if b - a >= min_len]


def overlap(a0, a1, b0, b1):
    return a0 <= b1 and b0 <= a1


def score_take(flags, events, duration, S):
    """flags: list per seat of (a,b). Returns metrics dict."""
    susp = [e for e in events if e["suspicious"]]
    inn = [e for e in events if not e["suspicious"]]
    tp, by_kind = 0, {k: [0, 0] for k in "TLRU"}
    for e in susp:
        seats = {e["seat"]} | ({e["target"]} if e["kind"] == "R" and e["target"] >= 0 else set())
        hit = any(overlap(a, b, e["t0"] - TOL_BEFORE, e["t1"] + TOL_AFTER) for s in seats for a, b in flags[s])
        tp += hit; by_kind[e["kind"]][0] += hit; by_kind[e["kind"]][1] += 1
    n_flags = sum(len(f) for f in flags); true_f = false_inn = false_other = 0
    for s in range(S):
        for a, b in flags[s]:
            def involved(e):
                return e["seat"] == s or (e["kind"] == "R" and e["target"] == s)
            if any(involved(e) and overlap(a, b, e["t0"] - TOL_BEFORE, e["t1"] + TOL_AFTER) for e in susp):
                true_f += 1
            elif any(e["seat"] == s and overlap(a, b, e["t0"] - TOL_BEFORE, e["t1"] + TOL_AFTER) for e in inn):
                false_inn += 1
            else:
                false_other += 1
    false_f = false_inn + false_other
    mins = max(duration / 60.0, 1e-9)
    # time-based view: how many seconds of flagging fall OUTSIDE every scripted suspicious action (+tolerance)?
    grid = np.arange(-2.0, duration + 4.0, 0.2)
    fl_sec = ok_sec = 0.0
    for s in range(S):
        fm = np.zeros(len(grid), bool)
        for a, b in flags[s]:
            fm |= (grid >= a) & (grid <= b)
        wm = np.zeros(len(grid), bool)
        for e in susp:
            if e["seat"] == s or (e["kind"] == "R" and e["target"] == s):
                wm |= (grid >= e["t0"] - TOL_BEFORE) & (grid <= e["t1"] + TOL_AFTER)
        fl_sec += fm.sum() * 0.2
        ok_sec += (fm & wm).sum() * 0.2
    return dict(events=len(susp), detected=int(tp), recall=tp / len(susp) if susp else float("nan"),
                flags=n_flags, true_flags=true_f, precision=true_f / n_flags if n_flags else float("nan"),
                false_flags=false_f, false_on_innocent=false_inn, fp_per_min_per_student=false_f / mins / S,
                flagged_sec=round(fl_sec, 1), false_sec=round(fl_sec - ok_sec, 1), time_precision=(ok_sec / fl_sec if fl_sec else float("nan")),
                false_sec_per_min_per_student=(fl_sec - ok_sec) / mins / S,
                **{f"recall_{k}": (v[0] / v[1] if v[1] else float("nan")) for k, v in by_kind.items()})


def objective(m):
    """F0.5 on event recall / flag precision: false flags are the costly error, so precision counts more."""
    p = 0.0 if np.isnan(m["time_precision"]) else m["time_precision"]
    r = 0.0 if np.isnan(m["recall"]) else m["recall"]
    return 1.25 * p * r / (0.25 * p + r) if (0.25 * p + r) > 0 else 0.0


def run_method(name, scorer, grid, tune, test_sets, S_of):
    """scorer(feat, seat, params) -> score array. grid: list of (params, thr, min_len). Tunes on `tune`."""
    best, bparams, computed = -np.inf, None, {}
    f, ev = tune
    t = f["t"]; S = f["probs"].shape[1]; dur = t[-1] - t[0]
    for params, thr, ml in grid:
        if params not in computed:
            computed[params] = [scorer(f, s, params) for s in range(S)]
        sc = computed[params]
        m = score_take([to_flags(t, sc[s], thr, ml) for s in range(S)], ev, dur, S)
        o = objective(m) - 0.02 * m["fp_per_min_per_student"] - 0.002 * m["false_sec_per_min_per_student"]
        if o > best:
            best, bparams = o, (params, thr, ml, m)
    return bparams


def reason(X, a, b, t, hmm):
    m = (t >= a) & (t <= b)
    ref = hmm.mu[0] if hasattr(hmm, "mu") else X.mean(0)
    sd = np.sqrt(hmm.var[0]) if hasattr(hmm, "var") else np.maximum(X.std(0), .05)
    z = (X[m].mean(0) - ref) / sd
    cand = {"possible turn": z[2], "lean-like pose": z[4], "shared gap motion": z[5],
            "head down + desk-area motion": min(z[1], z[6])}
    key = max(cand, key=cand.get)
    return key if cand[key] > 0 else "mixed observations"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--tune", default="E-A")
    ap.add_argument("--test", nargs="+", default=["E-C"])
    ap.add_argument("--clean", nargs="*", default=["E-B"])
    ap.add_argument("--out", default="results")
    ap.add_argument("--hmm", default="gaussian", choices=["discrete", "gaussian"])
    a = ap.parse_args()
    takes = [a.tune] + a.test + a.clean
    if len(set(takes)) != len(takes):
        ap.error("Calibration, test and clean takes must be disjoint")
    os.makedirs(a.out, exist_ok=True)
    tune = load_take(a.root, a.tune)
    tests = {k: load_take(a.root, k) for k in a.test}
    cleans = {k: load_take(a.root, k, with_cues=False) for k in a.clean}
    ft = tune[0]; S = ft["probs"].shape[1]

    if any(v[0]["probs"].shape[1] != S for v in [*tests.values(), *cleans.values()]):
        ap.error("Seat count must match calibration")
    if not any(e["suspicious"] for e in tune[1]):
        ap.error("Missing calibration events")
    states = frame_states(ft["t"], S, tune[1])
    floors = [motion_floor(seat_features(ft, s), states[:, s]) for s in range(S)]

    def make_hmm(use_motion):
        zs = frame_states(ft["t"], S, tune[1])
        X = [seat_features(ft, s, use_motion) for s in range(S)]
        M = DiscreteHMM() if a.hmm == "discrete" else HMM()
        return M.fit(X, [zs[:, s] for s in range(S)])

    results, cache = [], {}
    for use_motion in (True, False):
        hmm = make_hmm(use_motion)
        def scorer(f, s, p, h=hmm, um=use_motion):
            X = seat_features(f, s, um)
            return h.forward(X)[:, 2] if p == "fwd" else (h.viterbi(X) == 2).astype(float)
        grid = [("fwd", thr, ml) for thr in np.arange(0.1, 0.96, 0.05) for ml in (1.0, 2.0, 3.0)] + [("vit", 0.5, ml) for ml in (1.0, 2.0, 3.0)]
        params, thr, ml, mt = run_method("hmm", scorer, grid, tune, None, S)
        cache[("HMM", use_motion)] = (hmm, (lambda f, s, p=None, sc=scorer, pp=params: sc(f, s, pp)), thr, ml)
        def checked(f, s, p=None, sc=scorer, um=use_motion):
            X = seat_features(f, s, um)
            return guarded_score(sc(f, s, "fwd"), X, f["t"], floors[s], um)

        check_grid = [("fwd", cut, seconds) for cut in (.55, .65, .75, .85) for seconds in (2., 3., 4.)]
        _, limit, duration, _ = run_method("Review", checked, check_grid, tune, None, S)
        cache[("Review", use_motion)] = (hmm, checked, limit, duration)
        # rule baseline
        def rscorer(f, s, p, um=use_motion):
            return rule_score(seat_features(f, s, um), *p)
        rgrid = [((pt, mt_, 1.0, 0.5), thr_, ml_) for pt in (0.35, 0.5, 0.65) for mt_ in (0.2, 0.4, 0.7, 1.0)
                 for thr_ in (3, 5, 8, 12, 16) for ml_ in (1.0, 2.0)]
        rp, rthr, rml, rm = run_method("rules", rscorer, rgrid, tune, None, S)
        cache[("Rules", use_motion)] = (None, lambda f, s, p=None, sc=rscorer, rp=rp: sc(f, s, rp), rthr, rml)

    rows = []
    for (method, um), (hmm, scorer, thr, ml) in cache.items():
        for take, (f, ev) in list(tests.items()) + [(k, (v[0], [])) for k, v in cleans.items()] + [(a.tune + " (tuning)", tune)]:
            t = f["t"]; S_ = f["probs"].shape[1]; dur = t[-1] - t[0]
            sc = [scorer(f, s, None) for s in range(S_)]
            fl = [to_flags(t, sc[s], thr, ml) for s in range(S_)]
            m = score_take(fl, ev, dur, S_)
            pairs = strict_matches(fl, ev)
            m.update(actor_hits=len(pairs), actor_unmatched=m["flags"] - len(pairs))
            rows.append(dict(method=method, motion=("with motion" if um else "no motion"), take=take, thr=round(float(thr), 2), min_len=ml, **m))
            if method in ("HMM", "Review") and take in [*tests, *cleans]:
                stem = take + ("_review" if method == "Review" else "") + ("" if um else "_pose")
                np.savez(os.path.join(a.out, f"{stem}_scores.npz"), t=t, score=np.array(sc))
                X = [seat_features(f, s, um) for s in range(S_)]
                with open(os.path.join(a.out, f"{stem}_flags.csv"), "w", newline="") as fh:
                    w = csv.writer(fh); w.writerow(["seat", "start_s", "end_s", "reason"])
                    for s, intervals in enumerate(fl):
                        for x0, x1 in intervals:
                            why = (describe(X[s], t, x0, x1, floors[s], um) if method == "Review"
                                   else reason(X[s], x0, x1, t, hmm))
                            w.writerow([s + 1, round(x0, 3), round(x1, 3), why])
                ranked = []
                for s, intervals in enumerate(fl):
                    for x0, x1 in intervals:
                        strength = float(sc[s][(t >= x0) & (t <= x1)].mean())
                        ranked.append((strength, x1-x0, s+1, x0, x1))
                with open(os.path.join(a.out, f"{stem}_ranked.csv"), "w", newline="") as fh:
                    w = csv.writer(fh)
                    w.writerow(["rank", "seat", "start_s", "end_s", "mean_score", "duration_s"])
                    for rank, (strength, length, s, x0, x1) in enumerate(sorted(ranked, reverse=True), 1):
                        w.writerow([rank, s, round(x0, 3), round(x1, 3), round(strength, 4), round(length, 2)])
                if method == "Review":
                    with open(os.path.join(a.out, f"{stem}_audit.csv"), "w", newline="") as fh:
                        w = csv.writer(fh)
                        w.writerow(["seat", "kind", "start", "end", "actor_match_start", "actor_match_end"])
                        matched = {i: fl[s][j] for (s, j), i in pairs.items()}
                        for i, e in enumerate(ev):
                            if e["suspicious"]:
                                w.writerow([e["seat"]+1, e["kind"], e["t0"], e["t1"], *matched.get(i, ("", ""))])
                fig, axs = plt.subplots(S_, 1, figsize=(11, 1.8 * S_ + 0.8), sharex=True)
                for s, axx in enumerate(np.atleast_1d(axs)):
                    axx.plot(t, sc[s], lw=1, color="k"); axx.axhline(thr, ls="--", color="grey", lw=0.8)
                    for e in ev:
                        if e["seat"] == s or (e["kind"] == "R" and e["target"] == s):
                            axx.axvspan(e["t0"], e["t1"], color=("tab:red" if e["suspicious"] else "tab:green"), alpha=0.25)
                    for x0, x1 in fl[s]:
                        axx.axvspan(x0, x1, ymin=0, ymax=0.12, color="tab:blue")
                    axx.set_ylabel(f"Seat {s+1}"); axx.set_ylim(0, 1.05)
                axx.set_xlabel("time (s)  [red = scripted suspicious, green = innocent, blue bar = flagged]")
                fig.suptitle(f"{take} | {method} score per seat"); fig.tight_layout()
                fig.savefig(os.path.join(a.out, f"{stem}_timeline.png"), dpi=130); plt.close(fig)
    keys = list(rows[0].keys())
    with open(os.path.join(a.out, "metrics.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    # readable summary
    lines = ["# Results", "", "| method | features | take | events detected | recall | flag precision | false flags | false flags / min / student | flagged seconds | of which false | time precision | actor hits | unmatched alerts |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        f2 = lambda x: "n/a" if (isinstance(x, float) and np.isnan(x)) else f"{x:.2f}"
        lines.append(f"| {r['method']} | {r['motion']} | {r['take']} | {r['detected']}/{r['events']} | {f2(r['recall'])} | {f2(r['precision'])} | {r['false_flags']} | {r['fp_per_min_per_student']:.2f} | {r['flagged_sec']:.0f} | {r['false_sec']:.0f} | {f2(r['time_precision'])} | {r['actor_hits']} | {r['actor_unmatched']} |")
    lines.extend(["", "Actor hits require one unique interval on the scripted actor with at least one second of overlap.",
                  "Original recall allows the other seat for reaches, one second early and two seconds late.",
                  "Seconds are summed over seats. Review uses offline smoothing. E-A is calibration only." ])
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    # bar chart for the report
    tk = [r for r in rows if r["take"] in a.test and r["motion"] == "with motion"]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for i, r in enumerate(tk):
        ax.bar(i * 3, r["recall"], color="tab:blue"); ax.bar(i * 3 + 1, 0 if np.isnan(r["precision"]) else r["precision"], color="tab:orange")
    ax.set_xticks([i * 3 + 0.5 for i in range(len(tk))]); ax.set_xticklabels([f"{r['method']}\n{r['take']}" for r in tk])
    ax.set_ylim(0, 1.05); ax.legend(["recall", "precision"]); ax.set_title("Flagging performance on held-out take")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "method_comparison.png"), dpi=140)
    plt.close(fig)
    for take in a.test + a.clean:
        compare = [r for r in rows if r["take"] == take]
        names = [r["method"] + (" + motion" if r["motion"] == "with motion" else " pose only") for r in compare]
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), sharey=True)
        for ax, key, title in zip(axes, ("false_flags", "false_sec"), ("False intervals", "False seat-seconds")):
            bars = ax.barh(names, [r[key] for r in compare],
                           color=["#147b74" if r["method"] == "Review" else "#526781" for r in compare])
            ax.bar_label(bars, padding=4)
            ax.set_xlim(0, max(1, max(r[key] for r in compare)) * 1.3)
            ax.set_title(title)
            ax.spines[["right", "top"]].set_visible(False)
        axes[0].invert_yaxis()
        fig.suptitle(f"{take}   /   False alarms across both seats")
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, f"{take}_false_alarms.png"), dpi=150)
        plt.close(fig)
    json.dump({"fit_on": a.tune, "tests": a.test, "clean": a.clean, "hmm": a.hmm, "desk_motion_floors": floors}, open(os.path.join(a.out, "run_info.json"), "w"))


if __name__ == "__main__":
    main()
