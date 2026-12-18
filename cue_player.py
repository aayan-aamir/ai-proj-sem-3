"""Speaks the recording cues out loud from the laptop and logs them to data/<take>/cues.csv.

Usage (run it, press Enter, then START THE PHONE RECORDING FIRST - it counts down for the clap):
    python cue_player.py --take C1   --seats 2
    python cue_player.py --take E-A  --seats 2
    python cue_player.py --take E-B  --seats 2
    python cue_player.py --take C3   --seats 2      (after swapping seats)
    python cue_player.py --take E-C  --seats 2
Add --print to only print the cue sheet (for a human director), --dry-run to write cues.csv without waiting.
"""
import argparse, csv, os, sys, time
from schedule import rows_for

FIELDS = ["t_cue", "seat", "kind", "target", "duration", "label", "text"]


class Voice:
    def __init__(self):
        self.engine = None
        try:
            import pyttsx3
            self.engine = pyttsx3.init()
            self.engine.setProperty("rate", 165)
            self.engine.setProperty("volume", 1.0)
        except Exception as e:
            print(f"[warn] pyttsx3 not available ({e}); cues will only be printed + beeped.")

    def say(self, text):
        print("  >>", text, flush=True)
        if self.engine:
            self.engine.say(text)
            self.engine.runAndWait()
        else:
            print("\a", end="", flush=True)

    def beep(self):
        try:
            import winsound
            winsound.Beep(1200, 350)
        except Exception:
            print("\a\a", end="", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--take", required=True)
    ap.add_argument("--seats", type=int, default=2)
    ap.add_argument("--root", default="data")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--print", action="store_true", dest="print_only")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    rows = rows_for(a.take, a.seats, a.seed)
    if a.print_only:
        for r in rows:
            t = int(r["t_cue"])
            print(f"{t // 60}:{t % 60:02d}  {r['text']}")
        return
    out_dir = os.path.join(a.root, a.take)
    os.makedirs(out_dir, exist_ok=True)

    def save():
        with open(os.path.join(out_dir, "cues.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)

    if a.dry_run:
        save()
        print("wrote", os.path.join(out_dir, "cues.csv"))
        return
    v = Voice()
    print(f"Take {a.take}, {a.seats} seats, {len(rows)} cues. Phone recording must already be running.")
    input("Press Enter to start the countdown... ")
    v.say("Three")
    time.sleep(0.4)
    v.say("Two")
    time.sleep(0.4)
    v.say("One")
    time.sleep(0.4)
    v.beep()
    t0 = time.monotonic()                      # <- everyone CLAPS at this beep. This is time 0.
    print("CLAP NOW (time 0)")
    for r in rows:
        wait = float(r["t_cue"]) - (time.monotonic() - t0)
        if wait > 0:
            time.sleep(wait)
        r["t_cue"] = round(time.monotonic() - t0, 2)      # log when the cue was actually spoken
        if r["kind"] != "end" or True:
            v.say(r["text"])
        save()
    print("Take finished. Keep recording for 20 more seconds, then stop the phone.")
    save()


if __name__ == "__main__":
    main()
