"""Rule-based evidence-accumulation baseline (no learning of structure, only a threshold tuned on E-A)."""
import numpy as np


def rule_score(X, p_thr=0.5, m_thr=0.4, gain=1.0, decay=0.5):
    """X from hmm.seat_features. Evidence accumulates while a suspicious cue is seen and decays otherwise."""
    forward, down, toward, away, lean, gm, bm = X.T
    cue = (toward > p_thr) | (lean > p_thr) | (gm > m_thr) | ((down > p_thr) & (bm > m_thr))
    s = np.zeros(len(X)); acc = 0.0
    for t, c in enumerate(cue):
        acc = acc + gain if c else max(0.0, acc - decay)
        s[t] = acc
    return s
