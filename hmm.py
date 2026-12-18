"""Hidden Markov Model written from scratch (numpy only): Gaussian emissions, Viterbi, forward filtering.
States: 0 focused, 1 distracted (innocent), 2 suspicious.
"""
import numpy as np

STATES = ["focused", "distracted", "suspicious"]
FEATS = ["forward", "down", "toward", "away", "lean", "gap_motion", "below_motion"]


def seat_features(feat, seat, use_motion=True):
    """Observation matrix (T, 7) for one seat from an extract_features.npz dict."""
    P = feat["probs"][:, seat, :]            # forward, down, left, right, lean  (left/right = student's own)
    S = feat["probs"].shape[1]
    # image-right neighbour (seat+1) is the student's LEFT; image-left neighbour (seat-1) is the student's RIGHT
    toward = P[:, 2] * (seat + 1 < S) + P[:, 3] * (seat - 1 >= 0)
    away = P[:, 2] * (seat + 1 >= S) + P[:, 3] * (seat - 1 < 0)
    gm = np.log1p(5 * feat["mgap"][:, seat])
    bm = np.log1p(20 * feat["mbelow"][:, seat])
    X = np.stack([P[:, 0], P[:, 1], toward, away, P[:, 4], gm, bm], 1)
    if not use_motion:
        X[:, 5:] = 0.0
    return X


class HMM:
    """3 hidden states. States 0 and 1 have one Gaussian each; state 2 (suspicious) is a MIXTURE with one
    component per behaviour (turn, lean, reach, under-desk) because those look very different."""
    def __init__(self, n_states=3):
        self.K = n_states

    def fit(self, X_list, z_list, var_floor=0.05, smooth=1.0, tied=True):
        """z codes: 0 focused, 1 distracted, 2..5 suspicious sub-types (turn, lean, reach, under-desk)."""
        X, z = np.concatenate(X_list), np.concatenate(z_list)
        D = X.shape[1]
        def gauss(xk):
            if len(xk) > 2:
                return xk.mean(0), np.maximum(xk.var(0), var_floor)
            return X.mean(0), np.maximum(X.var(0), var_floor)
        self.mu, self.var = np.zeros((2, D)), np.ones((2, D))
        for k in (0, 1):
            self.mu[k], self.var[k] = gauss(X[z == k])
        comps = [c for c in range(2, 6) if (z == c).sum() > 2]
        if not comps:
            comps = [2]
        self.cmu = np.array([gauss(X[z == c])[0] for c in comps])
        self.cvar = np.array([gauss(X[z == c])[1] for c in comps])
        w = np.array([max((z == c).sum(), 1) for c in comps], float)
        self.cw = w / w.sum()
        if tied:   # one shared variance for every state/component: far less over-fitting with a handful of events
            v = np.concatenate([self.var, self.cvar]).mean(0)
            self.var[:] = v
            self.cvar[:] = v
        A = np.full((3, 3), smooth)
        for zz in z_list:
            zz = np.minimum(zz, 2)
            for a, b in zip(zz[:-1], zz[1:]):
                A[a, b] += 1
        self.A = A / A.sum(1, keepdims=True)
        self.pi = np.array([0.9, 0.08, 0.02])
        return self

    @staticmethod
    def _ll(X, mu, var):
        d = X[:, None, :] - mu[None]
        return -0.5 * (np.log(2 * np.pi * var)[None] + d ** 2 / var[None]).sum(2)

    def loglik(self, X):
        base = self._ll(X, self.mu, self.var)                       # (T, 2)
        comp = self._ll(X, self.cmu, self.cvar) + np.log(self.cw)[None]
        m = comp.max(1, keepdims=True)
        sus = (m[:, 0] + np.log(np.exp(comp - m).sum(1)))[:, None]
        return np.concatenate([base, sus], 1)                       # (T, 3)

    def forward(self, X):
        """Filtered posterior P(state_t | obs_1..t) -> (T, K). Column 2 is the suspicion score."""
        ll = self.loglik(X)
        T, K = ll.shape
        alpha = np.zeros((T, K))
        a = np.log(self.pi) + ll[0]
        alpha[0] = np.exp(a - a.max()) / np.exp(a - a.max()).sum()
        logA = np.log(self.A)
        for t in range(1, T):
            prior = np.log(alpha[t - 1] @ self.A + 1e-300)
            a = prior + ll[t]
            e = np.exp(a - a.max()); alpha[t] = e / e.sum()
        return alpha

    def viterbi(self, X):
        ll = self.loglik(X); T, K = ll.shape
        logA = np.log(self.A)
        d = np.zeros((T, K)); ptr = np.zeros((T, K), int)
        d[0] = np.log(self.pi) + ll[0]
        for t in range(1, T):
            s = d[t - 1][:, None] + logA
            ptr[t] = s.argmax(0); d[t] = s.max(0) + ll[t]
        path = np.zeros(T, int); path[-1] = d[-1].argmax()
        for t in range(T - 1, 0, -1):
            path[t - 1] = ptr[t, path[t]]
        return path


class DiscreteHMM:
    """HMM with BINARY observation cues and a naive-Bayes (independent Bernoulli) emission per state.
    Far more robust than Gaussians when only a handful of events are available. Same interface as HMM.
    Cues: toward, away, lean, down, forward (CNN prob > 0.5), gap motion high, below-desk motion high.
    The two motion thresholds are the 95th percentile of those signals while the student is behaving normally."""

    def __init__(self):
        self.K = 3

    def _bin(self, X):
        B = np.zeros((len(X), 7))
        B[:, :5] = X[:, :5] > 0.5
        B[:, 5] = X[:, 5] > self.tg
        B[:, 6] = X[:, 6] > self.tb
        return B

    def fit(self, X_list, z_list, alpha=1.0, q=95):
        X, z = np.concatenate(X_list), np.concatenate(z_list)
        z = np.minimum(z, 2)
        self.tg = max(np.percentile(X[z == 0, 5], q), 1e-3)
        self.tb = max(np.percentile(X[z == 0, 6], q), 1e-3)
        B = self._bin(X)
        self.theta = np.zeros((3, 7))
        for k in range(3):
            n = (z == k).sum()
            self.theta[k] = (B[z == k].sum(0) + alpha) / (n + 2 * alpha)
        A = np.full((3, 3), 1.0)
        for zz in z_list:
            zz = np.minimum(zz, 2)
            for a, b in zip(zz[:-1], zz[1:]):
                A[a, b] += 1
        self.A = A / A.sum(1, keepdims=True)
        self.pi = np.array([0.9, 0.08, 0.02])
        return self

    def loglik(self, X):
        B = self._bin(X)
        lt, l1 = np.log(self.theta), np.log(1 - self.theta)
        return B @ lt.T + (1 - B) @ l1.T          # (T, 3)

    forward = HMM.forward
    viterbi = HMM.viterbi
