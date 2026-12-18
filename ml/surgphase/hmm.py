"""Flat HMM over phases with data-constrained transitions.

A SIMPLIFIED stand-in for EndoNet's two-level hierarchical HMM (HHMM). Emissions are scaled
likelihoods p(phase | score) / p(phase), from softmaxed SVM scores.
"""
import numpy as np


def _softmax(s, temp):
    z = s * temp
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class PhaseHMM:
    def __init__(self, n_states=7, temp=1.0, smooth=1e-3, eps=1e-6):
        self.n, self.temp, self.smooth, self.eps = n_states, temp, smooth, eps

    def fit(self, label_seqs):
        counts = np.zeros((self.n, self.n))
        prior = np.zeros(self.n)
        init = np.zeros(self.n)
        for seq in label_seqs:
            seq = np.asarray(seq)
            init[seq[0]] += 1
            prior += np.bincount(seq, minlength=self.n)
            np.add.at(counts, (seq[:-1], seq[1:]), 1)
        allowed = counts > 0                      # only transitions seen in training
        np.fill_diagonal(allowed, True)
        A = (counts + self.smooth) * allowed
        self.logA = np.log(A / A.sum(1, keepdims=True) + self.eps)
        self.logpi = np.log((init + self.smooth) / (init + self.smooth).sum())
        self.prior = (prior + 1) / (prior + 1).sum()
        return self

    def _log_emit(self, scores):
        return np.log(_softmax(scores, self.temp) / self.prior + self.eps)

    def viterbi(self, scores):
        """Offline: most likely state path over the whole video."""
        le = self._log_emit(scores)
        T = len(le)
        dp, bp = np.empty((T, self.n)), np.zeros((T, self.n), dtype=int)
        dp[0] = self.logpi + le[0]
        for t in range(1, T):
            cand = dp[t - 1][:, None] + self.logA
            bp[t] = cand.argmax(0)
            dp[t] = cand.max(0) + le[t]
        path = np.empty(T, dtype=int)
        path[-1] = dp[-1].argmax()
        for t in range(T - 1, 0, -1):
            path[t - 1] = bp[t, path[t]]
        return path

    def forward_online(self, scores):
        """Online: argmax of the filtered posterior per frame, using only past frames."""
        le = self._log_emit(scores)
        out = np.empty(len(le), dtype=int)
        a = self.logpi + le[0]
        out[0] = a.argmax()
        for t in range(1, len(le)):
            m = a[:, None] + self.logA
            mx = m.max(0)
            a = mx + np.log(np.exp(m - mx).sum(0)) + le[t]
            a -= a.max()
            out[t] = a.argmax()
        return out
