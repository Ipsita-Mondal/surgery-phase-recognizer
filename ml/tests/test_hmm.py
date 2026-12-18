import numpy as np

from surgphase.hmm import PhaseHMM


def _seq(lengths):
    return np.concatenate([np.full(n, i) for i, n in enumerate(lengths)])


def test_viterbi_fixes_isolated_error_and_stays_monotone():
    train = [_seq([10, 20, 15]) for _ in range(3)]
    hmm = PhaseHMM(n_states=3, temp=2.0).fit(train)
    truth = _seq([10, 20, 15])
    scores = np.eye(3)[truth] * 3.0
    scores[25] = np.eye(3)[0] * 3.0            # one wrong frame in the middle of phase 1
    path = hmm.viterbi(scores)
    assert (path == truth).all()
    assert (np.diff(path) >= 0).all()


def test_disallowed_backward_transition_is_never_taken():
    hmm = PhaseHMM(n_states=3).fit([_seq([5, 5, 5])])
    assert hmm.logA[2, 0] < hmm.logA[2, 2] - 5


def test_online_matches_length_and_range():
    hmm = PhaseHMM(n_states=3).fit([_seq([5, 5, 5])])
    out = hmm.forward_online(np.random.RandomState(0).randn(15, 3))
    assert out.shape == (15,) and out.min() >= 0 and out.max() <= 2
