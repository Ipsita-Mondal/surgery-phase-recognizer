import pandas as pd

from surgphase.data import kfold_videos, split_videos, tool_columns


def _df():
    return pd.DataFrame({"video": [f"v{i}" for i in range(10) for _ in range(3)],
                         "tool_1": 0, "tool_0": 1, "phase": 0})


def test_split_is_by_video_and_disjoint():
    ft, ev = split_videos(_df(), 6)
    assert len(ft) == 6 and len(ev) == 4 and not set(ft) & set(ev)


def test_kfold_covers_every_video_once_as_test():
    tests = [t for _, t in kfold_videos([f"v{i}" for i in range(10)], 4)]
    flat = [v for t in tests for v in t]
    assert sorted(flat) == sorted(f"v{i}" for i in range(10))
    for tr, te in kfold_videos([f"v{i}" for i in range(10)], 4):
        assert not set(tr) & set(te)


def test_tool_columns_sorted_numerically():
    assert tool_columns(_df()) == ["tool_0", "tool_1"]
