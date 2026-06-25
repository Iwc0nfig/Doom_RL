"""Unit tests for the vectorised combat reward shaper (train/rewards.py)."""

import numpy as np

from train.rewards import event_return


def test_event_return_positive_impulse_decays_backward_only():
    L, k, decay = 6, 4, 0.95
    events = np.zeros(L, dtype=np.float32)
    events[k] = 1.0
    out = event_return(events, decay)
    expected = np.array(
        [decay ** (k - t) if t <= k else 0.0 for t in range(L)],
        dtype=np.float32,
    )
    np.testing.assert_allclose(out, expected, rtol=1e-6)
    assert out[k + 1:].sum() == 0.0


def test_event_return_negative_impulse_is_signed_mirror():
    # The damage channel feeds negative values; credit must mirror exactly.
    L, k, decay = 6, 4, 0.9
    events = np.zeros(L, dtype=np.float32)
    events[k] = -0.3
    out = event_return(events, decay)
    expected = np.array(
        [-0.3 * decay ** (k - t) if t <= k else 0.0 for t in range(L)],
        dtype=np.float32,
    )
    np.testing.assert_allclose(out, expected, rtol=1e-6)


def test_event_return_batched_matches_columnwise():
    decay = 0.9
    events = np.array(
        [[0.0, 1.0],
         [2.0, 0.0],
         [0.0, -1.0],
         [1.0, 3.0]],
        dtype=np.float32,
    )
    batched = event_return(events, decay)
    assert batched.shape == events.shape
    for j in range(events.shape[1]):
        col = event_return(events[:, j], decay)
        np.testing.assert_allclose(batched[:, j], col, rtol=1e-6)


def test_event_return_all_zero_is_zero():
    out = event_return(np.zeros((5, 3), dtype=np.float32), 0.9)
    assert out.dtype == np.float32
    assert not out.any()


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
    print("all reward-shaper tests passed")
