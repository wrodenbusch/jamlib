"""Tests of equalization.estimate_taps_around_peak (tap window placed around the strongest path)."""
import numpy as np
import pytest

from komm import equalization, synchronization

REF = synchronization.KeyedSequence(64, 5).sequence


def _receive(delay, rng):
    """A weak first path, a stronger one 3 samples later and an echo at 7; silence before the reference, data after."""
    g = np.zeros(8, complex)
    g[[0, 3, 7]] = [0.3, 1.0, 0.5j]
    data = np.exp(1j * (np.pi / 4 + np.pi / 2 * rng.integers(0, 4, 100)))
    tx = np.concatenate([np.zeros(delay), REF, data])
    return np.convolve(tx, g)[:len(tx)], g


def test_window_starts_before_the_strongest_path_and_keeps_the_earlier_one():
    rx, g = _receive(20, np.random.default_rng(1))
    start, h, nv = equalization.estimate_taps_around_peak(rx, REF, 12, 4)
    assert start == 20 + 3 - 4
    assert int(np.argmax(np.abs(h))) == 4
    want = np.zeros(12, complex)
    want[1:9] = g
    assert np.max(np.abs(h - want)) < 0.02 and nv < 1e-3
    # a window that starts on the strongest path cannot model the earlier one: it is left over as noise
    _, nv_at_peak = equalization.estimate_taps(rx[23:], REF, 12)
    assert nv_at_peak > 0.05


def test_window_stops_at_the_beginning():
    rx, g = _receive(0, np.random.default_rng(2))
    start, h, _ = equalization.estimate_taps_around_peak(rx, REF, 12, 4)
    assert start == 0 and int(np.argmax(np.abs(h))) == 3
    assert np.max(np.abs(h[:8] - g)) < 0.02


def test_given_peak_and_mask():
    rx, g = _receive(20, np.random.default_rng(3))
    found = equalization.estimate_taps_around_peak(rx, REF, 12, 4)
    given = equalization.estimate_taps_around_peak(rx, REF, 12, 4, peak=23)
    assert found[0] == given[0] and np.allclose(found[1], given[1])
    hit = rx.copy()
    hit[40:46] += 50.0
    valid = np.ones(len(rx), bool)
    valid[40:46] = False
    _, h_bad, _ = equalization.estimate_taps_around_peak(hit, REF, 12, 4, peak=23)
    _, h_ok, nv = equalization.estimate_taps_around_peak(hit, REF, 12, 4, peak=23, valid=valid)
    assert np.max(np.abs(h_bad - found[1])) > 0.1
    assert np.max(np.abs(h_ok - found[1])) < 0.02 and nv < 1e-3


def test_too_short():
    with pytest.raises(ValueError):
        equalization.estimate_taps_around_peak(REF[:10], REF, 4, 2)
    with pytest.raises(ValueError):
        equalization.estimate_taps_around_peak(np.ones(100, complex), REF, 4, 2, peak=60)
