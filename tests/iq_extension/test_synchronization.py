"""Unit tests for komm.sync: round trips and known values. Run with pytest."""

import numpy as np

from ._common import R, CON, kmap, kdemap, cn, rbits, komm, mod, sync, chan, coding, interf, hw, pipe, radar, meas  # noqa: E402,F401


def test_sequences():
    z = komm.ZadoffChuSequence(139, 5).sequence          # komm's sequences work with komm's detectors
    k0, m0 = sync.detect(np.concatenate([cn(50, 0.01), z, cn(50, 0.01)]), z)
    assert k0 == 50 and m0 > 0.9
    k = sync.KeyedSequence(64, 99, 1).sequence
    assert np.allclose(k, sync.KeyedSequence(64, 99, 1).sequence) and not np.allclose(k, sync.KeyedSequence(64, 98, 1).sequence)
    assert not np.allclose(k, sync.KeyedSequence(64, 99, 2).sequence) and np.allclose(np.abs(k), 1)


def test_detection():
    ref = sync.KeyedSequence(128, 5).sequence
    x = cn(1000, 1.0)
    x[300:428] += ref
    assert np.allclose(sync.correlate(x, ref)[300], np.sum(x[300:428] * np.conj(ref)))
    k, m = sync.detect(x, ref, 0.3)
    assert k == 300 and 0.5 < m < 0.9
    k2, m2 = sync.detect(cn(1000), ref, 0.3)
    assert k2 is None and m2 < 0.3
    y = np.zeros(1000, complex)
    y[300:428] += 0.5 * ref
    y[310:438] += 1.0 * ref                     # later path is stronger
    assert sync.detect(y + cn(1000, 0.01), ref)[0] == 310
    assert sync.detect(y + cn(1000, 0.01), ref, first=True, first_frac=0.3)[0] == 300
    z = np.zeros(1000, complex)
    z[300:428] = ref
    z = sync.derotate(z, -0.01) + cn(1000, 0.05)       # offset that defeats the plain correlator
    assert sync.detect_segmented(z, ref, 8)[0] == 300
    assert sync.detect(z, ref)[1] < 0.5


def test_carrier():
    ref = sync.KeyedSequence(256, 5).sequence
    h = np.array([1, 0, 0.6j, 0, 0, 0.4])
    for f in (0.0007, -0.0012):
        two = np.convolve(np.concatenate([ref, ref, ref]), h)[:768]
        x = sync.derotate(two, -f) + cn(768, 0.02)
        assert abs(sync.cfo_from_repeats(x[256:], 256, 2) - f) < 5e-5          # echoes do not bias it
        assert abs(sync.cfo_from_pair(x[256:512], x[512:768], 256) - f) < 5e-5
        y = sync.derotate(ref, -f) + cn(256, 0.02)
        assert abs(sync.cfo_from_known(y, ref, 8) - f) < 5e-5
        assert abs(sync.cfo_search(y, ref, 0.003, 61)[0] - f) < 5e-5
        assert np.max(np.abs(sync.derotate(sync.derotate(ref, -f, 100, -0.3), f, 100, 0.3) - ref)) < 1e-9
    y = sync.derotate(ref, -0.02) + cn(256, 0.02)                               # large offset: only the search copes
    assert abs(sync.cfo_search(y, ref, 0.03, 241)[0] - 0.02) < 1e-4


def test_phase_tracking():
    s = kmap(rbits(2000), "qpsk")
    drift = np.exp(1j * (0.2 + 2 * np.pi * 2e-4 * np.arange(1000)))
    out, ph = sync.phase_track(s * drift + cn(1000, 0.01), CON["qpsk"][0], 0.1, 0.005)
    assert np.mean(np.abs(out[200:] - s[200:]) ** 2) < 0.05
    b = kmap(rbits(500), "bpsk")
    out, _ = sync.phase_track(b * np.exp(1j * 0.4), CON["bpsk"][0], 0.1)
    assert np.mean(np.abs(out[100:] - b[100:]) ** 2) < 0.01
    idx = np.arange(0, 1000, 20)
    cor, g = sync.pilot_phase_interp(s * drift, idx, s[idx])
    assert np.mean(np.abs(cor[:980] - s[:980]) ** 2) < 1e-3


def test_clock():
    d, o = sync.clock_drift_fit([10.0, 10.05, 10.1, 10.15], [0, 1000, 2000, 3000])
    assert abs(d - 5e-5) < 1e-9 and abs(o - 10) < 1e-9
    t = np.arange(4000)
    f = 0.03
    x = np.exp(2j * np.pi * f * t)
    y = sync.resample(x, 1.0002, 0.3, 3000)
    assert np.max(np.abs(y[5:-5] - np.exp(2j * np.pi * f * (0.3 + 1.0002 * np.arange(3000)))[5:-5])) < 2e-3
    assert np.allclose(sync.resample(x, 1.0, 0.0), x)
    c = np.exp(-(np.arange(11) - 5.3) ** 2 / 4.0)
    assert abs(sync.fractional_peak(c, 5) - 5.3) < 0.1
