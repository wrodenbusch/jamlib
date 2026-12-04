"""Unit tests for komm.chan: round trips and known values. Run with pytest."""

import numpy as np

from ._common import R, CON, kmap, kdemap, cn, rbits, komm, mod, sync, chan, coding, interf, hw, pipe, radar, meas  # noqa: E402,F401


def test_estimation():
    h = np.zeros(16, complex)
    h[[0, 3, 9]] = [1, 0.5j, -0.3]
    ref = sync.KeyedSequence(160, 1).sequence
    rx = np.convolve(ref, h)[:160] + cn(160, 0.01)
    he, nv = chan.estimate_taps(rx, ref, 16)
    assert np.max(np.abs(he - h)) < 0.05 and 0.003 < nv < 0.03
    z = komm.ZadoffChuSequence(127, 3).sequence
    rx2 = np.convolve(np.concatenate([z, z]), h)[127:254]
    assert np.max(np.abs(chan.estimate_taps_cyclic(rx2, z, 16) - h)) < 1e-9
    hp = chan.prune_taps(he + 0.0, keep=3)
    assert np.count_nonzero(hp) == 3 and set(np.nonzero(hp)[0]) == {0, 3, 9}
    assert np.count_nonzero(chan.prune_taps(he, floor=0.2)) == 3
    H = np.fft.fft(h, 64)
    idx = np.arange(0, 64, 2)
    X = kmap(rbits(64), "qpsk")
    He = chan.estimate_freq(H[idx] * X + cn(32, 1e-4), X, idx, 64, num_taps=16)
    assert np.max(np.abs(He - H)) < 0.05
    Hi = chan.estimate_freq(H[idx] * X, X, idx, 64)
    assert np.max(np.abs(Hi[idx] - H[idx])) < 1e-9
    assert np.allclose(chan.apply_channel(ref, h), np.convolve(ref, h)[:160])


def test_equalisers():
    h = np.array([1, 0.5j, 0, -0.3, 0.2])
    s = kmap(rbits(4000), "qpsk")
    nv = 0.01
    rx = np.convolve(s, h)[:2000] + cn(2000, nv)
    w, d, sinr = chan.mmse_fir(h, nv, 40)
    y = np.convolve(rx, w)[d:d + 1900]
    mse = np.mean(np.abs(y - s[:1900]) ** 2)
    assert mse < 0.05 and 0.5 < mse * sinr < 2.0, (mse, sinr)
    yd = chan.dfe(rx, h, nv, CON["qpsk"][0])
    msed = np.mean(np.abs(yd[:1900] - s[:1900]) ** 2)
    assert msed < mse, (msed, mse)
    X, v = chan.mmse_fde(np.array([2 + 0j, 0.1j]), np.array([2, 0.1j]), 0.01)
    assert np.allclose(X, [1, 1]) and np.allclose(v, [0.0025, 1.0])
    # rake on a spread signal gathers the echoes
    code = komm.LFSRSequence.maximum_length_sequence(6).polar_sequence
    b = kmap(rbits(100), "bpsk")
    x = mod.spread(b, code)
    h = np.array([0.7, 0, 0.7j, 0, 0.5])
    r = np.convolve(x, h)[:len(x) + len(h) - 1] + cn(len(x) + len(h) - 1, 4.0)
    yr, g = chan.rake(r, h)
    assert abs(g - np.sum(np.abs(h) ** 2)) < 1e-9 and len(yr) == len(x)
    e1 = np.mean(np.abs(mod.despread(yr, code) - b) ** 2)
    e0 = np.mean(np.abs(mod.despread(r[:len(x)], code) / h[0] - b) ** 2)
    assert e1 < 0.7 * e0, (e1, e0)


def test_tracking():
    a, b = np.array([1, 0.5]), np.array([0, 1.5])
    assert np.allclose(chan.interp_taps(a, b, 0.5), [0.5, 1.0])
    assert chan.interp_taps(a, b, np.array([0, 1, 2])).shape == (3, 2)
    assert np.allclose(chan.interp_taps(a, b, np.array([0, 1, 2]))[2], [-1, 2.5])
    T = chan.ChannelTracker(alpha=1.0)
    T.update(np.array([1.0, 0]))
    T.update(np.array([1.1, 0.1]))
    assert np.allclose(T.predict(1), [1.2, 0.2]) and T.rate() > 0
    T2 = chan.ChannelTracker(alpha=0.5, align=True)
    T2.update(np.array([1.0 + 0j, 0.5]))
    assert np.allclose(T2.update(np.array([1.0 + 0j, 0.5]) * np.exp(1j * 1.0)), [1.0, 0.5])
