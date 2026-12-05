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


def _bursts(rng, num, snr_db, f0, lags, loud=None, length=400, L=128):
    ref = np.exp(2j * np.pi * rng.random(L))
    out = []
    for b in range(num):
        x = np.zeros(length, np.complex128)
        x[lags[b]:lags[b] + L] = ref
        x = x * np.exp(2j * np.pi * (rng.random() + f0 * (np.arange(length) + 1000 * b)))
        x = x + (rng.normal(size=length) + 1j * rng.normal(size=length)) * 10 ** (-snr_db / 20) / np.sqrt(2)
        if loud == b:
            x = x + 30 * (rng.normal(size=length) + 1j * rng.normal(size=length))
        out.append(x)
    return ref, out


def test_cfo_search_bursts():
    rng = np.random.default_rng(11)
    # clean: exact offset (between grid points), position and a metric near 1
    ref, bursts = _bursts(rng, 4, 40, 0.00213, [17] * 4)
    f, lag, m = sync.cfo_search_bursts(bursts, ref, 0.005, 101, max_lag=64)
    assert abs(f - 0.00213) < 3e-5 and lag == 17 and m > 0.95
    f, lags, m = sync.cfo_search_bursts(bursts, ref, 0.005, 101, max_lag=64, common_lag=False)
    assert abs(f - 0.00213) < 3e-5 and lags == [17] * 4 and m > 0.95
    # one burst with max_lag 0 is cfo_search on the grid
    f1 = sync.cfo_search_bursts([bursts[0][17:]], ref, 0.005, 101)[0]
    assert abs(f1 - sync.cfo_search(bursts[0][17:], ref, 0.005, 101)[0]) < 2e-5
    # noise only: low metric; no bursts: zeros; short burst: error
    noise = [rng.normal(size=400) + 1j * rng.normal(size=400) for _ in range(4)]
    assert sync.cfo_search_bursts(noise, ref, 0.005, 101, max_lag=64)[2] < 0.3
    assert sync.cfo_search_bursts([], ref, 0.005) == (0.0, 0, 0.0)
    assert sync.cfo_search_bursts([], ref, 0.005, common_lag=False) == (0.0, [], 0.0)
    try:
        sync.cfo_search_bursts([np.zeros(100)], ref, 0.005, max_lag=64)
        assert False
    except ValueError:
        pass


def test_cfo_search_bursts_pools_weak_bursts():
    rng = np.random.default_rng(12)
    miss = {"one": 0, "all": 0, "loud": 0, "loud_unnormalised": 0, "own_lag": 0, "common_on_jitter": 0}
    trials = 40
    for _ in range(trials):
        f0 = rng.uniform(-0.0045, 0.0045)
        d = int(rng.integers(0, 65))
        ref, bursts = _bursts(rng, 8, -12, f0, [d] * 8, loud=0)
        miss["loud"] += abs(sync.cfo_search_bursts(bursts, ref, 0.005, 101, max_lag=64)[0] - f0) > 1e-3
        fu = sync.detect_cfo(np.concatenate(bursts), ref, 0.005, 101, offsets=[400 * i for i in range(8)], max_index=64)[1]
        miss["loud_unnormalised"] += abs(fu - f0) > 1e-3
        miss["all"] += abs(sync.cfo_search_bursts(bursts[1:], ref, 0.005, 101, max_lag=64)[0] - f0) > 1e-3
        miss["one"] += abs(sync.cfo_search_bursts(bursts[1:2], ref, 0.005, 101, max_lag=64)[0] - f0) > 1e-3
        lags = [int(v) for v in rng.integers(0, 65, 8)]
        ref, bursts = _bursts(rng, 8, -12, f0, lags)
        miss["own_lag"] += abs(sync.cfo_search_bursts(bursts, ref, 0.005, 101, 64, common_lag=False)[0] - f0) > 1e-3
        miss["common_on_jitter"] += abs(sync.cfo_search_bursts(bursts, ref, 0.005, 101, 64)[0] - f0) > 1e-3
    assert miss["all"] <= 0.1 * trials < 0.25 * trials <= miss["one"]          # bursts add up
    assert miss["loud"] <= 0.1 * trials < 0.4 * trials <= miss["loud_unnormalised"]   # a loud burst does not dominate
    assert miss["own_lag"] <= 0.2 * trials < 0.4 * trials <= miss["common_on_jitter"]  # per-burst position follows a moving delay
