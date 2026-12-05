"""Unit tests for komm.radar: round trips and known values. Run with pytest."""

import numpy as np

from ._common import R, CON, kmap, kdemap, cn, rbits, komm, mod, sync, chan, coding, interf, hw, pipe, radar, meas  # noqa: E402,F401


def test_radar_blocks():
    cfg = {"fs": 1e6}
    assert abs(radar.delay_to_range_m(1, cfg) - 149.896) < 0.01
    assert abs(radar.range_m_to_delay(radar.delay_to_range_m(37.5, cfg), cfg) - 37.5) < 1e-9
    assert abs(radar.speed_to_doppler_hz(30, 3e9) - 600.4) < 0.5
    assert abs(radar.doppler_to_speed_mps(radar.speed_to_doppler_hz(-12.5, 3e9), 3e9) + 12.5) < 1e-9
    ru, vu = radar.ambiguity(250, cfg, 3e9)
    assert abs(ru - 250 * 149.896) < 1 and abs(vu - 2000 * 299792458 / (2 * 3e9)) < 0.1
    p = radar.lfm_pulse(200, 0.8)
    assert np.allclose(np.abs(p), 1)
    f = np.diff(np.unwrap(np.angle(p))) / (2 * np.pi)
    assert abs(f[0] + 0.4) < 0.01 and abs(f[-1] - 0.4) < 0.01
    c = radar.phase_coded_pulse(200, 4)
    assert np.allclose(np.abs(c), 1) and np.allclose(c, radar.phase_coded_pulse(200, 4))
    # a target at delay 173 samples and Doppler 500 Hz, echo amplitude 0.1 in unit noise, plus static clutter
    npulse, pri, d0, fd = 128, 250, 173, 500.0
    prof = []
    for i in range(npulse):
        x = cn(pri + 200, 1.0)
        n0 = i * pri
        ph = np.exp(2j * np.pi * fd * (n0 + d0 + np.arange(200)) / 1e6)
        x[d0:d0 + 200] += 0.1 * c * ph
        x[20:220] += 1.0 * c                                 # leakage / static reflector
        y = radar.matched_filter(x, c, 240)
        assert len(y) == 241
        if i == 0:
            assert np.allclose(y[20], np.sum(x[20:220] * np.conj(c)))
        prof.append(y)
    P = radar.range_doppler(np.array(prof))
    k, d, val, ratio = radar.peak(P)
    fd_est = k / P.shape[0] * (1e6 / pri)
    assert abs(d - d0) < 0.5 and abs(fd_est - fd) < 15 and ratio > 30, (k, d, fd_est, ratio)
    det = radar.cfar(P, 2, 8, 12.0)
    assert det[int(round(k)) % P.shape[0], d0] and det.mean() < 0.01
    e = radar.synth_echo(np.concatenate([c, np.zeros(300)]), 173, 500.0, 0.1, 1e6)
    assert np.allclose(e[173:373], 0.1 * c * np.exp(2j * np.pi * 500.0 * (173 + np.arange(200)) / 1e6)) and np.all(e[:173] == 0)
    assert abs(np.argmax(np.abs(radar.matched_filter(radar.synth_echo(np.concatenate([c, np.zeros(300)]), 99.5, 0, 1, 1e6), c, 240))) - 99.5) <= 0.5
    P0 = radar.range_doppler(np.array(prof), remove_static=False)
    assert abs(radar.peak(P0)[1] - 20) < 0.5                 # without clutter removal the static return wins


def test_remove_periodic():
    # exact: anything that recurs every `period` pulses vanishes, whatever the starting position
    base = cn(5 * 40, 1.0).reshape(5, 40)
    tiled = np.tile(base, (12, 1))[3:55]
    assert np.allclose(radar.remove_periodic(tiled, 5), 0)
    assert np.allclose(radar.remove_periodic(tiled, 5, offset=3), 0)
    assert not np.allclose(radar.remove_periodic(tiled, 4), 0)
    # a framed data stream as the probe: 5 pulses of 200 samples per frame, a fixed preamble at both ends of the
    # frame and a silent tail, so static returns are modulated at the frame rate
    rng = np.random.default_rng(5)
    fs, seg, per, nfr, D = 1e6, 200, 5, 40, 300
    pre = radar.phase_coded_pulse(96, 3)
    em = np.concatenate([np.concatenate([pre, np.exp(2j * np.pi * rng.integers(0, 4, 736) / 4), pre, np.zeros(72)])
                         for _ in range(nfr)])
    d0, fd = 144, 350.0
    y = radar.synth_echo(em, d0, fd, 0.07, fs) + radar.synth_echo(em, 171, 0.0, 0.3, fs) \
        + radar.synth_echo(em, 2, 0.0, 0.8, fs)
    y = y + cn(len(y), 0.5)
    nseg = nfr * per - 2
    prof = np.array([radar.matched_filter(y[i * seg:(i + 1) * seg + D], em[i * seg:(i + 1) * seg], D)
                     for i in range(nseg)])
    plain = radar.range_doppler(prof, fft_size=256)
    clean = radar.range_doppler(radar.remove_periodic(prof, per), fft_size=256)
    body = lambda m: m[3:-2, 30:]                            # away from speed zero and from the leakage
    gi, gj = np.unravel_index(int(np.argmax(body(plain))), body(plain).shape)
    frame_rows = np.round(256 / per * np.arange(1, per))     # Doppler rows of the frame rate and its multiples
    assert abs(gj + 30 - 171) <= 1 and np.min(np.abs(gi + 3 - frame_rows)) <= 2      # the static reflector's ghost
    i, j = np.unravel_index(int(np.argmax(body(clean))), body(clean).shape)
    row = int(round(fd * seg / fs * 256))
    assert j + 30 == d0 and abs(i + 3 - row) <= 1            # the moving target
    assert clean[row, d0] > 0.7 * plain[row, d0]


def test_mirror_ratio():
    p = np.abs(cn(64 * 50, 1.0).reshape(64, 50)) ** 2
    m = radar.mirror_ratio(p)
    assert m.shape == p.shape and np.allclose(m[0], 1) and np.allclose(m[32], 1)
    assert np.allclose(m[5] * m[-5], 1) and np.allclose(m[5], p[5] / p[59])
    # in noise alone the ratio exceeds r with probability 1/(1+r)
    n = np.abs(np.fft.fft(cn(256 * 400, 1.0).reshape(256, 400), axis=0)) ** 2
    assert abs((radar.mirror_ratio(n)[1:128] > 3).mean() - 0.25) < 0.02
    # framed data stream as the probe (see test_remove_periodic): the static reflector's ghost at the frame rate is
    # two-sided, the moving target one-sided
    rng = np.random.default_rng(5)
    fs, seg, per, nfr, D = 1e6, 200, 5, 40, 300
    pre = radar.phase_coded_pulse(96, 3)
    em = np.concatenate([np.concatenate([pre, np.exp(2j * np.pi * rng.integers(0, 4, 736) / 4), pre, np.zeros(72)])
                         for _ in range(nfr)])
    d0, fd = 144, 350.0
    y = radar.synth_echo(em, d0, fd, 0.07, fs) + radar.synth_echo(em, 171, 0.0, 0.3, fs) \
        + radar.synth_echo(em, 2, 0.0, 0.8, fs)
    y = y + cn(len(y), 0.5)
    prof = np.array([radar.matched_filter(y[i * seg:(i + 1) * seg + D], em[i * seg:(i + 1) * seg], D)
                     for i in range(nfr * per - 2)])
    power = radar.range_doppler(prof, fft_size=256)
    m = radar.mirror_ratio(power)
    gi, gj = np.unravel_index(int(np.argmax(power[3:-2, 30:])), power[3:-2, 30:].shape)
    assert gj + 30 != d0 and 1 / 3 < m[gi + 3, gj + 30] < 3  # strongest cell: the ghost, and it is two-sided
    row = int(round(fd * seg / fs * 256))
    assert m[row, d0] > 20
    keep = np.where(m > 3, power, 0.0)[3:-2, 30:]
    i, j = np.unravel_index(int(np.argmax(keep)), keep.shape)
    assert j + 30 == d0 and abs(i + 3 - row) <= 1
