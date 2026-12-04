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
