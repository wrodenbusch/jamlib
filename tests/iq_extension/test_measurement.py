"""Unit tests for komm.meas: round trips and known values. Run with pytest."""

import numpy as np

from ._common import R, CON, kmap, kdemap, cn, rbits, komm, mod, sync, chan, coding, interf, hw, pipe, radar, meas  # noqa: E402,F401


def test_measurements():
    n = np.arange(8192)
    f, P = meas.psd(np.exp(2j * np.pi * 0.25 * n) + cn(8192, 0.01), 256)
    assert abs(f[np.argmax(P)] - 0.25) < 1 / 256 and len(f) == 256 and f[0] == -0.5
    x = cn(8192, 2.0)
    assert abs(np.mean(meas.psd(x, 256)[1]) - 2.0) < 0.2
    assert abs(meas.papr_db(np.array([1, 1, 1, 2.0])) - 10 * np.log10(4 / 1.75)) < 1e-9
    h = np.zeros(32, complex)
    h[[2, 12]] = [1, 1]
    rms, ex = meas.delay_spread(h)
    assert abs(rms - 5) < 1e-9 and ex == 10
    assert abs(meas.coherence_bandwidth(h, 0.5) - 1 / 30) < 0.01
    t = np.arange(200)
    g = np.exp(2j * np.pi * 0.01 * t)[:, None] * np.array([[1.0, 0]]) + np.array([[0, 1.0]])
    tc, cor = meas.coherence_time(g, 2.0, 0.75)
    assert 20 < tc < 60 and abs(cor[0] - 1) < 1e-9
    fr, Pd = meas.doppler_spectrum(np.exp(2j * np.pi * 37.0 * t * 1e-3), 1e-3)
    assert abs(fr[np.argmax(Pd)] - 37) < 2
    s = kmap(rbits(8000), "qpsk")
    assert abs(10 * np.log10(meas.snr_m2m4(s + cn(4000, 0.1))) - 10) < 1.0
    snr, gg = meas.evm_snr((0.5j) * s + cn(4000, 0.025), s)
    assert abs(10 * np.log10(snr) - 10) < 0.7 and abs(gg - 0.5j) < 0.02
    S = meas.spectrogram(np.exp(2j * np.pi * 0.25 * n), 64)
    assert S.shape == (128, 64) and np.all(np.argmax(S, 1) == 48)
    assert np.allclose(meas.read_recording(np.array([1 + 2j, 3], np.complex64).tobytes()), [1 + 2j, 3])
