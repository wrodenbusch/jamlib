"""Unit tests for komm.hw: round trips and known values. Run with pytest."""

import numpy as np

from ._common import R, CON, kmap, kdemap, cn, rbits, komm, mod, sync, chan, coding, interf, hw, pipe, radar, meas  # noqa: E402,F401


def test_hardware():
    x = cn(20000, 1.0)
    y, dc = hw.remove_dc(x + (0.3 - 0.2j))
    assert abs(dc - (0.3 - 0.2j)) < 0.03 and abs(y.mean()) < 1e-12
    g, phi = 1.15, 0.12
    bad = x.real + 1j * g * (x.imag * np.cos(phi) + x.real * np.sin(phi))
    ge, pe = hw.iq_imbalance_estimate(bad)
    assert abs(ge - g) < 0.03 and abs(pe - phi) < 0.03
    assert np.allclose(hw.iq_correct(bad, g, phi), x)
    tone = np.exp(2j * np.pi * 0.1 * np.arange(4096))
    tb = tone.real + 1j * g * (tone.imag * np.cos(phi) + tone.real * np.sin(phi))
    F = np.abs(np.fft.fft(tb))
    k = int(round(0.1 * 4096))
    assert abs(20 * np.log10(F[k] / F[-k]) - hw.image_rejection_db(g, phi)) < 1.0
    assert hw.image_rejection_db(1.0, 0.0) > 100
    z, gain = hw.agc(3 * x, 0.5)
    assert abs(np.sqrt(np.mean(np.abs(z) ** 2)) - 0.5) < 1e-9 and abs(gain - 0.5 / 3) < 0.01
    v = R.standard_normal(200000)
    for bits in (1, 2, 3, 4, 6):
        fs = hw.loading_factor(bits)
        if bits == 1:
            q = np.sign(v) * fs
        else:
            q = pipe._dequantize(pipe._quantize(v, bits, fs), bits, fs)
        snr = 10 * np.log10(np.mean(v ** 2) / np.mean((v - q) ** 2))
        assert abs(snr - hw.quantizer_snr_db(bits)) < 0.35, (bits, snr)
