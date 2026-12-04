"""Unit tests for komm.mod: round trips and known values. Run with pytest."""

import numpy as np

from ._common import R, CON, kmap, kdemap, cn, rbits, komm, mod, sync, chan, coding, interf, hw, pipe, radar, meas  # noqa: E402,F401


def test_map_demap():
    for s, nb in (("bpsk", 1), ("qpsk", 2), ("qam16", 4)):
        assert CON[s][1].num_bits == nb
        b = rbits(4000 * nb)
        x = kmap(b, s)
        assert abs(np.mean(np.abs(x) ** 2) - 1) < 0.05
        assert np.array_equal((kdemap(x + cn(len(x), 1e-3), 1e-3, s) < 0).astype(np.uint8), b)
    assert np.allclose(kmap([0, 1], "bpsk"), [1, -1])
    assert np.allclose(kmap([0, 0, 1, 1], "qpsk") * np.sqrt(2), [1 + 1j, -1 - 1j])
    # LLR scale: bpsk LLR = 4*y/nv exactly; and komm's own soft output agrees with llr() for a single noise level
    assert np.allclose(kdemap(np.array([0.5]), 2.0, "bpsk"), [1.0])
    con, lab = CON["qam16"]
    y = kmap(rbits(400), "qam16") + cn(100, 0.2)
    assert np.allclose(lab.marginalize(con.posteriors(y, 0.2)), mod.llr(y, 0.2, con, lab), atol=1e-6)
    # one noise level per symbol: a symbol with huge noise carries almost nothing
    nv = np.full(100, 0.2)
    nv[::2] = 1e6
    L = mod.llr(y, nv, con, lab).reshape(100, 4)
    assert np.max(np.abs(L[::2])) < 1e-3 and np.mean(np.abs(L[1::2])) > 1


def test_differential():
    s = kmap(rbits(400), "qpsk")
    d = mod.diff_encode(s)
    assert len(d) == len(s) + 1
    assert np.allclose(mod.diff_decode(d * np.exp(1j * 1.234)), s)


def test_komm_pulse_and_filters():
    # the root-raised-cosine pulse comes from komm; komm only adds the frequency shift and low-pass used around it
    h = komm.RaisedCosinePulse(0.35).root().taps(4, (-4, 4))
    h = h / np.sqrt(np.sum(h ** 2))
    g = np.convolve(h, h)[len(h) - 1::4]              # raised cosine: zero at other symbol instants
    assert abs(g[0] - 1) < 1e-3 and np.max(np.abs(g[1:])) < 0.02
    s = kmap(rbits(400), "qpsk")
    x = np.convolve(komm.sampling_rate_expand(s, 4), h)
    y = np.convolve(x, h)[len(h) - 1::4][:len(s)]
    assert np.mean(np.abs(y - s) ** 2) < 1e-3
    lp = mod.lowpass(mod.freq_shift(np.ones(400), 0.3) + 1.0, 0.1)
    assert np.mean(np.abs(lp[100:300] - 1) ** 2) < 1e-3


def test_ofdm():
    F = (kmap(rbits(2 * 3 * 64), "qpsk")).reshape(3, 64)
    x = mod.ofdm_mod(F, 16)
    assert len(x) == 3 * 80 and abs(np.mean(np.abs(x) ** 2) - 1) < 0.2
    assert np.allclose(mod.ofdm_demod(x, 64, 16, 3), F)
    h = np.array([1, 0, 0.5j, 0, 0, -0.3])
    y = np.convolve(x, h)[:len(x)]
    Y = mod.ofdm_demod(y, 64, 16, 3)
    assert np.allclose(Y[1], F[1] * np.fft.fft(h, 64))             # multipath within the prefix: per-carrier gain
    Yb = mod.ofdm_demod(y, 64, 16, 3, back_off=4)
    assert np.allclose(np.abs(Yb[1]), np.abs(Y[1]))


def test_scfde():
    s = kmap(rbits(2 * 256 * 2), "qpsk")
    x = mod.scfde_mod(s, 256, 16)
    assert len(x) == 2 * 272
    h = np.array([1, 0.4j, 0, -0.3, 0, 0, 0.2])
    y = np.convolve(x, h)[:len(x)] + cn(len(x), 1e-3)
    e, nv = mod.scfde_demod(y, 256, 16, h, 1e-3)
    assert np.mean(np.abs(e - s) ** 2) < 0.02 and nv < 0.05
    assert np.array_equal((kdemap(e, nv, "qpsk") < 0).astype(np.uint8), (kdemap(s, 1, "qpsk") < 0).astype(np.uint8))


def test_cpm():
    b = rbits(300)
    for bt in (None, 0.5, 0.3):
        x, ph = mod.cpm_mod(b, 4, bt)
        assert len(x) == 1200 and np.allclose(np.abs(x), 1)
        d = mod.cpm_demod(np.concatenate([[1.0], x]) * np.exp(1j * 0.7), 4)
        err = np.mean((d < 0).astype(np.uint8) != b[:len(d)])
        assert err <= (0.0 if bt is None else 0.03), (bt, err)
    assert abs(meas.papr_db(mod.cpm_mod(b, 4)[0])) < 1e-9
    x1, p1 = mod.cpm_mod(b[:100], 4)
    x2, _ = mod.cpm_mod(b[100:], 4, None, p1)
    assert np.allclose(np.concatenate([x1, x2]), mod.cpm_mod(b, 4)[0])


def test_chirp_spread_hop():
    c = mod.chirp(256)
    assert np.allclose(np.abs(c), 1)
    f = np.diff(np.unwrap(np.angle(c))) / (2 * np.pi)
    assert abs(f[0] + 0.5) < 0.01 and abs(f[-1] - 0.5) < 0.01
    code = komm.LFSRSequence.maximum_length_sequence(5).polar_sequence
    s = kmap(rbits(400), "qpsk")
    x = mod.spread(s, code)
    assert len(x) == 200 * 31
    assert np.allclose(mod.despread(x, code), s)
    y = mod.despread(x + cn(len(x), 1.0), code)
    assert abs(np.mean(np.abs(y - s) ** 2) - 1 / 31) < 0.01     # processing gain
    a = mod.hop_pattern(123456789, 50, 8)
    assert np.array_equal(a, mod.hop_pattern(123456789, 50, 8)) and a.min() >= 0 and a.max() < 8
    assert not np.array_equal(a, mod.hop_pattern(123456790, 50, 8))
    t = mod.freq_shift(np.ones(64), 0.25)
    assert np.argmax(np.abs(np.fft.fft(t))) == 16
    assert np.allclose(np.concatenate([mod.freq_shift(np.ones(10), 0.1), mod.freq_shift(np.ones(10), 0.1, 10)]), mod.freq_shift(np.ones(20), 0.1))
    lp = mod.lowpass(mod.freq_shift(np.ones(400), 0.3) + 1.0, 0.1)
    assert np.mean(np.abs(lp[100:300] - 1) ** 2) < 1e-3
