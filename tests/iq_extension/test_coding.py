"""Unit tests for komm.coding: round trips and known values. Run with pytest."""

import numpy as np

from ._common import R, CON, kmap, kdemap, cn, rbits, komm, mod, sync, chan, coding, interf, hw, pipe, radar, meas  # noqa: E402,F401


def test_crc_rep_interleave():
    b = rbits(160)
    c = coding.crc_append(b)
    assert len(c) == 192 and coding.crc_ok(c)
    c[5] ^= 1
    assert not coding.crc_ok(c)
    p = coding.interleaver(100, 4)
    assert sorted(p) == list(range(100)) and np.array_equal(p, coding.interleaver(100, 4))
    x = R.standard_normal(100)
    assert np.allclose(coding.deinterleave(x[p], p), x)
    acc = coding.soft_combine(np.zeros(3), np.array([0, 0, 2]), np.array([1.0, 2.0, 5.0]))
    assert np.allclose(acc, [3, 0, 5])


def test_komm_convolutional_with_komm():
    # komm's convolutional code and soft Viterbi decoder behind komm's interleaver and soft combining
    code = komm.TerminatedConvolutionalCode(komm.ConvolutionalCode([[0o133, 0o171]]), 600, mode="zero-termination")
    dec = komm.ViterbiDecoder(code, input_type="soft")
    b = rbits(600)
    c = code.encode(b)
    perm = coding.interleaver(len(c), 2)
    nv = 1 / (2 * 0.5 * 10 ** 0.4)                                               # Eb/N0 = 4 dB
    y = (1 - 2.0 * c[perm]) + np.sqrt(nv) * R.standard_normal(len(c))
    L = coding.deinterleave(2 * y / nv, perm)
    assert np.mean(dec.decode(L) != b) < 0.005 and np.mean((L < 0) != c) > 0.03


def test_ldpc():
    for k, rate in ((2048, 0.5), (1000, 0.75), (2048, 0.25)):
        L = coding.LDPCCode(k, rate, seed=3)
        assert L.n == round(k / rate)
        b = rbits(k)
        c = L.encode(b)
        assert len(c) == L.n and np.array_equal(c[:k], b)
        cc = np.concatenate([c, [0]])
        assert not (cc[L.E].sum(1) & 1).any()                                    # every parity check holds
        L2 = coding.LDPCCode(k, rate, seed=3)
        assert np.array_equal(L2.encode(b), c)                                   # reproducible
        nv = 1 / (2 * rate * 10 ** 0.3)                                          # Eb/N0 = 3 dB
        y = (1 - 2.0 * c) + np.sqrt(nv) * R.standard_normal(len(c))
        d, ok = L.decode(2 * y / nv, 60, stop=lambda m: np.array_equal(m, b))
        assert ok and np.array_equal(d, b), (k, rate)
        d, ok = L.decode(0.05 * R.standard_normal(L.n), 10)
        assert not ok
    L = coding.LDPCCode(2048, 0.5)
    b = rbits(2048)
    c = L.encode(b)
    llr = 6.0 * (1 - 2.0 * c)
    llr[2048 + R.permutation(2048)[:600]] = 0                                    # some parity never received
    d, ok = L.decode(llr, 40)
    assert ok and np.array_equal(d, b)


def test_incremental():
    k = 2048 + 32
    b = coding.crc_append(rbits(2048))
    tx = coding.IncrementalRedundancy(k, 0.2, seed=5)
    rx = coding.IncrementalRedundancy(k, 0.2, seed=5)
    c = tx.encode(b)
    assert np.array_equal(tx.positions(0, k), np.arange(k))                      # message bits go first
    assert sorted(tx.positions(0, tx.n)) == list(range(tx.n))
    assert np.array_equal(tx.positions(tx.n, 5), tx.positions(0, 5))             # then it wraps
    nv, pos, sent = 1.0, 0, None
    for _ in range(40):
        p = tx.positions(pos, 500)
        rx.add(pos, 2 * ((1 - 2.0 * c[p]) + np.sqrt(nv) * R.standard_normal(500)) / nv)
        pos += 500
        if pos >= k:
            d, ok = rx.decode(40, stop=coding.crc_ok)
            if ok and coding.crc_ok(d):
                sent = pos
                break
    assert sent is not None and np.array_equal(d, b)
    assert 0.25 < k / sent < 0.5, k / sent                                       # capacity here is about 0.49
    assert abs(rx.received_rate() - k / min(sent, rx.n)) < 1e-9
