"""Tests for the blocks captured from competition entries (see EXTENSIONS.md)."""
import numpy as np

import komm
from komm import coding, equalization, interference, pipe


def test_successive_refinement_matches_single_quantizer():
    rng = np.random.default_rng(1)
    x = rng.uniform(-1.2, 1.2, 5000)
    sr = komm.SuccessiveRefinementQuantizer(stage_bits=[2, 1, 3], full_scale=1.0)
    stages = sr.encode(x)
    assert [int(s.max()) < (1 << b) for s, b in zip(stages, [2, 1, 3])] == [True] * 3
    full = pipe._dequantize(pipe._quantize(x, 6, 1.0), 6, 1.0)
    assert np.allclose(sr.decode(stages), full)
    errors = [np.mean((sr.decode(stages[:k]) - np.clip(x, -1, 1)) ** 2) for k in (1, 2, 3)]
    assert errors[0] > 3 * errors[1] > 9 * errors[2]


def test_shaped_quantize_moves_error_to_low_weight():
    rng = np.random.default_rng(2)
    n = 2048
    x = 0.5 * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    weight = np.ones(256)
    weight[96:160] = 0.01  # error matters little at the band edge
    taps = pipe.noise_shaping_filter(weight, num_taps=8)
    assert np.allclose(pipe.noise_shaping_filter(np.ones(256), 8), 0, atol=1e-6)

    def weighted_error(qi, qq):
        y = pipe._dequantize(qi, 3, 2.0) + 1j * pipe._dequantize(qq, 3, 2.0)
        e = np.abs(np.fft.fft((y - x).reshape(-1, 256), axis=1)) ** 2
        return float((e * weight).sum())

    plain = weighted_error(*pipe.shaped_quantize(x, 3, 2.0, []))
    shaped = weighted_error(*pipe.shaped_quantize(x, 3, 2.0, taps))
    assert shaped < 0.75 * plain
    q0 = pipe.shaped_quantize(x, 3, 2.0, [])
    assert np.array_equal(q0[0], pipe._quantize(x.real, 3, 2.0))


def test_cancel_echoes_and_cross_copy_prior():
    rng = np.random.default_rng(3)
    s = 1.0 - 2.0 * rng.integers(0, 2, 400)
    h = np.array([0.3, 1.0, 0.0, 0.6j])
    r = np.convolve(s, h)[:400]
    clean, keep = equalization.cancel_echoes(r, h, s)
    assert keep == 1
    assert np.allclose(clean[1:], s[:-1])
    untouched, _ = equalization.cancel_echoes(r, h, np.zeros(400))
    assert np.allclose(untouched, r)
    llr = np.array([[1.0, -2.0], [0.5, 4.0], [-1.0, 1.0]])
    prior = equalization.cross_copy_prior(llr)
    assert np.allclose(prior, [[-0.5, 5.0], [0.0, -1.0], [1.5, 2.0]])
    assert np.allclose(equalization.soft_bpsk([0.0, 100.0, -100.0]), [0.0, 1.0, -1.0])


def test_gap_detection():
    rng = np.random.default_rng(4)
    blocks = rng.standard_normal((6, 1000)) + 1j * rng.standard_normal((6, 1000))
    noise = blocks[0].copy()
    blocks[:, 300:340] *= 0.05
    start, depth = interference.find_gap(np.abs(blocks) ** 2, 40)
    assert abs(start - 300) <= 2 and depth > 0.9
    assert interference.gap_depth(blocks[2], start, 40) > 0.9
    assert abs(interference.gap_depth(noise, start, 40)) < 0.5
    wrapped = np.roll(blocks, -310, axis=1)  # gap straddles the block edge
    start2, depth2 = interference.find_gap(np.abs(wrapped) ** 2, 40)
    assert abs(start2 - 990) <= 2 and depth2 > 0.9


def test_chunks_round_trip_and_rejection():
    rng = np.random.default_rng(5)
    bits = rng.integers(0, 2, 1000).astype(np.uint8)
    rows = coding.chunks_encode(bits, 96)
    assert rows.shape == (11, 8 + 96 + 16)
    asm = komm.ChunkAssembler(1000, 96)
    bad = rows[3].copy()
    bad[20] ^= 1
    assert asm.add(bad) is None
    for i in (5, 0, 10, 1, 2, 4, 6, 7, 8, 9):
        assert asm.add(rows[i]) == i
    assert not asm.complete and list(asm.missing()) == [3]
    assert asm.add(rows[3]) == 3 and asm.complete
    assert np.array_equal(asm.message(), bits)
