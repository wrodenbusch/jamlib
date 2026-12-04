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
