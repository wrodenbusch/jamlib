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
