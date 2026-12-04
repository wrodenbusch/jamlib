"""Unit tests for komm.pipe: round trips and known values. Run with pytest."""

import numpy as np

from ._common import R, CON, kmap, kdemap, cn, rbits, komm, mod, sync, chan, coding, interf, hw, pipe, radar, meas  # noqa: E402,F401


def test_packing():
    v = R.integers(0, 32, 101)
    d = pipe.pack_ints(v, 5)
    assert len(d) == (101 * 5 + 7) // 8 and np.array_equal(pipe.unpack_ints(d, 5, 101), v)
    assert pipe.pack_ints([1, 0, 1, 1, 0, 0, 0, 1], 1) == bytes([0b10110001])
    assert pipe.capacity(256, 3) == 682
    x = np.array([-2.0, -0.99, -0.01, 0.01, 0.6, 5.0])
    q = pipe._quantize(x, 2, 1.0)
    assert np.array_equal(q, [0, 0, 1, 2, 3, 3])
    assert np.allclose(pipe._dequantize(q, 2, 1.0), [-0.75, -0.75, -0.25, 0.25, 0.75, 0.75])
    llr = np.clip(R.standard_normal(300) * 3, -7.99, 7.99)
    back = pipe.unpack_soft(pipe.pack_soft(llr, 4, 8.0), 4, 8.0, 300)
    assert np.max(np.abs(back - llr)) <= 0.5 + 1e-9
    s = R.standard_normal(50000)
    e, c = pipe.lloyd_max(s, 4)
    assert np.allclose(c, [-1.51, -0.4528, 0.4528, 1.51], atol=0.05) and np.allclose(e, [-0.9816, 0, 0.9816], atol=0.05)
    i = pipe.quantize_table(s, e)
    assert i.max() == 3 and abs(10 * np.log10(1 / np.mean((s - c[i]) ** 2)) - 9.3) < 0.2
    z = cn(125, 0.3)
    dd = pipe.bfp_pack(z, 6)
    assert len(dd) == 1 + (2 * 125 * 6 + 7) // 8
    zz = pipe.bfp_unpack(dd, 6, 125)
    assert 10 * np.log10(np.mean(np.abs(z) ** 2) / np.mean(np.abs(z - zz) ** 2)) > 20
    assert np.max(np.abs(pipe.bfp_unpack(pipe.bfp_pack(z * 1000, 6), 6, 125) - z * 1000)) < 1000 * np.max(np.abs(z)) / 16
