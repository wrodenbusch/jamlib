"""Squeezing numbers into few num_bits (for a narrow link between the antenna and the decoder)."""
import numpy as np


def pack_ints(v, num_bits):
    """Pack non-negative integers (< 2**num_bits each) into bytes, `num_bits` num_bits per value, big-endian, zero padded to a
    whole byte. len = ceil(len(v)*num_bits/8)."""
    v = np.asarray(v, np.uint32)
    b = ((v[:, None] >> np.arange(num_bits - 1, -1, -1)[None, :]) & 1).astype(np.uint8)
    return np.packbits(b.ravel()).tobytes()


def unpack_ints(data, num_bits, n):
    """Inverse of pack_ints: the first n values."""
    b = np.unpackbits(np.frombuffer(bytes(data), np.uint8))[:n * num_bits].reshape(n, num_bits).astype(np.uint32)
    return (b << np.arange(num_bits - 1, -1, -1)[None, :]).sum(1)


def _quantize(x, num_bits, full_scale):
    """Uniform mid-rise quantiser of real values to integers 0..2**num_bits-1 over [-full_scale, full_scale]
    (values outside are clipped). With num_bits=1 this is the sign."""
    L = 1 << num_bits
    q = np.floor((np.asarray(x, np.float64) / full_scale + 1.0) * (L / 2))
    return np.clip(q, 0, L - 1).astype(np.uint32)


def _dequantize(q, num_bits, full_scale):
    """Reconstruction values (cell centres) for _quantize()."""
    L = 1 << num_bits
    return ((np.asarray(q, np.float64) + 0.5) * (2.0 / L) - 1.0) * full_scale


def lloyd_max(samples, levels, num_iterations=30):
    """Design a scalar quantiser with `levels` output values that minimises mean squared error on the given
    sample values (Lloyd's algorithm). Returns (edges, centres): levels-1 decision thresholds and `levels`
    reconstruction values, both ascending. Use with quantize_table / centres[index]."""
    s = np.sort(np.asarray(samples, np.float64))
    c = np.quantile(s, (np.arange(levels) + 0.5) / levels)
    for _ in range(num_iterations):
        e = 0.5 * (c[1:] + c[:-1])
        idx = np.searchsorted(e, s)
        sums = np.bincount(idx, weights=s, minlength=levels)
        cnt = np.bincount(idx, minlength=levels)
        c = np.where(cnt > 0, sums / np.maximum(cnt, 1), c)
    return 0.5 * (c[1:] + c[:-1]), c


def quantize_table(x, edges):
    """Index of the cell of each value for thresholds `edges` (from lloyd_max): integers 0..len(edges)."""
    return np.searchsorted(edges, np.asarray(x, np.float64)).astype(np.uint32)


def bfp_pack(x, num_bits):
    """Block floating point for complex samples: one shared 8-bit exponent for the whole array (set by its largest
    component), then `num_bits` num_bits for each I and each Q. Returns bytes of length 1 + ceil(2*len(x)*num_bits/8).
    One large sample costs every other sample resolution."""
    x = np.asarray(x, np.complex128)
    v = np.stack([x.real, x.imag], 1).ravel()
    m = float(np.max(np.abs(v))) if len(v) else 0.0
    e = int(np.clip(np.ceil(np.log2(m)) if m > 0 else -64, -64, 63))
    return bytes([e + 64]) + pack_ints(_quantize(v, num_bits, 2.0 ** e), num_bits)


def bfp_unpack(data, num_bits, n):
    """Inverse of bfp_pack for n complex samples."""
    e = data[0] - 64
    v = _dequantize(unpack_ints(data[1:], num_bits, 2 * n), num_bits, 2.0 ** e).reshape(n, 2)
    return v[:, 0] + 1j * v[:, 1]


def pack_soft(llr, num_bits, full_scale):
    """Soft num_bits -> bytes at `num_bits` num_bits each (uniform over +-full_scale)."""
    return pack_ints(_quantize(llr, num_bits, full_scale), num_bits)


def unpack_soft(data, num_bits, full_scale, n):
    """Inverse of pack_soft."""
    return _dequantize(unpack_ints(data, num_bits, n), num_bits, full_scale)


def capacity(nbytes, num_bits):
    """How many values of `num_bits` num_bits fit in nbytes."""
    return (nbytes * 8) // num_bits

