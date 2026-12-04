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



class SuccessiveRefinementQuantizer:
    r"""
    Successive-refinement (embedded uniform) quantizer for a rate-limited link. A real value in $[-A, A]$ is described in *stages*: stage $0$ is a uniform mid-rise quantization with $b_0$ bits, and each later stage $i$ quantizes, with $b_i$ bits, the error left by the stages before it. Stages can be sent at different times (for instance, a coarse description at once and finer ones when the link is otherwise idle) and the decoder reconstructs from however many stages have arrived. With all stages received the result is identical to a single uniform quantizer with $b_0 + b_1 + \cdots$ bits.

    Parameters:
        stage_bits: The number of bits $b_i$ of each stage, a sequence of positive integers.

        full_scale: The amplitude $A$ covered by the first stage. Values outside $[-A, A]$ are clipped.

    Examples:
        >>> sr = komm.SuccessiveRefinementQuantizer(stage_bits=[1, 2], full_scale=1.0)
        >>> x = np.array([-0.9, -0.2, 0.3, 0.8])
        >>> coarse, fine = sr.encode(x)
        >>> coarse
        array([0, 0, 1, 1], dtype=uint32)
        >>> sr.decode([coarse])
        array([-0.5, -0.5,  0.5,  0.5])
        >>> sr.decode([coarse, fine])
        array([-0.875, -0.125,  0.375,  0.875])
    """

    def __init__(self, stage_bits, full_scale=1.0):
        self.stage_bits = [int(b) for b in stage_bits]
        if not self.stage_bits or min(self.stage_bits) < 1:
            raise ValueError("'stage_bits' must be a non-empty sequence of positive integers")
        self.full_scale = float(full_scale)

    def encode(self, input):
        r"""
        Quantizes the input in all stages.

        Parameters:
            input: The real values to describe.

        Returns:
            output: A list with one integer array per stage; stage $i$ has values in $[0 : 2^{b_i})$.
        """
        x = np.clip(np.asarray(input, np.float64), -self.full_scale, self.full_scale)
        out, scale = [], self.full_scale
        for b in self.stage_bits:
            q = _quantize(x, b, scale)
            out.append(q)
            x = x - _dequantize(q, b, scale)
            scale = scale / (1 << b)
        return out

    def decode(self, stages):
        r"""
        Reconstructs from the first stages.

        Parameters:
            stages: The integer arrays of stages $0, 1, \ldots$ received so far (a prefix of what `encode` returned).

        Returns:
            output: The reconstructed values.
        """
        y, scale = 0.0, self.full_scale
        for b, q in zip(self.stage_bits, stages):
            y = y + _dequantize(q, b, scale)
            scale = scale / (1 << b)
        return np.asarray(y, np.float64)



def noise_shaping_filter(weight, num_taps=8):
    """Feedback taps for shaped_quantize from a frequency weighting. `weight` is a non-negative array over FFT bins
    (index 0 = centre of the band) saying how much quantisation error matters at each frequency. Returns num_taps
    complex taps c[1..num_taps] of a monic filter 1 + sum c[k] z^-k whose squared response is approximately
    proportional to 1/weight, so the error is pushed to where the weight is small (e.g. frequencies the channel has
    already faded). A flat weight gives all-zero taps (plain quantisation)."""
    w = np.maximum(np.asarray(weight, np.float64), 1e-9 * float(np.max(weight)))
    r = np.fft.ifft(w)                                    # autocorrelation of a process with spectrum `weight`
    p = int(num_taps)
    R = np.array([[r[(i - j) % len(r)] for j in range(p)] for i in range(p)])
    a = np.linalg.solve(R + 1e-9 * np.eye(p) * abs(r[0]), -r[1:p + 1])
    return a


def shaped_quantize(x, num_bits, full_scale, taps):
    """Uniform quantisation of complex samples (num_bits for each of I and Q over +-full_scale) with error feedback:
    the error made on earlier samples, filtered by `taps` (from noise_shaping_filter), is added before each
    sample is quantised, so the error spectrum follows the filter instead of being flat. The total error power
    rises a little; the error at the favoured frequencies falls. Returns (I indices, Q indices), each
    0..2**num_bits-1; reconstruct with the ordinary cell centres. A Python loop: about 25 Mi per 1000 samples."""
    x = np.asarray(x, np.complex128)
    c = np.asarray(taps, np.complex128)
    p = len(c)
    L = 1 << num_bits
    e = np.zeros(p, np.complex128)                        # most recent error first
    qi = np.empty(len(x), np.uint32)
    qq = np.empty(len(x), np.uint32)
    half, step = L / 2, 2.0 * full_scale / L
    for n in range(len(x)):
        v = x[n] + (np.dot(c, e) if p else 0.0)
        a = min(max(int(np.floor(v.real / step + half)), 0), L - 1)
        b = min(max(int(np.floor(v.imag / step + half)), 0), L - 1)
        y = ((a + 0.5) - half) * step + 1j * ((b + 0.5) - half) * step
        if p:
            e[1:] = e[:-1]
            e[0] = y - v
        qi[n], qq[n] = a, b
    return qi, qq
