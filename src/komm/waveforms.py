"""Waveforms that komm does not provide, and soft demapping with a different noise level per symbol.

Constellations, labelings and pulses come from komm, e.g.
    con, lab = komm.PSKConstellation(4, phase_offset=1/8), komm.ReflectedLabeling(2)
    symbols = con.indices_to_symbols(lab.bits_to_indices(bits));  soft = lab.marginalize(con.posteriors(received, noise_power))
komm's soft bits follow the same convention as komm (positive = 0 more likely)."""
import numpy as np


def llr(symbols, noise_power, constellation, labeling):
    """Soft bits for symbols whose noise level differs from symbol to symbol (after an equaliser, on OFDM
    subcarriers, under an interferer). komm's `posteriors` takes one noise power for the whole array; this takes
    `noise_power` as a scalar or one value per symbol. `constellation` and `labeling` are komm objects (or an array of
    points and a matrix of bit labels, one row per point). Exact log-sum over the points. Returns
    len(symbols) * bits-per-symbol values, positive when 0 is more likely. Cost: about 0.15 Mi per 1000 QPSK symbols."""
    pts = np.asarray(constellation.matrix if hasattr(constellation, "matrix") else constellation, np.complex128).ravel()
    lab = np.asarray(labeling.matrix if hasattr(labeling, "matrix") else labeling, np.uint8)
    s = np.asarray(symbols, np.complex128).ravel()
    nv = np.maximum(np.broadcast_to(np.asarray(noise_power, np.float64), s.shape), 1e-12)
    m = -np.abs(s[:, None] - pts[None, :]) ** 2 / nv[:, None]
    out = np.empty((len(s), lab.shape[1]))
    for b in range(lab.shape[1]):
        z, o = m[:, lab[:, b] == 0], m[:, lab[:, b] == 1]
        mz, mo = z.max(1), o.max(1)
        out[:, b] = mz + np.log(np.exp(z - mz[:, None]).sum(1)) - mo - np.log(np.exp(o - mo[:, None]).sum(1))
    return out.ravel()


def diff_encode(symbols, start=1.0 + 0j):
    """Differential encoding: out[n] = out[n-1] * symbols[n] (out[-1] = start). Returns len(symbols)+1 symbols, the first
    being the reference `start`. Use with PSK symbols. Cost: negligible."""
    return np.concatenate([[start], start * np.cumprod(np.asarray(symbols, np.complex128))])


def diff_decode(received):
    """Inverse of diff_encode on received samples: out[n] = received[n+1] * conj(received[n]). A constant unknown phase
    cancels; noise roughly doubles; the result is scaled by |channel|^2. Cost: negligible."""
    received = np.asarray(received, np.complex128)
    return received[1:] * np.conj(received[:-1])


def ofdm_mod(freq, cyclic_prefix):
    """OFDM modulator. freq: array (num_symbols, fft_size) of subcarrier values in FFT order (index 0 = centre of the band,
    indices above fft_size/2 are negative frequencies); unused carriers are zeros. Returns num_symbols*(fft_size+cyclic_prefix) samples,
    each symbol preceded by a cyclic prefix of cyclic_prefix samples. Scaled so a fully loaded unit-power grid gives
    unit-power samples; the peak-to-average ratio is high. Cost: about 0.05 Mi per 1024-point symbol."""
    freq = np.atleast_2d(np.asarray(freq, np.complex128))
    fft_size = freq.shape[1]
    t = np.fft.ifft(freq, axis=1) * np.sqrt(fft_size)
    return np.concatenate([t[:, fft_size - cyclic_prefix:], t], 1).ravel() if cyclic_prefix else t.ravel()


def ofdm_demod(x, fft_size, cyclic_prefix, num_symbols, back_off=0):
    """Inverse of ofdm_mod: x must start at the first sample of the first cyclic prefix. back_off moves each FFT
    window that many samples early into its prefix (the result then carries a known linear phase across carriers,
    which a channel estimate made the same way absorbs). Returns (num_symbols, fft_size)."""
    x = np.asarray(x, np.complex128)[:num_symbols * (fft_size + cyclic_prefix)].reshape(num_symbols, fft_size + cyclic_prefix)
    return np.fft.fft(x[:, cyclic_prefix - back_off:cyclic_prefix - back_off + fft_size], axis=1) / np.sqrt(fft_size)


def scfde_mod(symbols, block_size, cyclic_prefix):
    """Single-carrier blocks with cyclic prefix: cuts symbols into rows of block_size symbols and prefixes each with its own
    last cyclic_prefix symbols. len(symbols) must be a multiple of block_size. Peak-to-average ratio is that of the symbols."""
    s = np.asarray(symbols, np.complex128).reshape(-1, block_size)
    return np.concatenate([s[:, block_size - cyclic_prefix:], s], 1).ravel() if cyclic_prefix else s.ravel()


def scfde_demod(x, block_size, cyclic_prefix, h, noise_power):
    """Receive scfde_mod blocks through a channel with impulse response h (taps, first tap aligned with x[0] being
    the first prefix sample): removes the prefix, equalises each block in the frequency domain (MMSE) and returns
    (symbols, noise_var_after) where noise_var_after is the residual noise+distortion variance per symbol for
    unit-power symbols. len(h) should not exceed cyclic_prefix+1. Cost: about 0.1 Mi per 1024-symbol block."""
    x = np.asarray(x, np.complex128)
    n = len(x) // (block_size + cyclic_prefix)
    Y = np.fft.fft(x[:n * (block_size + cyclic_prefix)].reshape(n, block_size + cyclic_prefix)[:, cyclic_prefix:], axis=1)
    H = np.fft.fft(np.asarray(h, np.complex128), block_size)
    W = np.conj(H) / (np.abs(H) ** 2 + noise_power)
    g = float(np.mean((W * H).real))                       # bias of the MMSE estimate
    s = np.fft.ifft(Y * W, axis=1) / max(g, 1e-9)
    return s.ravel(), max(1.0 / max(g, 1e-9) - 1.0, 1e-6)


def cpm_mod(bits, samples_per_symbol=4, bt=None, phase0=0.0):
    """Constant-envelope modulation with modulation index 1/2. bt=None gives MSK (phase moves +-90 degrees linearly
    over each bit; bit 0 = +90); bt=0.3 or 0.5 gives GMSK (the frequency pulse is smoothed by a Gaussian filter of
    that bandwidth-time product, which narrows the spectrum and smears each bit over its neighbours). Returns
    (samples of magnitude exactly 1, end_phase); len = len(bits)*samples_per_symbol. Cost: negligible."""
    d = np.repeat(1.0 - 2.0 * np.asarray(bits, np.float64), samples_per_symbol)
    if bt:
        t = np.arange(-2 * samples_per_symbol, 2 * samples_per_symbol + 1) / samples_per_symbol
        sg = np.sqrt(np.log(2)) / (2 * np.pi * bt)
        g = np.exp(-t ** 2 / (2 * sg ** 2))
        d = np.convolve(d, g / g.sum(), "same")
    ph = phase0 + np.cumsum(d) * (np.pi / 2 / samples_per_symbol)
    return np.exp(1j * ph), float(ph[-1]) if len(ph) else phase0


def cpm_demod(x, samples_per_symbol=4):
    """Non-coherent demodulator for cpm_mod: the phase advance over each bit period, scaled by the signal power.
    Returns one soft value per bit (positive = 0) for the bits that fit; needs no carrier phase, tolerates a small
    frequency error, and loses about 3 dB or more against coherent detection. The scale is not a true LLR: divide
    by the noise variance (and by 1 for unit amplitude) before feeding a decoder. Cost: negligible."""
    x = np.asarray(x, np.complex128)
    n = (len(x) - 1) // samples_per_symbol
    z = x[samples_per_symbol:n * samples_per_symbol + 1:samples_per_symbol] * np.conj(x[0:n * samples_per_symbol:samples_per_symbol])
    return z.imag * 2.0


def chirp(n, f0=-0.5, f1=0.5):
    """Linear frequency sweep of n unit-magnitude samples from f0 to f1 cycles/sample."""
    t = np.arange(n)
    return np.exp(2j * np.pi * (f0 * t + (f1 - f0) * t * t / (2.0 * n)))


def spread(symbols, code):
    """Direct-sequence spreading: every symbol is multiplied by the whole chip sequence `code`. Returns
    len(symbols)*len(code) samples. Energy per symbol grows by sum(|code|^2)."""
    return (np.asarray(symbols, np.complex128)[:, None] * np.asarray(code)[None, :]).ravel()


def despread(x, code):
    """Inverse of spread for chip-aligned x: correlates each len(code) samples with the code and divides by its
    energy. Returns one value per symbol; white noise of variance v per chip becomes v / sum(|code|^2)."""
    c = np.asarray(code)
    n = len(x) // len(c)
    return (np.asarray(x, np.complex128)[:n * len(c)].reshape(n, len(c)) @ np.conj(c)) / float(np.sum(np.abs(c) ** 2))


def hop_pattern(key, num_hops, num_channels, tag=0):
    """A reproducible pseudo-random sequence of num_hops channel numbers in 0..num_channels-1 derived from an integer key
    (both of your nodes get the same list from the same key and tag)."""
    return np.random.default_rng([int(key) % (2 ** 63), int(tag), 77]).integers(0, num_channels, num_hops)


def freq_shift(x, f, n0=0):
    """Multiply by exp(2j*pi*f*(n0+n)): moves the signal up by f cycles/sample. n0 keeps the phase continuous
    across consecutive pieces."""
    return np.asarray(x) * np.exp(2j * np.pi * f * (n0 + np.arange(len(x))))


def lowpass(x, cutoff, num_taps=63):
    """Windowed-sinc low-pass FIR filter (same length out, delay compensated); cutoff is the one-sided bandwidth
    in cycles/sample (0..0.5). Use after freq_shift to select a sub-band."""
    t = np.arange(num_taps) - (num_taps - 1) / 2
    h = 2 * cutoff * np.sinc(2 * cutoff * t) * np.hamming(num_taps)
    return np.convolve(np.asarray(x), h / h.sum(), "same")
