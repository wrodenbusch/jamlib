"""Coping with other emitters and with noise that is not white."""
import numpy as np


def robust_level(x):
    """RMS level of the steady part of x, from the median magnitude (so a few huge samples do not inflate it).
    Equals the true RMS for complex Gaussian noise."""
    return float(np.median(np.abs(x)) / 0.8326)


def blank_impulses(x, k=4.0, level=None):
    """Set to zero every sample whose magnitude exceeds k times the robust level. Returns (y, mask) with mask True
    where a sample was removed. Removed samples carry no information: give their symbols zero confidence."""
    x = np.asarray(x, np.complex128)
    lv = robust_level(x) if level is None else level
    m = np.abs(x) > k * lv
    y = x.copy()
    y[m] = 0
    return y, m


def clip_impulses(x, k=4.0, level=None):
    """Limit every sample's magnitude to k times the robust level, keeping its phase. Returns (y, mask)."""
    x = np.asarray(x, np.complex128)
    lv = robust_level(x) if level is None else level
    a = np.abs(x)
    m = a > k * lv
    y = x.copy()
    y[m] *= k * lv / a[m]
    return y, m


def find_tones(x, fft_size=None, k=12.0):
    """Narrowband emitters: FFT bins whose power exceeds k times the median bin power. Returns (bins, freqs) with
    freqs in cycles/sample (-0.5..0.5). A tone between two bins shows up in both and leaks into neighbours."""
    x = np.asarray(x, np.complex128)
    fft_size = fft_size or len(x)
    P = np.abs(np.fft.fft(x * np.hanning(len(x)), fft_size)) ** 2
    b = np.nonzero(P > k * np.median(P))[0]
    f = b / fft_size
    return b, np.where(f >= 0.5, f - 1.0, f)


def excise(x, k=12.0, widen=1):
    """Frequency-domain excision: transforms the whole of x, zeroes every bin (and `widen` neighbours each side)
    whose power exceeds k times the median, and transforms back. Removes strong narrowband emitters together with
    the slice of your own signal at those frequencies. Returns (y, fraction_of_band_removed)."""
    x = np.asarray(x, np.complex128)
    X = np.fft.fft(x)
    P = np.abs(X) ** 2
    m = P > k * np.median(P)
    for s in range(1, widen + 1):
        m = m | np.roll(m, s) | np.roll(m, -s)
    X[m] = 0
    return np.fft.ifft(X), float(m.mean())


def notch(x, freq, width=0.01):
    """Remove one known frequency: subtracts the least-squares fit of a complex tone at `freq` cycles/sample over
    sliding windows of about 1/width samples. Returns y. Narrower width removes less of your own signal but
    follows a drifting or modulated emitter less well."""
    x = np.asarray(x, np.complex128)
    n = np.arange(len(x))
    c = np.exp(-2j * np.pi * freq * n)
    L = max(int(1.0 / width), 4)
    ker = np.ones(L) / L
    a = np.convolve(x * c, ker, "same")
    return x - a * np.conj(c)


def energy_detect(x, noise_power, factor=2.0):
    """Is someone on the air? Returns (busy, power): mean power of x and whether it exceeds factor*noise_power.
    Over N samples of noise alone the measured power varies by about 1/sqrt(N) of itself."""
    p = float(np.mean(np.abs(x) ** 2))
    return p > factor * noise_power, p


def busy_map(x, noise_power, win=50, factor=2.0):
    """Occupancy within a block: mean power in consecutive windows of `win` samples compared with
    factor*noise_power. Returns (busy flags, powers), one per window."""
    x = np.asarray(x, np.complex128)
    n = len(x) // win
    p = np.mean(np.abs(x[:n * win].reshape(n, win)) ** 2, 1)
    return p > factor * noise_power, p


class ListenBeforeTalk:
    """Bookkeeping for polite access. Feed it what your transmitter's antenna heard each block:
    update(heard) -> True when the band has been idle for a randomly drawn number of consecutive blocks
    (between idle_min and idle_min + window - 1; the draw is renewed after each busy block, and the window doubles
    up to max_window each time note_collision() is called and resets on note_success()).
    busy_run / idle_run give the current run lengths in blocks."""

    def __init__(self, noise_power, factor=2.0, idle_min=1, window=4, max_window=32, seed=0):
        self.np_, self.factor = noise_power, factor
        self.idle_min, self.w0, self.wmax = idle_min, window, max_window
        self.w = window
        self.r = np.random.default_rng([int(seed) % (2 ** 63), 41])
        self.idle_run = 0
        self.busy_run = 0
        self._draw()

    def _draw(self):
        self.need = self.idle_min + int(self.r.integers(0, self.w))

    def update(self, heard):
        busy, _ = energy_detect(heard, self.np_, self.factor)
        if busy:
            self.busy_run += 1
            if self.idle_run:
                self._draw()
            self.idle_run = 0
        else:
            self.idle_run += 1
            self.busy_run = 0
        return self.idle_run >= self.need

    def note_collision(self):
        self.w = min(2 * self.w, self.wmax)
        self._draw()

    def note_success(self):
        self.w = self.w0
        self._draw()


def pulse_train(power, min_period, max_period):
    """Find a periodic pulse train in a power trace (one value per sample or per window, e.g. |x|^2 over several
    blocks). Returns (period, phase, duty, strength): the period in trace samples with the strongest
    autocorrelation in [min_period, max_period], the offset of the pulse start within the period, the fraction of
    the period the pulse is on, and the autocorrelation peak relative to zero lag (near 1 = clearly periodic,
    near 0 = nothing found). Needs at least three periods of trace."""
    p = np.asarray(power, np.float64)
    q = p - p.mean()
    fft_size = 1 << int(np.ceil(np.log2(2 * len(q))))
    ac = np.fft.irfft(np.abs(np.fft.rfft(q, fft_size)) ** 2)[:len(q)]
    lo, hi = int(min_period), min(int(max_period), len(q) - 1)
    if hi <= lo or ac[0] <= 0:
        return None, 0, 0.0, 0.0
    norm = ac[lo:hi + 1] / (len(q) - np.arange(lo, hi + 1)) * len(q)      # unbiased
    T = lo + int(np.argmax(norm))
    n = (len(p) // T) * T
    prof = p[:n].reshape(-1, T).mean(0)
    on = prof > 0.5 * (prof.max() + np.median(prof))
    start = int(np.argmax(on & ~np.roll(on, 1))) if on.any() and not on.all() else 0
    return T, start, float(on.mean()), float(norm.max() / ac[0])


def cancel(x, reference, num_taps=8, lead=0):
    """Subtract a known waveform that arrives through an unknown short channel: fits num_taps taps (least squares)
    so that reference, delayed by -lead..num_taps-1-lead samples, best explains x, and removes it. reference must be aligned with
    x and of the same length. Returns (residual, taps, removed_fraction) with removed_fraction the share of x's
    power that was explained. Whatever in x is correlated with reference is removed with it.
    Cost: about 1 Mi per 1000 samples at 8 taps."""
    x = np.asarray(x, np.complex128)
    reference = np.asarray(reference, np.complex128)
    pad = np.concatenate([np.zeros(num_taps), reference, np.zeros(num_taps)])
    A = np.stack([pad[num_taps - (k - lead):num_taps - (k - lead) + len(x)] for k in range(num_taps)], 1)
    G = A.conj().T @ A
    G += 1e-6 * float(np.trace(G).real + 1e-12) / num_taps * np.eye(num_taps)
    h = np.linalg.solve(G, A.conj().T @ x)
    y = x - A @ h
    px = float(np.sum(np.abs(x) ** 2))
    return y, h, (1.0 - float(np.sum(np.abs(y) ** 2)) / px) if px > 0 else 0.0



def find_gap(power_blocks, gap_length):
    """Learn where a transmitter leaves a regular silent gap. power_blocks: array (num_blocks, block_length) of
    |sample|^2, one row per block in which the transmitter was on the air, all aligned the same way. Returns
    (start, depth): the start (cyclic, within the block) of the gap_length-sample window with the least average
    power, and depth = 1 - (power in that window) / (power elsewhere), 0 for no gap and near 1 for a silent one."""
    p = np.atleast_2d(np.asarray(power_blocks, np.float64)).mean(0)
    n = len(p)
    c = np.concatenate([[0.0], np.cumsum(np.concatenate([p, p[:gap_length]]))])
    win = c[gap_length:gap_length + n] - c[:n]
    k = int(np.argmin(win))
    rest = (p.sum() - win[k]) / max(n - gap_length, 1)
    return k, float(1.0 - (win[k] / gap_length) / max(rest, 1e-12))


def gap_depth(x, start, gap_length):
    """Test one block for a known gap: 1 - (average power in the cyclic window start..start+gap_length) / (average
    power in the rest of the block). A structured signal that keeps a guard gap there scores near the depth found
    by find_gap; noise-like energy without that structure scores near 0."""
    p = np.abs(np.asarray(x)) ** 2
    n = len(p)
    idx = (start + np.arange(gap_length)) % n
    inside = float(p[idx].sum())
    rest = (float(p.sum()) - inside) / max(n - gap_length, 1)
    return float(1.0 - (inside / gap_length) / max(rest, 1e-12))
