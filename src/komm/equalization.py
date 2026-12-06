"""Channel estimation, equalisation and tracking. A channel here is a tap vector h with y[n] = sum_k h[k] x[n-k]."""
import numpy as np


def estimate_taps(received, reference, num_taps, ridge=1e-3):
    """Least-squares estimate of num_taps channel taps from a known sequence. received[n] must be aligned so that received[0] is
    where reference[0] arrives through tap 0; only samples num_taps-1 .. len(reference)-1 are used (those that depend on known
    samples alone). Returns (h, noise_power): taps and the residual power per sample (noise plus anything the model
    does not explain). Needs len(reference) well above 2*num_taps. Cost: about 1 Mi for 128 samples and 32 taps."""
    reference = np.asarray(reference, np.complex128)
    received = np.asarray(received, np.complex128)
    n = np.arange(num_taps - 1, len(reference))
    A = reference[n[:, None] - np.arange(num_taps)[None, :]]
    G = A.conj().T @ A
    G += ridge * float(np.trace(G).real) / num_taps * np.eye(num_taps)
    h = np.linalg.solve(G, A.conj().T @ received[n])
    e = received[n] - A @ h
    return h, float(np.mean(np.abs(e) ** 2))


def estimate_taps_masked(received, reference, num_taps, valid, ridge=1e-3):
    """Least-squares estimate of num_taps channel taps from a known sequence when some received samples are unusable.
    As estimate_taps (same alignment, same samples considered), but only the received samples whose entry in `valid`
    is True enter the fit (e.g. the complement of a blanker's mask), so removed samples neither shrink the taps
    nor count as noise. Returns (h, noise_power) with noise_power the residual power per used sample. The fewer
    samples are left, the noisier the taps (error power about noise_power * num_taps / samples_used); with no
    usable sample it returns zero taps and noise_power = inf. Cost: as estimate_taps."""
    reference = np.asarray(reference, np.complex128)
    received = np.asarray(received, np.complex128)
    n = np.arange(num_taps - 1, len(reference))
    n = n[np.asarray(valid, bool)[n]]
    if len(n) == 0:
        return np.zeros(num_taps, np.complex128), float("inf")
    A = reference[n[:, None] - np.arange(num_taps)[None, :]]
    G = A.conj().T @ A
    G += ridge * float(np.trace(G).real) / num_taps * np.eye(num_taps)
    h = np.linalg.solve(G, A.conj().T @ received[n])
    e = received[n] - A @ h
    return h, float(np.mean(np.abs(e) ** 2))


def estimate_taps_around_peak(received, reference, num_taps, precursor, peak=None, valid=None, ridge=1e-3):
    """Least-squares channel taps in a window placed around the strongest path instead of at the first one. Finds the
    position `peak` where |correlation of received with reference| is largest (or takes `peak` as given, e.g. a lag
    accumulated over many frames), starts the window `precursor` samples before it (at 0 if the peak is nearer the
    beginning than that) and fits num_taps taps there as estimate_taps does (as estimate_taps_masked if `valid`, one
    bool per received sample, is given). Returns (start, h, noise_power): received[start] is where reference[0]
    arrives through h[0], and the strongest path is h[peak - start] (= h[precursor] unless the window was stopped
    at 0). Paths up to `precursor` samples earlier than the strongest one and up to num_taps-1-precursor later are
    modelled; anything outside counts as noise, and every tap of the window that holds no path still adds its
    share of estimation noise (about noise_power/len(reference) each), so precursor and num_taps are worth no more
    than the echo spread. The strongest path is found from the plain correlation: a carrier offset above about
    0.2/len(reference) cycles/sample, or noise so strong that the peak itself is lost (correlation gain is
    len(reference)), puts the window in the wrong place with no warning; when two paths are nearly equal the
    choice between them can change from one reception to the next, which moves `start` (and the taps with it) by
    their separation. Cost: one direct correlation, len(received)*len(reference) multiplications, unless `peak`
    is given, plus estimate_taps. Related: window_taps chooses a window after a wide estimate has been made (this
    places it before the fit, so the fit itself has fewer unknowns); estimate_taps_sparse fits isolated paths
    instead of a contiguous window."""
    received = np.asarray(received, np.complex128)
    reference = np.asarray(reference, np.complex128)
    if peak is None:
        if len(received) < len(reference):
            raise ValueError(f"received has {len(received)} samples, fewer than the reference's {len(reference)}")
        peak = int(np.argmax(np.abs(np.correlate(received, reference, "valid"))))
    start = max(0, int(peak) - int(precursor))
    if len(received) < start + len(reference):
        raise ValueError(f"received has {len(received)} samples, the window needs {start + len(reference)}")
    if valid is None:
        h, noise_power = estimate_taps(received[start:], reference, num_taps, ridge)
    else:
        h, noise_power = estimate_taps_masked(received[start:], reference, num_taps, np.asarray(valid, bool)[start:], ridge)
    return start, h, noise_power


def estimate_taps_sparse(received, reference, num_taps, max_paths=8, floor=0.3):
    """Least-squares estimate of a channel that has only a few paths somewhere within num_taps, from a known sequence
    (same alignment as estimate_taps). The lags are chosen first and only those are fitted: the lag whose reference
    copy correlates best with what is still unexplained is added, all chosen lags are refitted, and this repeats until
    max_paths lags are in or the best remaining correlation falls below floor * the first one. The final fit uses the
    samples from the last chosen lag to len(reference)-1. Returns (h, noise_power): num_taps taps, zero off the chosen
    lags, and the residual power per sample corrected for the number of fitted gains. With K paths the tap error power
    is about noise_power * K / samples instead of noise_power * num_taps / samples, and it still works when
    len(reference) is below 2*num_taps, where estimate_taps does not (it needs len(reference) - num_taps well above
    max_paths). A path weaker than floor * the strongest, and every path beyond max_paths, is left out and counted as
    noise, so on a channel with many comparable taps it is worse than estimate_taps. An all-zero input gives zero taps
    and noise_power 0. Cost: one fit of at most max_paths gains per chosen lag, 1 to 1.5 times estimate_taps for
    192 samples, 56 taps and 3 to 5 paths. Related: estimate_taps_around_peak and window_taps keep a contiguous run
    of taps, which suits a dense cluster of paths; this keeps isolated ones."""
    reference = np.asarray(reference, np.complex128)
    received = np.asarray(received, np.complex128)
    n = np.arange(num_taps - 1, len(reference))
    A = reference[n[:, None] - np.arange(num_taps)[None, :]]
    y = received[n]
    h = np.zeros(num_taps, np.complex128)
    chosen = []
    residual = y
    top = 0.0
    while len(chosen) < min(max_paths, num_taps, len(n)):
        profile = np.abs(A.conj().T @ residual)
        profile[chosen] = 0.0
        i = int(np.argmax(profile))
        if not chosen:
            top = profile[i]
        if profile[i] <= 0.0 or profile[i] < floor * top:
            break
        chosen.append(i)
        residual = y - A[:, chosen] @ np.linalg.lstsq(A[:, chosen], y, rcond=None)[0]
    if not chosen:
        return h, 0.0
    lags = np.sort(chosen)
    n = np.arange(lags[-1], len(reference))
    A = reference[n[:, None] - lags[None, :]]
    g = np.linalg.lstsq(A, received[n], rcond=None)[0]
    e = received[n] - A @ g
    h[lags] = g
    return h, float(np.sum(np.abs(e) ** 2)) / max(len(n) - len(lags), 1)


def estimate_taps_cyclic(received, reference, num_taps):
    """Channel taps from a sequence that was sent twice in a row (or with a cyclic prefix): received is one period taken
    after at least num_taps-1 samples of the previous copy. Frequency-domain division, exact for a flat-spectrum reference
    such as Zadoff-Chu. Returns the first num_taps taps. Cost: one FFT pair."""
    R = np.fft.fft(np.asarray(reference, np.complex128))
    H = np.fft.fft(np.asarray(received, np.complex128)[:len(reference)]) * np.conj(R) / np.maximum(np.abs(R) ** 2, 1e-9)
    return np.fft.ifft(H)[:num_taps]


def estimate_freq(Y, X, pilot_idx, fft_size, num_taps=None):
    """Frequency response on all fft_size carriers from pilots. Y, X: received and sent values on carriers pilot_idx
    (FFT order, sorted). With num_taps given, the response is fitted as num_taps time-domain taps (least squares), which
    averages noise down by about num_taps/len(pilot_idx) and needs len(pilot_idx) >= num_taps; otherwise it is linearly
    interpolated between pilots. Returns H of length fft_size."""
    Hp = np.asarray(Y, np.complex128) / np.asarray(X, np.complex128)
    pilot_idx = np.asarray(pilot_idx)
    if num_taps:
        A = np.exp(-2j * np.pi * pilot_idx[:, None] * np.arange(num_taps)[None, :] / fft_size)
        h = np.linalg.lstsq(A, Hp, rcond=None)[0]
        return np.fft.fft(h, fft_size)
    k = np.arange(fft_size)
    return np.interp(k, pilot_idx, Hp.real, period=fft_size) + 1j * np.interp(k, pilot_idx, Hp.imag, period=fft_size)


def prune_taps(h, keep=None, floor=0.0):
    """Zero the weak taps: keeps the `keep` strongest (if given) and drops any below floor * the strongest
    magnitude. Removing taps that are only estimation noise lowers the error of everything built on h."""
    h = np.array(h, np.complex128)
    a = np.abs(h)
    if keep is not None and keep < len(h):
        h[a < np.sort(a)[-keep]] = 0
    h[a < floor * a.max()] = 0
    return h


def window_taps(h, width, circular=True):
    """Zero every tap outside the `width` consecutive ones that together hold the most energy. With circular=True the
    window may run past the end of h and continue at index 0, as the taps of a frequency-domain estimate do when the
    frame timing sits on a later path and the earlier paths alias to the top of the vector. Returns (h_windowed, start):
    a copy of h with the other taps zeroed, and the index of the window's first tap (taps start .. start+width-1,
    modulo len(h) when circular). Of an estimate with independent noise on every tap, it leaves the fraction
    width/len(h) of the noise, whatever the timing was. Cost: one cumulative sum. Limits: paths further apart than
    width are cut off; the window is placed by energy, so once the noise collected in width taps is comparable to the
    channel's energy (or a strong interferer shapes the estimate) the position is unreliable; all noise inside the
    window stays, so a channel of a few isolated paths keeps more noise than with prune_taps or
    estimate_taps_sparse. Related: estimate_taps_around_peak places the window before the fit instead."""
    h = np.asarray(h, np.complex128)
    n = len(h)
    if width >= n:
        return h.copy(), 0
    p = np.abs(h) ** 2
    if circular:
        c = np.concatenate([[0.0], np.cumsum(np.concatenate([p, p[:width - 1]]))])
        start = int(np.argmax(c[width:width + n] - c[:n]))
        keep = (start + np.arange(width)) % n
    else:
        c = np.concatenate([[0.0], np.cumsum(p)])
        start = int(np.argmax(c[width:] - c[:n - width + 1]))
        keep = start + np.arange(width)
    out = np.zeros(n, np.complex128)
    out[keep] = h[keep]
    return out, start


def mmse_fde(Y, H, noise_power):
    """Per-carrier MMSE equaliser: returns (X_hat, noise_var_per_carrier) with X_hat unbiased, for Y = H X + noise
    and unit-power X. Carriers in a deep fade come back with a large noise variance."""
    H = np.asarray(H, np.complex128)
    p = np.maximum(np.abs(H) ** 2, 1e-12)
    return np.asarray(Y) * np.conj(H) / p, noise_power / p


def mmse_fir(h, noise_power, num_taps=None, delay=None):
    """Linear MMSE equaliser taps for channel h (unit-power white input, white noise). Returns (w, delay, sinr):
    y = np.convolve(received, w)[delay : delay + num_symbols] estimates the sent samples (unbiased); sinr is the predicted
    signal to noise-plus-residual-interference ratio. Defaults: num_taps = 4*len(h), delay in the middle.
    Cost: a linear solve of size num_taps (about 2 Mi for 64 taps)."""
    h = np.asarray(h, np.complex128)
    L = len(h)
    N = num_taps or 4 * L
    if delay is None:
        delay = (N + L) // 2 - 1 + int(np.argmax(np.abs(h))) - L // 2
        delay = int(np.clip(delay, 0, N + L - 2))
    Hm = np.zeros((N + L - 1, N), np.complex128)        # convolution matrix: (h * w)
    for i in range(N):
        Hm[i:i + L, i] = h
    # received vector r = Hc x + n with Hc[k, m] = h[k - m]; solve for w minimising |w^T r - x[d]|^2
    R = Hm.conj().T @ Hm + noise_power * np.eye(N)
    p = Hm.conj().T[:, delay]
    w = np.linalg.solve(R, p)
    g = (Hm @ w)[delay]
    w = w / g
    mse = float((np.linalg.norm(Hm @ w) ** 2 - 1.0) + noise_power * np.linalg.norm(w) ** 2)
    return w, delay, 1.0 / max(mse, 1e-9)


def dfe(received, h, noise_power, constellation, num_feedforward_taps=None, known=None):
    """Decision-feedback equaliser, one sample per symbol. received[n] = sum_k h[k] s[n-k] + noise, received[0] holding the
    first symbol through tap 0 (h is used as estimated; the strongest of the first few taps should be tap 0).
    A feed-forward MMSE filter handles what is still to come and the already-decided symbols are subtracted
    through h. Decisions are the nearest point of `constellation` (a komm constellation or an array of points).
    `known` may give leading symbols that are already known. Returns soft symbol estimates (before the
    decision). An error can propagate to the next few symbols. A Python loop: about 37 Mi per 1000 symbols."""
    h = np.asarray(h, np.complex128)
    L = len(h)
    num_feedforward_taps = num_feedforward_taps or 2 * L
    received = np.asarray(received, np.complex128)
    n = len(received)
    # feed-forward over received[i..i+num_feedforward_taps-1]; unknowns s[i..i+num_feedforward_taps-1], known past subtracted beforehand
    Hm = np.zeros((num_feedforward_taps, num_feedforward_taps), np.complex128)
    for k in range(L):
        Hm += h[k] * np.eye(num_feedforward_taps, k=-k)
    R = Hm @ Hm.conj().T + noise_power * np.eye(num_feedforward_taps)
    f = np.linalg.solve(R, Hm[:, 0])
    f = f.conj() / np.vdot(f, Hm[:, 0]).conj()
    out = np.zeros(n, np.complex128)
    res = np.concatenate([received, np.zeros(num_feedforward_taps + L)])        # decided symbols are cancelled from this as we go
    kn = 0 if known is None else len(known)
    pts = np.asarray(constellation.matrix if hasattr(constellation, "matrix") else constellation, np.complex128).ravel()
    for i in range(n):
        y = f @ res[i:i + num_feedforward_taps]
        out[i] = y
        if i < kn:
            d = known[i]
        else:
            d = pts[np.argmin(np.abs(pts - y))]
        res[i:i + L] -= d * h
    return out


def rake(received, h, num_fingers=None):
    """Maximal-ratio combining of the channel's paths: correlates received with the (num_fingers strongest) taps of h and
    normalises, giving one estimate per sample of the sent sequence, y[n] ~ s[n] + interference + noise. It gathers
    the energy of every path but does not remove the interference between symbols. Returns (y, gain) where gain = sum |h|^2 over the fingers. Output is len(received) - len(h) + 1 long."""
    h = prune_taps(h, keep=num_fingers) if num_fingers else np.asarray(h, np.complex128)
    g = float(np.sum(np.abs(h) ** 2))
    y = np.convolve(np.asarray(received, np.complex128), np.conj(h[::-1]))[len(h) - 1:len(received)]
    return y / max(g, 1e-12), g


def apply_channel(x, h):
    """What a tap vector does to a signal: np.convolve(x, h) cut to len(x). For checking a model against data."""
    return np.convolve(np.asarray(x, np.complex128), h)[:len(x)]


def interp_taps(h_a, h_b, frac):
    """Linear interpolation between two tap estimates of the same link taken at different times: frac = 0 gives
    h_a, 1 gives h_b; values outside 0..1 extrapolate. frac may be an array (returns one row per value)."""
    f = np.asarray(frac, np.float64)
    return np.asarray(h_a) + (np.asarray(h_b) - np.asarray(h_a)) * (f[..., None] if f.ndim else f)


class ChannelTracker:
    """Smooths successive tap estimates of one link and predicts the next. update(h) blends a new estimate in with
    weight alpha (after rotating out the common phase change since the last one if align=True) and returns the
    smoothed taps; predict(steps) extrapolates linearly from the last two smoothed estimates; rate() is the
    relative change per update (0 = static channel, around 1 = nothing in common)."""

    def __init__(self, alpha=0.5, align=False):
        self.alpha, self.align = alpha, align
        self.h = None
        self.prev = None
        self._rate = 0.0

    def update(self, h):
        h = np.asarray(h, np.complex128)
        if self.h is None:
            self.h = h.copy()
            return self.h
        if self.align:
            h = h * np.exp(-1j * np.angle(np.vdot(self.h, h)))
        d = float(np.linalg.norm(h - self.h) / max(np.linalg.norm(self.h), 1e-12))
        self._rate = 0.7 * self._rate + 0.3 * d
        self.prev = self.h
        self.h = (1 - self.alpha) * self.h + self.alpha * h
        return self.h

    def predict(self, steps=1.0):
        if self.prev is None:
            return self.h
        return self.h + steps * (self.h - self.prev)

    def rate(self):
        return self._rate



def cross_copy_prior(llr_copies):
    """For coded bits that were each sent several times: llr_copies has shape (num_copies, num_bits) with the soft
    bits of each reception. Returns an array of the same shape whose row i is the sum of all the OTHER rows: what
    the other copies say about each bit, to be used as prior knowledge when cleaning up copy i (it does not reuse
    copy i's own noise)."""
    L = np.asarray(llr_copies, np.float64)
    return L.sum(0, keepdims=True) - L


def soft_bpsk(llr):
    """Expected value of a BPSK symbol (bit 0 = +1) given its soft bit: tanh(llr / 2), in -1..1. Zero when nothing
    is known, so cancelling with it removes nothing it is not sure of."""
    return np.tanh(np.clip(np.asarray(llr, np.float64), -40, 40) / 2.0)


def cancel_echoes(received, h, soft_symbols, keep=None):
    """Soft cancellation of a signal's own echoes. received[n] = sum_k h[k] s[n-k] + noise; soft_symbols are
    estimates of s (same length as received, e.g. soft_bpsk of prior soft bits, or decisions of an earlier pass).
    Subtracts the contribution of every tap except tap `keep` (default: the strongest) and returns
    (cleaned, keep) with cleaned[n] ~ h[keep] * s[n-keep] + noise + what the estimates got wrong.
    Cost: about 0.05 Mi per 1000 samples per tap."""
    h = np.asarray(h, np.complex128)
    if keep is None:
        keep = int(np.argmax(np.abs(h)))
    g = h.copy()
    g[keep] = 0.0
    r = np.asarray(received, np.complex128)
    return r - np.convolve(np.asarray(soft_symbols, np.complex128), g)[:len(r)], keep
