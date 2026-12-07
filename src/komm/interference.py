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
    the slice of your own signal at those frequencies. Returns (y, fraction_of_band_removed). No window is
    applied, so a tone that falls between two bins of the transform leaks across the whole band at a level that
    falls only as 1/distance: a tone 25 dB above noise, half-way between two bins of a 1000-sample block, still leaves about
    as much power as the noise after excision with widen=2 (measured); widen more, use a longer x, or take the tone out with notch first.
    The threshold is relative to the median of a noise-like spectrum, whose bins are exponentially distributed:
    with nothing to remove, k=12 zeroes about 1 bin in 4000, k=6 about 1.5% of bins times (2*widen+1), so a low
    k removes a noticeable part of a clean signal on every call."""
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
    follows a drifting or modulated emitter less well. The window is zero-padded at both ends of x, so in the
    first and last 1/(2*width) samples the fit is short and up to half the tone's amplitude survives there
    (measured, width 0.005: about 45% of the amplitude at the very ends, essentially nothing mid-block for a
    steady tone at exactly freq): keep what matters (a preamble) away from the edges, or run notch on a stretch longer than the
    part you use. Assumes one steady tone per window; a tone whose frequency is off by more than about width
    is only partly removed."""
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


class BurstAccess:
    """Polite access in bounded runs. Call step(heard) once per block with what your transmitter's antenna heard in
    the previous block (None counts as idle; it must not contain your own emission); True means this block is yours.
    A run lasts at most max_run blocks and is followed by at least gap silent blocks. A run never starts in the
    block after a busy one (busy as in energy_detect), and each busy block heard while waiting redraws a further
    wait of 0..window-1 idle blocks. A run that hears someone else within its first abort_within blocks (both sides
    started together) is given up: the gap is kept and the restart waits another 1..window+1 blocks, so two users of
    this rule with different seeds do not stay in step; abort_within=0 turns that off. A granted block counts as
    emitted whether or not you use it. Costs one power measurement per block; the aborted run's blocks are lost.
    run is the number of blocks granted so far in the current run, aborted the number of runs given up."""

    def __init__(self, max_run, gap, noise_power, factor=1.5, window=4, abort_within=2, seed=0):
        self.max_run, self.gap = int(max_run), int(gap)
        self.np_, self.factor = noise_power, factor
        self.window, self.abort_within = int(window), int(abort_within)
        self.r = np.random.default_rng([int(seed) % (2 ** 63), 43])
        self.run = 0
        self.aborted = 0
        self._owed = 0
        self._wait = int(self.r.integers(0, self.window))

    def step(self, heard):
        busy = heard is not None and energy_detect(heard, self.np_, self.factor)[0]
        if busy and 0 < self.run <= self.abort_within:
            self.run = 0
            self.aborted += 1
            self._owed = self.gap
            self._wait = 1 + int(self.r.integers(0, self.window + 1))
        if self._owed:
            self._owed -= 1
            return False
        if self.run == 0:
            if busy:
                self._wait = int(self.r.integers(0, self.window))
                return False
            if self._wait:
                self._wait -= 1
                return False
        self.run += 1
        if self.run >= self.max_run:
            self.run = 0
            self._owed = self.gap
        return True


class OccupancyPredictor:
    """Predicts whether another user of the band will be on the air in the coming block, from its recent on/off
    history and your own recent transmissions, so that a sender can pick blocks it expects to have to itself. Each
    block: predict(send) gives the probability that the other user is busy in the coming block if you do (send=True)
    or do not send; commit(send) records your decision; update(busy, sent) records what was then observed (busy:
    whether the other user was on the air in that block, e.g. from energy_detect on what your transmitter's
    antenna heard; sent: whether you sent). The context is the last `history` busy flags, your last `own_history`
    send flags and the decision being considered; per context it keeps exponentially forgotten counts (factor
    `forget` per block) and returns (busy count + prior) / (count + 1), so a context never seen gives `prior`.
    Because your own past sends are in the context, it learns a user that reacts to you (e.g. answers each of your
    blocks in the next one) as well as one with a fixed rhythm.
    Measured with sending whenever predict(True) < 0.35, against listen-before-talk (send if the last block was
    quiet), 20 runs of 2000 blocks, until 200 clean blocks: a user on 2 blocks in every 5 - collisions 6% against
    33%, done at the same time (block 488 against 496); a user that answers each of your blocks and otherwise
    sends 30% of blocks - collisions 36% against 59%, done at block 1044 against 1176; a memoryless on/off user
    (mean runs of 6) - collisions 22% against 16% and later (521 against 447), since there is nothing beyond the
    last block to learn and the larger context learns more slowly. Limits: it needs a few dozen blocks per
    context before its estimates mean much (2^(history+own_history+1) contexts); slower forgetting suits a
    steady user, faster a changing one; it predicts occupancy only, not power. Cost: a dictionary update per block."""

    def __init__(self, history=2, own_history=2, forget=0.99, prior=0.25):
        self.h, self.oh, self.f, self.prior = int(history), int(own_history), float(forget), float(prior)
        self.busy_hist, self.own_hist = [0] * max(self.h, 1), [0] * max(self.oh, 1)
        self.n, self.b = {}, {}
        self._pending = None

    def _ctx(self, send):
        return (tuple(self.busy_hist[len(self.busy_hist) - self.h:]) + tuple(self.own_hist[len(self.own_hist) - self.oh:])
                + (int(bool(send)),))

    def predict(self, send=True):
        k = self._ctx(send)
        return (self.b.get(k, 0.0) + self.prior) / (self.n.get(k, 0.0) + 1.0)

    def commit(self, send):
        self._pending = self._ctx(send)

    def update(self, busy, sent):
        if self._pending is not None:
            for k in self.n:
                self.n[k] *= self.f
                self.b[k] *= self.f
            k = self._pending
            self.n[k] = self.n.get(k, 0.0) + 1.0
            self.b[k] = self.b.get(k, 0.0) + float(bool(busy))
        self.busy_hist = (self.busy_hist + [int(bool(busy))])[-max(self.h, 1):]
        self.own_hist = (self.own_hist + [int(bool(sent))])[-max(self.oh, 1):]
        self._pending = None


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


class PulseTracker:
    """Follows a periodic pulse train block by block and predicts where its coming pulses fall.

    update(power, t0) takes |x|^2 of consecutive samples, the first at absolute sample index t0 (feed blocks in
    order). A pulse is a run where the moving average of power over `smooth` samples exceeds `threshold`; runs that
    begin less than min_gap after the start of the previous pulse are counted as part of it, so a dip inside a
    pulse does not make a second one, and runs shorter than min_width are ignored altogether (a pulse is taken
    up once it has lasted that long, which may be one block after it began). fit() returns (t_ref, period): a least-squares line through the last `memory`
    pulse starts, period in samples (fractional), or None until min_pulses starts lie within `tolerance` samples
    of one line. Missed pulses are bridged (gaps of whole multiples of the period); a stray detection spoils the
    fit until it has left the memory. mask(t0, n, before, after) is a boolean array over samples t0..t0+n-1, True
    from `before` samples ahead of each predicted pulse start until `after` samples past its end (start + width,
    width being the longest pulse seen); all False while fit() is None. Starts are located to within about `smooth`
    samples, early rather than late. Cost: a few cumulative sums per block, far below 1 Mi.

    Parameters:
        threshold: smoothed power above which a pulse is on.
        smooth: moving-average length in samples.
        min_gap: least spacing of two pulse starts in samples.
        tolerance: largest deviation of a start from the fitted line, in samples.
        min_pulses: starts needed before a period is reported (at least 2).
        memory: number of most recent starts kept for the fit.
        min_width: least duration of a run, in samples, for it to count as a pulse (0: any run counts)."""

    def __init__(self, threshold, smooth=8, min_gap=200, tolerance=6.0, min_pulses=3, memory=12, min_width=0):
        self.threshold, self.smooth, self.min_gap = float(threshold), int(smooth), int(min_gap)
        self.tolerance, self.min_pulses, self.memory = float(tolerance), max(int(min_pulses), 2), int(memory)
        self.min_width = int(min_width)
        self.starts = []
        self.width = 0
        self._tail = np.zeros(self.smooth - 1)
        self._was_on = False
        self._run = None                                    # start of the run that is on now, if any
        self._counted = False                               # whether that run has been taken as a pulse
        self._fit = None
        self._fit_for = None

    def _note(self, end):
        """The current run has lasted until `end` (exclusive): take it as a pulse once it is long enough."""
        if self._run is None or end - self._run < self.min_width:
            return
        if not self._counted:
            self._counted = True
            if not self.starts or self._run - self.starts[-1] >= self.min_gap:
                self.starts.append(self._run)
        self.width = max(self.width, end - self.starts[-1])

    def update(self, power, t0):
        p = np.asarray(power, np.float64)
        if len(p) == 0:
            return
        t0 = int(t0)
        c = np.concatenate([[0.0], np.cumsum(np.concatenate([self._tail, p]))])
        on = (c[self.smooth:] - c[:-self.smooth]) > self.threshold * self.smooth
        edge = np.diff(np.concatenate([[self._was_on], on]).astype(np.int8))
        for j in np.flatnonzero(edge):
            if edge[j] > 0:
                self._run, self._counted = t0 + int(j) - (self.smooth - 1), False
            else:
                self._note(t0 + int(j))
                self._run = None
        self._was_on = bool(on[-1])
        if self._was_on:                                    # still on at the end of this block
            self._note(t0 + len(on))
        self.starts = self.starts[-self.memory:]
        if self.smooth > 1:
            self._tail = np.concatenate([self._tail, p])[-(self.smooth - 1):]

    def fit(self):
        key = (len(self.starts), self.starts[-1] if self.starts else None)
        if key == self._fit_for:
            return self._fit
        self._fit_for, self._fit = key, None
        s = np.asarray(self.starts, np.float64)
        if len(s) < self.min_pulses:
            return None
        d = np.diff(s)
        m = np.concatenate([[0.0], np.cumsum(np.round(d / d.min()))])
        A = np.stack([np.ones_like(m), m], 1)
        (a, period), *_ = np.linalg.lstsq(A, s, rcond=None)
        if period > 0 and np.max(np.abs(A @ np.array([a, period]) - s)) <= self.tolerance:
            self._fit = (float(a), float(period))
        return self._fit

    def mask(self, t0, n, before=0, after=0):
        out = np.zeros(int(n), np.bool_)
        f = self.fit()
        if f is None:
            return out
        a, period = f
        k0 = int(np.floor((t0 - self.width - after - a) / period))
        k1 = int(np.ceil((t0 + n + before - a) / period))
        for k in range(k0, k1 + 1):
            lo = int(np.floor(a + k * period - before)) - int(t0)
            hi = int(np.ceil(a + k * period + self.width + after)) - int(t0)
            if hi > 0 and lo < n:
                out[max(lo, 0):min(hi, int(n))] = True
        return out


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



def whitening_filter(noise, num_taps=16, ridge=1e-3):
    """Filter that flattens the spectrum of coloured interference, fitted from a stretch `noise` that holds the
    interference (plus receiver noise) but not the wanted signal: the prediction-error filter of order num_taps-1
    (first tap 1, the rest minus the best linear prediction of a sample from the num_taps-1 before it). Convolve the
    received samples AND the channel taps with it, then equalise or detect as for white noise of the power measured
    at the filter's output. Returns the taps (causal, num_taps long). Measured for QPSK through a 3-tap channel at
    6 dB SNR with an interferer filling 30% of the band, a 31-tap MMSE equaliser designed for white noise before
    and after a 16-tap filter fitted on 1000 interference-only samples (20 trials): output SINR -5.3 to +0.3 dB and
    bit error rate 29% to 15% at an interferer 10 dB above the noise, -14.7 to -0.5 dB and 42% to 17% at 20 dB;
    +0.7 dB (11% to 9%) when the interferer is at the noise level.
    Limits: the interference must have the same spectrum when the filter is used as when it was fitted (refit
    when it moves); a stretch that contains the wanted signal makes the filter whiten the signal too and distorts
    it; the filtered channel is num_taps-1 taps longer, which an equaliser has to cover; a tone much stronger than
    everything else is better removed with notch or excise first. Cost: num_taps autocorrelations of len(noise)
    samples and one num_taps-1 square solve."""
    x = np.asarray(noise, np.complex128)
    p = int(num_taps) - 1
    if p < 1:
        return np.ones(1, np.complex128)
    if len(x) <= 2 * p:
        raise ValueError(f"noise has {len(x)} samples; at least {2 * p + 1} are needed for {num_taps} taps")
    r = np.array([np.vdot(x[:len(x) - k], x[k:]) for k in range(p + 1)]) / len(x)
    R = np.empty((p, p), np.complex128)
    for i in range(p):
        for j in range(p):
            R[i, j] = r[i - j] if i >= j else np.conj(r[j - i])
    R += ridge * float(r[0].real + 1e-30) * np.eye(p)
    a = np.linalg.solve(R, r[1:])
    return np.concatenate([[1.0], -a]).astype(np.complex128)


def learn_repeated(blocks, length):
    """Learn a waveform that another transmitter sends at the same place in every block (a fixed preamble or pilot),
    without knowing it, from several received blocks of equal length. Each block may carry the repeated waveform
    with its own complex gain (a carrier offset turns the phase from block to block; the turn within a block is the
    same every time and becomes part of the learnt waveform). The gains are taken from the strongest eigenvector of
    the blocks' correlation matrix, the blocks are averaged with them, and the `length` consecutive samples
    holding the most energy of that average are returned as (template, start), scaled to the mean received
    amplitude. Subtract it from a later block with cancel(x[start:start+length], template, num_taps=1). Whatever
    differs from block to block (data, noise, your own signal unless it repeats too) averages down as 1/blocks.
    Measured with a 128-sample sequence 10 dB above the noise through a 3-tap channel, under fresh data
    in the rest of each block, cancelling in 20 later blocks (30 trials): power left in the window 16% after
    learning from 4 blocks, 14% from 16 and 13% from 64, against 7.7% if the sequence were known exactly; the same
    with a carrier offset up to 5e-4 cycles/sample. Limits: the sequence
    must sit at the same sample position in every block (a timing drift of a sample over the learning blocks
    blurs it); with fewer than about 4 blocks, or when the repeated part is weaker than the rest of the block, the
    eigenvector follows something else; anything of your own that repeats block after block is learnt and
    cancelled too. Cost: one blocks x blocks correlation matrix and its eigenvectors, and one average."""
    X = np.asarray(blocks, np.complex128)
    if X.ndim != 2 or X.shape[0] < 2:
        raise ValueError("blocks must be at least two rows of equal length")
    n = X.shape[1]
    length = int(min(length, n))
    G = X @ X.conj().T
    w, V = np.linalg.eigh(G - np.diag(np.diag(G)))            # off-diagonal part: what the blocks share
    u = V[:, int(np.argmax(w))]
    t = (u.conj() @ X) / float(np.sum(np.abs(u)))
    c = np.concatenate([[0.0], np.cumsum(np.abs(t) ** 2)])
    start = int(np.argmax(c[length:] - c[:n - length + 1]))
    return t[start:start + length].copy(), start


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
