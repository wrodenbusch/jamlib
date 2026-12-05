"""Preambles, detection, carrier and clock recovery."""
import numpy as np


class KeyedSequence:
    r"""
    Keyed pseudo-random QPSK sequence. It is a [complex sequence](/ref/ComplexSequence) of unit-magnitude symbols derived from an integer key and a tag. Two nodes that hold the same key obtain the same sequence, and nobody without the key can predict it; different tags give unrelated sequences from one key. Like the other sequence classes it exposes `sequence` and `length`.

    Parameters:
        length: The number of symbols.

        key: The integer the sequence is derived from.

        tag: An integer distinguishing several sequences made from the same key. The default value is $0$.

    Examples:
        >>> a = komm.KeyedSequence(length=64, key=1234, tag=0)
        >>> b = komm.KeyedSequence(length=64, key=1234, tag=0)
        >>> bool(np.array_equal(a.sequence, b.sequence))
        True
        >>> bool(np.allclose(np.abs(a.sequence), 1.0))
        True
    """

    def __init__(self, length, key, tag=0):
        self.length, self.key, self.tag = int(length), int(key), int(tag)
        r = np.random.default_rng([self.key % (2 ** 63), self.tag, 9])
        self.sequence = np.exp(1j * (np.pi / 4 + np.pi / 2 * r.integers(0, 4, self.length)))


def correlate(x, reference):
    """Sliding correlation c[k] = sum_n x[k+n] conj(reference[n]) for k = 0..len(x)-len(reference), by FFT.
    Cost: about 1.8 Mi for 2000 samples."""
    x = np.asarray(x, np.complex128)
    reference = np.asarray(reference, np.complex128)
    n = len(x) + len(reference) - 1
    fft_size = 1 << int(np.ceil(np.log2(n)))
    c = np.fft.ifft(np.fft.fft(x, fft_size) * np.conj(np.fft.fft(reference, fft_size)))
    return c[:len(x) - len(reference) + 1]


def detect(x, reference, threshold=0.0, first=False, first_frac=0.5):
    """Find a known sequence in x. Returns (index, metric): index of the start of the best match and its normalised
    correlation in 0..1 (1 = x is a scaled copy of reference there); index is None if metric < threshold. With
    first=True, returns the EARLIEST position whose correlation reaches first_frac of the strongest one (the first
    arriving path when later echoes are stronger); the returned metric, and the value compared with `threshold`,
    is then the correlation AT THAT EARLIER POSITION, which can be as low as first_frac times the peak: a
    threshold tuned on the peak rejects good frames whose first path is weak (choose threshold <= first_frac
    times the peak value you expect, or call detect without first to decide presence and with first to place the
    start). The metric is |correlation| normalised by the energy of the window, so in noise it is about
    sqrt(S/(S+N)) for one path carrying a fraction S/(S+N) of the window's power, and about
    1/sqrt(len(reference)) on noise alone. A carrier offset of more than about 0.2/len(reference) cycles/sample
    weakens the metric (see detect_segmented, detect_cfo for larger offsets). Cost: as correlate."""
    x = np.asarray(x, np.complex128)
    reference = np.asarray(reference, np.complex128)
    if len(x) < len(reference):
        return None, 0.0
    c = np.abs(correlate(x, reference))
    p = np.concatenate([[0.0], np.cumsum(np.abs(x) ** 2)])
    e = p[len(reference):] - p[:len(p) - len(reference)]
    m = c / np.sqrt(np.maximum(e, 1e-12) * float(np.sum(np.abs(reference) ** 2)))
    k = int(np.argmax(m))
    if first:
        k = int(np.argmax(m >= first_frac * m[k]))
    return (k if m[k] >= threshold else None), float(m[k])


def detect_segmented(x, reference, num_segments=4):
    """Like detect but tolerant of carrier offset: reference is cut into num_segments pieces, each correlated separately, and the
    magnitudes added. Tolerates about num_segments times more offset than detect, at lower sensitivity. Returns
    (index, metric) with metric the summed correlation magnitude divided by its median over all positions."""
    L = len(reference) // num_segments
    K = len(x) - num_segments * L + 1
    tot = np.zeros(K)
    for s in range(num_segments):
        tot += np.abs(correlate(x, reference[s * L:(s + 1) * L]))[s * L:s * L + K]
    k = int(np.argmax(tot))
    return k, float(tot[k] / max(np.median(tot), 1e-12))


def detect_cfo(x, reference, fmax, num_steps=33, offsets=0, max_index=None):
    """Find a known sequence in x when the carrier offset is unknown: a joint search over start position and offset.
    For each of num_steps offsets evenly spaced in +-fmax cycles/sample, x is correlated with the reference rotated
    by that offset (coherently over the whole reference, so no sensitivity is given up, unlike detect_segmented).
    If the same sequence was sent more than once, `offsets` lists where the copies start relative to the first
    (e.g. [0, 800]): the correlation magnitudes of the copies are added, which needs no knowledge of the phase
    between them. Returns (index, offset, metric): start of the first copy (searched over 0..max_index, default
    all positions that fit), the grid offset in cycles/sample that matched best, and the peak divided by the median
    over all searched cells. Pure noise gives a metric of 2 to 3 with one copy and less with more; the more cells
    searched, the higher the largest noise cell. The grid spacing should not exceed about 0.5/len(reference) or
    a signal between two grid points is weakened; the returned offset is only as fine as the grid. Cost: num_steps
    correlations (see correlate)."""
    x = np.asarray(x, np.complex128)
    reference = np.asarray(reference, np.complex128)
    offsets = np.atleast_1d(offsets).astype(int)
    L = len(reference)
    K = len(x) - L - int(offsets.max()) + 1
    if max_index is not None:
        K = min(K, int(max_index) + 1)
    if K <= 0:
        return None, 0.0, 0.0
    freqs = np.linspace(-fmax, fmax, int(num_steps))
    n = np.arange(L)
    tot = np.zeros((len(freqs), K))
    for i, f in enumerate(freqs):
        c = np.abs(correlate(x, reference * np.exp(2j * np.pi * f * n)))
        for o in offsets:
            tot[i] += c[o:o + K]
    i, k = np.unravel_index(int(np.argmax(tot)), tot.shape)
    return int(k), float(freqs[i]), float(tot[i, k] / max(np.median(tot), 1e-12))
class FrameSync:
    """Timing and carrier offset of a link that sends the same known `reference` at the same place in every frame,
    accumulated over frames instead of decided frame by frame. add(x) takes one frame (x[0] = the nominal position
    of the reference, the true one being 0..max_lag samples later) and adds, for every lag, the squared normalised
    correlation (as detect) to a running total; `lag` is the lag with the largest total. The gain and phase may
    differ from frame to frame (fading, carrier drift): only magnitudes are added. With `spacing`, each frame
    carries the reference a second time `spacing` samples after the first; then the products of the two
    correlations are also added per lag and `cfo` is the phase of that sum over 2*pi*spacing, in cycles/sample,
    unambiguous within +-0.5/spacing. Every frame is weighted by the inverse of its own power, so a frame
    drowned in a loud burst adds little. `metric` is the mean squared normalised correlation at `lag` (0..1; about
    1/len(reference) when there is no signal). contrast(guard) says how far the best lag stands out: the number of
    standard deviations by which its total exceeds the mean of the other lags (lags within `guard` of it left out;
    0.0 with fewer than 3 others), which grows about as the square root of the number of frames while each frame
    alone may be undetectable. forget < 1 multiplies the running totals before each frame, a memory of about
    1/(1-forget) frames that follows a delay or offset that changes, at the price of a noisier estimate. The delay
    must be the same in every remembered frame; a carrier offset above about 0.2/len(reference) cycles/sample
    weakens it. For the offset alone, from pieces whose position is already known, see CarrierOffsetPool.
    Memory is one number per lag, no frames are kept. Cost: two correlate calls per frame with spacing, one
    without (about 0.3 Mi each for 160 samples)."""

    def __init__(self, reference, max_lag, spacing=None, forget=1.0):
        self.reference = np.asarray(reference, np.complex128)
        self.max_lag = int(max_lag)
        self.spacing = None if spacing is None else int(spacing)
        self.forget = float(forget)
        self.num_frames = 0
        self._weight = 0.0
        self._power = np.zeros(self.max_lag + 1)
        self._pair = np.zeros(self.max_lag + 1, np.complex128)
        self._eref = float(np.sum(np.abs(self.reference) ** 2))

    def _corr(self, x):
        n = len(self.reference)
        c = correlate(x, self.reference)
        p = np.concatenate([[0.0], np.cumsum(np.abs(x) ** 2)])
        e = np.maximum(p[n:] - p[:len(p) - n], 1e-12) * self._eref
        return c / np.sqrt(e)

    def add(self, x):
        """Take in one frame; returns the current lag."""
        x = np.asarray(x, np.complex128)
        w = self.max_lag + len(self.reference)
        need = w if self.spacing is None else w + self.spacing
        if len(x) < need:
            raise ValueError(f"frame of {len(x)} samples is shorter than the {need} needed")
        c1 = self._corr(x[:w])
        if self.forget != 1.0:
            self._power *= self.forget
            self._pair *= self.forget
        self._weight = self.forget * self._weight + (1.0 if self.spacing is None else 2.0)
        self._power += np.abs(c1) ** 2
        if self.spacing is not None:
            c2 = self._corr(x[self.spacing:self.spacing + w])
            self._power += np.abs(c2) ** 2
            self._pair += c2 * np.conj(c1)
        self.num_frames += 1
        return self.lag

    @property
    def lag(self):
        return int(np.argmax(self._power))

    @property
    def metric(self):
        return float(self._power[self.lag] / self._weight) if self._weight else 0.0

    def contrast(self, guard=1):
        """Standard deviations by which the best lag's total stands above the mean of the other lags."""
        k = self.lag
        others = np.abs(np.arange(self.max_lag + 1) - k) > guard
        if self.num_frames == 0 or np.sum(others) < 3:
            return 0.0
        return float((self._power[k] - np.mean(self._power[others])) / (np.std(self._power[others]) + 1e-12))

    @property
    def cfo(self):
        if self.spacing is None or self.num_frames == 0:
            return None
        return float(np.angle(self._pair[self.lag]) / (2 * np.pi * self.spacing))


def cfo_from_repeats(x, period, num_repeats=2):
    """Carrier offset from a signal that repeats itself every `period` samples (x holds num_repeats repeats starting at
    x[0]): the phase of sum x[n+period] conj(x[n]). Returns cycles/sample, unambiguous within +-0.5/period.
    Any fixed channel (echoes included) affects every repeat alike, so it does not bias the estimate."""
    x = np.asarray(x, np.complex128)[:period * num_repeats]
    return float(np.angle(np.sum(x[period:] * np.conj(x[:-period]))) / (2 * np.pi * period))


def detect_repeats(x, period, num_repeats, threshold=0.0):
    """Find a stretch of x that repeats itself every `period` samples for num_repeats periods (num_repeats >= 2), without
    knowing what is repeated: each sample is compared with the one `period` later, so a carrier offset only turns the
    sum by a fixed angle instead of weakening it. Returns (index, metric, cfo): the start of the best stretch, its
    metric |sum x[n+period] conj(x[n])|^2 / (energy of the earlier part * energy of the later part) in 0..1 (about
    (S/(S+N))^2 on a repeated signal, about 1/((num_repeats-1)*period) on noise), and the carrier offset there in
    cycles/sample, unambiguous within +-0.5/period. index is None if metric < threshold. The metric is a triangle
    (num_repeats-1)*period samples wide on either side of the true start, so in noise the index is coarse: its error
    grows as the SNR falls (rms about 7 samples for 8 repeats of 125 at -2 dB) and it says nothing about which
    sequence was repeated. Cost: two running sums, linear in len(x)."""
    x = np.asarray(x, np.complex128)
    w = (num_repeats - 1) * period
    if num_repeats < 2 or len(x) < w + period:
        return None, 0.0, 0.0
    c = np.concatenate([[0.0], np.cumsum(x[period:] * np.conj(x[:-period]))])
    e = np.concatenate([[0.0], np.cumsum(np.abs(x) ** 2)])
    k = np.arange(len(x) - w - period + 1)
    p = c[k + w] - c[k]
    m = np.abs(p) ** 2 / np.maximum((e[k + w] - e[k]) * (e[k + w + period] - e[k + period]), 1e-12)
    i = int(np.argmax(m))
    return (i if m[i] >= threshold else None), float(m[i]), float(np.angle(p[i]) / (2 * np.pi * period))


def cfo_from_pair(a, b, spacing):
    """Carrier offset from two receptions of the same transmitted piece, `spacing` samples apart (a earlier):
    the phase of sum b conj(a) over 2*pi*spacing. Returns cycles/sample, unambiguous within +-0.5/spacing; a wide
    spacing is precise but ambiguous sooner. A fixed channel does not bias it."""
    return float(np.angle(np.vdot(np.asarray(a, np.complex128), np.asarray(b, np.complex128))) / (2 * np.pi * spacing))


def cfo_resolve(fine, coarse, spacing):
    """Combine a precise but ambiguous carrier-offset estimate with a rough unambiguous one: returns the value
    fine + m/spacing (m integer) nearest to coarse, in cycles/sample. `fine` is an estimate known only modulo
    1/spacing (cfo_from_pair or cfo_from_repeats at that spacing), `coarse` any estimate of the same offset
    (cfo_search, cfo_from_known). The result has the precision of fine provided coarse is within +-0.5/spacing of
    the truth; beyond that it is wrong by a whole multiple of 1/spacing. Cost: negligible."""
    return float(fine + np.round((coarse - fine) * spacing) / spacing)
class CarrierOffsetPool:
    """Carrier offset of one link pooled over many bursts. Each burst gives two receptions of the same transmitted
    piece, `spacing` samples apart (a earlier), as for cfo_from_pair; the pool adds the complex sums `sum b conj(a)` of
    all bursts and reports the phase of the total over 2*pi*spacing, in cycles/sample, unambiguous within
    +-0.5/spacing. A strong burst so counts for more than a weak one, and a burst of noise alone adds some error but
    does not pull the estimate towards zero as it does a mean of per-burst estimates; nor do bursts near the
    ambiguity limit cancel each other. While the offset is the same in every burst the error falls about as
    1/sqrt(bursts); the offset must be common to all pooled bursts. With forget < 1 the running sum is
    multiplied by that factor before each burst, a memory of about 1/(1-forget) bursts that follows a drifting offset
    at the price of a higher error floor. add(a, b) returns the estimate with that burst included; estimate is the
    current value (0.0 before any burst) and count the number of bursts added. Cost: one inner product per burst."""

    def __init__(self, spacing, forget=1.0):
        self.spacing, self.forget = int(spacing), float(forget)
        self.count = 0
        self._sum = 0j

    def add(self, a, b):
        a = np.asarray(a, np.complex128)
        b = np.asarray(b, np.complex128)
        self._sum = self.forget * self._sum + np.vdot(a, b)
        self.count += 1
        return self.estimate

    @property
    def estimate(self):
        return float(np.angle(self._sum) / (2 * np.pi * self.spacing)) if self._sum != 0 else 0.0


def cfo_from_known(x, reference, num_segments=8):
    """Carrier offset from one known sequence: x (aligned with reference) is multiplied by conj(reference), cut into num_segments
    pieces, and the average phase step between consecutive pieces is returned as cycles/sample. Unambiguous within
    +-0.5*num_segments/len(reference). Echoes of comparable strength disturb it; a white-spectrum reference disturbs it least.
    From a short sequence it is noisy: about 3e-4 cycles/sample rms for 128 samples at 3 dB SNR, which turns the
    phase by more than a radian across a 1000-sample frame; enough to steer a tracker, not enough to demodulate
    a long frame on its own (see cfo_from_pair with a wide spacing, CarrierOffsetPool, cfo_resolve)."""
    z = np.asarray(x, np.complex128)[:len(reference)] * np.conj(reference)
    L = len(z) // num_segments
    s = z[:L * num_segments].reshape(num_segments, L).sum(1)
    return float(np.angle(np.sum(s[1:] * np.conj(s[:-1]))) / (2 * np.pi * L))


def cfo_search(x, reference, fmax, num_steps=65):
    """Carrier offset by brute force: tries num_steps offsets in +-fmax cycles/sample and returns (offset, peak) where
    the plain correlation of x (aligned with reference) is largest, refined by a parabola. Not limited by an
    ambiguity range (any offset within +-fmax is found) and usable at low SNR, but only as fine as the reference
    is long: the correlation peak is about 1/len(reference) cycles/sample wide, so the error is a fraction of
    that (about 1e-4 cycles/sample rms for 256 samples at 0 dB SNR, measured; worse if the grid step 2*fmax/(num_steps-1)
    exceeds about 0.5/len(reference), when the peak can fall between trials and be missed). It is a coarse
    stage: over a frame much longer than the reference the leftover offset still turns the phase by many
    radians, so follow it with a fine estimate (cfo_from_pair across the frame, cfo_resolve, or a tracker).
    x must already be aligned with the reference to within a sample or two. Cost: about 4 Mi for 65 trials on
    256 samples."""
    z = np.asarray(x, np.complex128)[:len(reference)] * np.conj(reference)
    f = np.linspace(-fmax, fmax, num_steps)
    n = np.arange(len(z))
    p = np.abs(np.exp(-2j * np.pi * f[:, None] * n[None, :]) @ z)
    k = int(np.argmax(p))
    d = 0.0
    if 0 < k < num_steps - 1:
        den = p[k - 1] - 2 * p[k] + p[k + 1]
        d = 0.0 if den == 0 else float(np.clip(0.5 * (p[k - 1] - p[k + 1]) / den, -0.5, 0.5))
    return float(f[k] + d * (f[1] - f[0])), float(p[k])


class CarrierSearchPool:
    """Carrier offset by brute force (as cfo_search), pooled over many bursts of one link. add(x) takes one burst
    holding the known `reference`, correlates it with the reference at num_steps offsets evenly spaced in +-fmax
    cycles/sample (and, with max_lag > 0, at each start position 0..max_lag), and adds the result to a running
    total per cell; `estimate` is the offset with the largest total, refined by a parabola (0.0 before any
    burst). Only magnitudes are added, so the gain and phase may differ from burst to burst; the offset must be
    common to them. A burst is searched coherently and bursts are combined without their phases, so the total
    peaks at the true offset while each burst alone may put its largest cell anywhere on the grid. Measured for
    128 samples over +-0.05 (257 steps) at -18 dB SNR: 56% of single bursts pick a wrong cell and the median of 32
    per-burst cfo_search values is off by 6e-3 cycles/sample rms, while the pool of 32 always found the right
    peak, with 4.8e-4 rms (2.5e-4 from 128 bursts; 3.4e-4 from 128 at -21 dB). When the searched range is no
    wider than the peak (+-0.005 for 128 samples) single bursts cannot go far wrong and the pool is only about
    20% better than the median of their estimates. Not limited by an ambiguity range. The precision remains
    that of one reference length (peak about 1/len(reference) wide, the error a fraction of it falling slowly
    with the number of bursts), so over a frame much longer than the reference it is a coarse stage, as
    cfo_search is. Each burst may be given its own reference of the same length (add(x, reference)), for links
    that change their known sequence.

    What is added per cell: by default the squared correlation magnitude, so a strong burst counts for more.
    With normalize=True it is the magnitude divided by the norms of the reference and of the burst's own window
    (0..1, as detect), so a burst drowned in a loud pulse adds at most as much as any other.

    Start position: max_lag = 0 takes every burst as aligned with the reference to within a sample or two.
    With max_lag > 0 and common_lag=True the reference is taken to start at the same position in every burst and
    the best (offset, position) cell of the summed table wins; with common_lag=False each burst contributes its
    own best position per offset, which follows a delay that changes from burst to burst but lets every burst
    add its largest noise cell too (measured with 8 bursts of a 128-sample reference at -15 dB SNR, 65 positions,
    normalize=True: misses 7% with a common position, 34% without, when the delay is in fact common; 75% against
    34% when it differs per burst). `lag` is the common position, or the list of per-burst positions; `metric`
    is the mean per-burst contribution at the winner (with normalize=True: 0..1, about 1/sqrt(len(reference))
    on noise, more the more cells are searched).

    contrast() is the number of standard deviations by which the best cell's total exceeds the mean of the cells
    more than one peak width away (0.0 with fewer than 8 such cells): measured 12 (median; never below 6) for 32
    bursts at -18 dB as above against 2.6 (median; up to 8) on noise alone. forget < 1 multiplies the totals
    before each burst, a memory of about 1/(1-forget) bursts that follows a drifting offset at the price of a
    noisier estimate. The grid step 2*fmax/(num_steps-1) should not exceed about 0.5/len(reference) or the peak
    can fall between trials. Memory is one number per (offset, position) cell (plus one position per offset and
    burst when common_lag=False); no bursts are kept. Cost: num_steps*(max_lag+1) inner products of
    len(reference) samples per burst (about 4 Mi for 65 x 256 at max_lag 0; about 0.5 ms per burst for 101
    offsets, 65 positions, 128 samples, measured)."""

    def __init__(self, reference, fmax, num_steps=65, forget=1.0, max_lag=0, normalize=False, common_lag=True):
        self.reference = np.asarray(reference, np.complex128)
        self.freqs = np.linspace(-float(fmax), float(fmax), int(num_steps))
        self.forget = float(forget)
        self.max_lag, self.normalize, self.common_lag = int(max_lag), bool(normalize), bool(common_lag)
        self.count = 0
        self.scores = np.zeros(len(self.freqs))
        self._table = np.zeros((len(self.freqs), self.max_lag + 1))
        self._lags = []
        self._rot = np.exp(-2j * np.pi * self.freqs[:, None] * np.arange(len(self.reference))[None, :])

    def add(self, x, reference=None):
        """Take in one burst (the reference starts at x[0], or within x[0..max_lag]); returns the estimate with it
        included."""
        ref = self.reference if reference is None else np.asarray(reference, np.complex128)
        n, K = len(self.reference), self.max_lag + 1
        x = np.asarray(x, np.complex128)
        if len(ref) != n or len(x) < K - 1 + n:
            raise ValueError(f"burst of {len(x)} samples and reference of {len(ref)} must cover {K - 1 + n} and {n} samples")
        w = np.lib.stride_tricks.sliding_window_view(x[:K - 1 + n], n)
        c = np.abs((self._rot * np.conj(ref)[None, :]) @ w.T)
        if self.normalize:
            c = c / (np.linalg.norm(w, axis=1)[None, :] * float(np.linalg.norm(ref)) + 1e-12)
        else:
            c = c ** 2
        if self.forget != 1.0:
            self._table *= self.forget
            self.scores = self.scores * self.forget
        if self.common_lag:
            self._table += c
            self.scores = self._table.max(axis=1)
        else:
            self.scores = self.scores + c.max(axis=1)
            self._lags.append(c.argmax(axis=1))
        self.count += 1
        return self.estimate

    def _best(self):
        return int(np.argmax(self.scores))

    @property
    def estimate(self):
        if self.count == 0:
            return 0.0
        p = self.scores
        k = self._best()
        d = 0.0
        if 0 < k < len(p) - 1:
            den = p[k - 1] - 2 * p[k] + p[k + 1]
            d = 0.0 if den == 0 else float(np.clip(0.5 * (p[k - 1] - p[k + 1]) / den, -0.5, 0.5))
        step = self.freqs[1] - self.freqs[0] if len(p) > 1 else 0.0
        return float(self.freqs[k] + d * step)

    @property
    def lag(self):
        """The start position at the winning offset: one number (common_lag) or one per burst."""
        if self.common_lag:
            return int(np.argmax(self._table[self._best()])) if self.count else 0
        return [int(a[self._best()]) for a in self._lags]

    @property
    def metric(self):
        """Mean per-burst contribution at the winning offset (meaningful with forget = 1)."""
        return float(self.scores[self._best()] / self.count) if self.count else 0.0

    def contrast(self):
        """Standard deviations by which the best cell's total stands above the mean of the cells away from it."""
        if self.count == 0:
            return 0.0
        k = self._best()
        others = np.abs(self.freqs - self.freqs[k]) > 1.0 / len(self.reference)
        if np.sum(others) < 8:
            return 0.0
        return float((self.scores[k] - np.mean(self.scores[others])) / (np.std(self.scores[others]) + 1e-12))


def cfo_search_bursts(bursts, reference, fmax, num_steps=65, max_lag=0, common_lag=True):
    """Carrier offset by brute force over a list of bursts that each hold the same known `reference`: a
    CarrierSearchPool with normalize=True fed with every burst (see there for what is searched, what it costs and
    where it stops working). Returns (offset, lag, metric): the offset in cycles/sample; the common start
    position, or the list of per-burst positions when common_lag is False; and the mean normalised correlation
    per burst at the winner (0..1). Every burst must be at least max_lag + len(reference) long. No bursts gives
    (0.0, 0 or [], 0.0)."""
    pool = CarrierSearchPool(reference, fmax, num_steps, max_lag=max_lag, normalize=True, common_lag=common_lag)
    for x in bursts:
        pool.add(x)
    return pool.estimate, pool.lag, pool.metric


def derotate(x, f, n0=0, phase=0.0):
    """Remove a carrier offset: x * exp(-j(2*pi*f*(n0+n) + phase)), f in cycles/sample."""
    return np.asarray(x) * np.exp(-1j * (2 * np.pi * f * (n0 + np.arange(len(x))) + phase))


def phase_track(symbols, constellation, gain=0.05, gain2=0.0):
    """Decision-directed phase-locked loop over equalised symbols: at each symbol the phase error against the
    nearest point of `constellation` (a komm constellation or an array of points) steers a running phase (first-order with `gain`; gain2 > 0 adds a frequency term).
    Returns (corrected symbols, phase used per symbol). It can slip by a symmetry angle of the constellation at
    low SNR. A Python loop: about 24 Mi per 1000 symbols."""
    s = np.asarray(symbols, np.complex128)
    out = np.empty_like(s)
    ph = np.empty(len(s))
    p, w = 0.0, 0.0
    pts = np.asarray(constellation.matrix if hasattr(constellation, "matrix") else constellation, np.complex128).ravel()
    for i in range(len(s)):
        y = s[i] * np.exp(-1j * p)
        out[i], ph[i] = y, p
        d = pts[np.argmin(np.abs(pts - y))]
        e = (y * np.conj(d)).imag / max(abs(y) * abs(d), 1e-12)
        w += gain2 * e
        p += gain * e + w
    return out, ph


def pilot_phase_interp(symbols, pilot_idx, pilot_ref):
    """Phase (and amplitude) correction from known pilots scattered among symbols: the complex gain measured at
    each pilot is linearly interpolated across all symbols and divided out. Returns (corrected symbols, gain)."""
    s = np.asarray(symbols, np.complex128)
    g = s[pilot_idx] / np.asarray(pilot_ref)
    n = np.arange(len(s))
    gi = np.interp(n, pilot_idx, g.real) + 1j * np.interp(n, pilot_idx, g.imag)
    return s / np.where(np.abs(gi) < 1e-9, 1e-9, gi), gi


class PilotCarrierTracker:
    r"""
    Carrier tracker for a known pilot that recurs every `period` samples. It is a second-order loop that carries a phase and a frequency from one pilot to the next: each pilot is derotated by the current frequency, correlated with the reference to give the complex gain, and the phase error against the loop's prediction corrects both. Because the frequency is carried along, the phase advance between pilots is counted in whole turns too, so offsets far beyond the $\pm 0.5/\mathrm{period}$ ambiguity of the pilot spacing are followed, provided the starting frequency is within about $\pm 0.25/\mathrm{period}$ of the truth (beyond $\pm 0.5/\mathrm{period}$ it settles on an alias, with the right phase at the pilots and the wrong slope between them). A frequency ramp of $r$ cycles/sample per sample leaves a steady phase lag of $2\pi r\,\mathrm{period}^2/\mathrm{gain2}$ radians. The frequency estimate averages over about $1/\mathrm{gain2}$ pilots, so it is far less noisy than an estimate from one pilot. A pilot may be given shorter than the reference; only the leading part of the reference is then used, so a long pilot for acquisition can be followed by short ones. Cost: one correlation of the pilot length per pilot.

    Parameters:
        reference: The transmitted pilot (complex samples; zeros are allowed, e.g. two bursts with a gap).

        period: The number of samples between the starts of consecutive pilots.

        f0: The starting frequency in cycles/sample (e.g. from `cfo_search` on the first pilot). The default value is $0$.

        gain: The share of each phase error applied to the phase. The default value is $0.6$.

        gain2: The share of each phase error applied to the phase advance per period. The default value is $0.2$.

    Attributes:
        f: The tracked frequency in cycles/sample.

        phi: The tracked phase in radians (unwrapped) at the first sample of the last pilot.

    Examples:
        >>> ref = komm.KeyedSequence(length=64, key=7).sequence
        >>> frames = np.tile(np.concatenate([ref, np.zeros(136)]), 10)
        >>> x = frames * np.exp(2j * np.pi * 0.0031 * np.arange(2000))
        >>> trk = komm.PilotCarrierTracker(ref, period=200, f0=0.003)
        >>> gains = [trk.update(x[k * 200 : k * 200 + 64]) for k in range(10)]
        >>> bool(abs(trk.f - 0.0031) < 1e-5)
        True
    """

    def __init__(self, reference, period, f0=0.0, gain=0.6, gain2=0.2):
        self.reference = np.asarray(reference, np.complex128)
        self.period, self.gain, self.gain2 = int(period), float(gain), float(gain2)
        self.f, self.phi = float(f0), None

    def update(self, x, skipped=0):
        """Take the next pilot (x aligned with the reference, possibly shorter than it; `skipped` = number of pilots
        missed since the last call) and return its complex gain: magnitude as measured, phase as tracked at the
        pilot's first sample."""
        x = np.asarray(x, np.complex128)[:len(self.reference)]
        ref = self.reference[:len(x)]
        centre = (len(x) - 1) / 2.0
        w = 2 * np.pi * self.f
        g = np.vdot(ref, x * np.exp(-1j * w * (np.arange(len(x)) - centre))) / max(float(np.vdot(ref, ref).real), 1e-30)
        if self.phi is None:
            self.phi = float(np.angle(g)) - w * centre
        else:
            steps = 1 + int(skipped)
            pred = self.phi + w * self.period * steps
            e = float(np.angle(g * np.exp(-1j * (pred + w * centre))))
            self.phi = pred + self.gain * e
            self.f += self.gain2 * e / (2 * np.pi * self.period * steps)
        return complex(abs(g) * np.exp(1j * self.phi))

    def phase(self, offsets):
        """Carrier phase in radians at sample offsets counted from the start of the last pilot (any offsets, e.g. the
        data that follows it), extrapolated from the tracked phase and frequency."""
        return self.phi + 2 * np.pi * self.f * np.asarray(offsets, float)
def pilot_phase_line(symbols, pilot_idx, pilot_ref, max_slope=None):
    """One common phase line (a constant phase plus a constant phase step per symbol, i.e. a residual carrier offset)
    fitted through ALL known pilots scattered among symbols, and removed from every symbol. Returns
    (corrected symbols, phase, slope): corrected[n] = symbols[n] * exp(-j(phase + slope*n)), phase in radians at
    symbol 0, slope in radians per symbol (divide by 2*pi for cycles/symbol). pilot_ref is the sent pilot value(s),
    a scalar or one per pilot. The fit is coherent: it takes the slope at which the pilots, multiplied by
    conj(pilot_ref), add up to the largest sum (searched over +-max_slope, default pi / the smallest pilot spacing,
    the largest step equally spaced pilots can tell apart), so phases near +-pi do not wrap, weak pilots count
    less, and the noise of N pilots is averaged: the phase error is about 1/sqrt(2*N*SNR) radians, against
    1/sqrt(2*SNR) per pilot for pilot_phase_interp. Two numbers describe the whole stretch: it does not follow a
    phase that bends within it, and it leaves amplitudes alone. Cost: about 4*N + 40 sums over N pilots (under
    1 Mi for 60 pilots)."""
    s = np.asarray(symbols, np.complex128)
    idx = np.asarray(pilot_idx, int)
    g = s[idx] * np.conj(pilot_ref)
    n = idx - idx.mean()
    span = max(float(idx.max() - idx.min()), 1.0)
    if max_slope is None:
        max_slope = np.pi / max(float(np.min(np.diff(np.sort(idx)))), 1.0) if len(idx) > 1 else 0.0
    slope = 0.0
    if len(idx) > 1 and max_slope > 0:
        step = np.pi / (2 * span)                      # a quarter of the peak's width
        half = int(np.ceil(max_slope / step))
        for b in (step * np.arange(-half, half + 1), None):
            if b is None:
                b = slope + step / 8 * np.arange(-10, 11)
            p = np.abs(np.exp(-1j * b[:, None] * n[None, :]) @ g)
            k = int(np.argmax(p))
            d = 0.0
            if 0 < k < len(b) - 1:
                den = p[k - 1] - 2 * p[k] + p[k + 1]
                d = 0.0 if den == 0 else float(np.clip(0.5 * (p[k - 1] - p[k + 1]) / den, -0.5, 0.5))
            slope = float(b[k] + d * (b[1] - b[0]))
    phase = float(np.angle(np.sum(g * np.exp(-1j * slope * n))) - slope * idx.mean())
    phase = float((phase + np.pi) % (2 * np.pi) - np.pi)
    return s * np.exp(-1j * (phase + slope * np.arange(len(s)))), phase, slope


def clock_drift_fit(positions, times):
    """Least-squares line through preamble arrival positions (samples, may be fractional) measured at `times`
    (samples of your own clock). Returns (drift, offset): arrival = offset + drift * time; drift is the sample-clock
    error as a fraction (1e-6 = 1 ppm)."""
    a, b = np.polyfit(np.asarray(times, np.float64), np.asarray(positions, np.float64), 1)
    return float(a), float(b)


def fractional_peak(c, k):
    """Sub-sample position of a correlation peak: parabola through |c| at k-1, k, k+1. Returns k + fraction.
    Approximate (the true peak shape is rarely a parabola): expect errors up to about 0.2 sample."""
    if k <= 0 or k >= len(c) - 1:
        return float(k)
    a, b, d = abs(c[k - 1]), abs(c[k]), abs(c[k + 1])
    den = a - 2 * b + d
    return float(k) if den == 0 else float(k + np.clip(0.5 * (a - d) / den, -0.5, 0.5))


def resample(x, ratio=1.0, offset=0.0, num_output_samples=None):
    """Read x at positions offset + ratio*m (m = 0, 1, ...), by cubic interpolation. ratio = 1 + drift undoes a
    sample clock that runs slow by `drift`; offset applies a fractional delay. Good for signals occupying less
    than about half the band; wider signals lose a little at the band edge. Cost: about 0.45 Mi per 1000 samples."""
    x = np.asarray(x, np.complex128)
    if num_output_samples is None:
        num_output_samples = int((len(x) - 1 - offset) / ratio) + 1
    pos = offset + ratio * np.arange(num_output_samples)
    i = np.floor(pos).astype(int)
    u = pos - i
    xp = np.concatenate([[x[0]], x, [x[-1], x[-1]]])
    i = np.clip(i, 0, len(x) - 1) + 1
    a, b, c, d = xp[i - 1], xp[i], xp[i + 1], xp[np.minimum(i + 2, len(xp) - 1)]
    return b + 0.5 * u * (c - a + u * (2 * a - 5 * b + 4 * c - d + u * (3 * (b - c) + d - a)))


def fractional_delay(x, delay):
    """Delay x by `delay` samples, any real number (negative advances): y[n] = x(n - delay), read from the
    band-limited signal through the samples, by a linear phase across the FFT of x. Exact at every frequency, so a
    signal that fills the band (one sample per symbol) loses nothing, where cubic interpolation dulls the band edge.
    The shift is circular: what leaves one end re-enters at the other, so x should begin and end in silence or noise.
    Cost: one FFT and one inverse FFT of len(x)."""
    x = np.asarray(x, np.complex128)
    return np.fft.ifft(np.fft.fft(x) * np.exp(-2j * np.pi * np.fft.fftfreq(len(x)) * float(delay)))


def timing_search(x, reference, positions, span=1.0, step=0.05):
    """Sub-sample timing from known pieces. `reference` is believed to start near each integer index in `positions`
    of x (one index, or several for a sequence sent more than once); every offset d in -span..span, `step` apart, is
    scored by the summed magnitude of the correlation of reference with x read at positions + d, x being taken as
    band-limited between its samples (the same exact shift as fractional_delay, circular likewise). Returns
    (offset, score) of the best d; fractional_delay(x, -offset) then puts the pieces on the integer `positions`.
    Magnitudes are added, so a phase change between the pieces does not matter, but a carrier offset large enough to
    turn the phase within one piece (about 0.2/len(reference) cycles/sample) weakens the score. Resolution is `step`.
    Cost: one FFT of len(x) plus a product of len(x) * len(positions) * (2*span/step + 1) terms, about 0.1 M
    multiply-adds for 1000 samples, two positions and the defaults."""
    x = np.asarray(x, np.complex128)
    n = len(x)
    reference = np.asarray(reference, np.complex128)
    pos = np.atleast_1d(np.asarray(positions, np.float64))
    d = np.arange(-float(span), float(span) + 0.5 * step, step)
    fr = np.fft.fftfreq(n)
    w = np.fft.fft(x) * np.conj(np.fft.fft(reference, n)) / n
    t = (pos[None, :] + d[:, None]).ravel()
    c = (np.exp(2j * np.pi * t[:, None] * fr[None, :]) @ w).reshape(len(d), len(pos))
    score = np.abs(c).sum(1)
    k = int(np.argmax(score))
    return float(d[k]), float(score[k])
