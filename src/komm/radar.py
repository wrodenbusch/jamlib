"""Pulse design and echo processing for sensing a moving reflector."""
import numpy as np

C_LIGHT = 299792458.0


def lfm_pulse(n, bandwidth=1.0):
    """Linear-FM (chirp) pulse of n unit-magnitude samples sweeping `bandwidth` of the sample rate, centred.
    After matched filtering its range resolution is about 1/bandwidth samples; a Doppler shift moves its range
    peak by shift*n/bandwidth samples (range-Doppler coupling)."""
    t = np.arange(n) - (n - 1) / 2
    return np.exp(1j * np.pi * bandwidth * t * t / n)


def phase_coded_pulse(n, seed=1, num_phases=4):
    """Unit-magnitude pulse of n samples with a reproducible pseudo-random phase (num_phases equally spaced values).
    Range resolution one sample; sidelobes about 1/sqrt(n) of the peak; a Doppler shift comparable to 1/n
    cycles/sample decorrelates it."""
    r = np.random.default_rng([int(seed) % (2 ** 63), 13])
    return np.exp(2j * np.pi * r.integers(0, num_phases, n) / num_phases)


def matched_filter(x, reference, max_delay):
    """Range profile: y[d] = sum_n x[n+d] conj(reference[n]) for d = 0..max_delay, with x[0] the instant reference[0] was
    emitted. Samples of x beyond len(x) count as zero. Cost: about 0.3 Mi per 2000 samples."""
    x = np.asarray(x, np.complex128)
    reference = np.asarray(reference, np.complex128)
    fft_size = 1 << int(np.ceil(np.log2(len(x) + len(reference))))
    c = np.fft.ifft(np.fft.fft(x, fft_size) * np.conj(np.fft.fft(reference, fft_size)))
    return c[:max_delay + 1]


def range_doppler(profiles, fft_size=None, remove_static=True, window=True):
    """Range-Doppler map from range profiles taken at a constant repetition interval. profiles: (npulse, nrange),
    one matched_filter output per pulse. remove_static subtracts the average profile (anything that does not
    change from pulse to pulse, including speed zero). An FFT along the pulses then separates speeds.
    Returns the power map (fft_size, nrange); row k is Doppler k/fft_size cycles per repetition interval, rows above
    fft_size/2 being negative. Doppler beyond +-0.5 cycle per interval folds over."""
    M = np.asarray(profiles, np.complex128)
    if remove_static:
        M = M - M.mean(0)
    if window:
        M = M * np.hanning(M.shape[0] + 2)[1:-1, None]
    fft_size = fft_size or 4 * (1 << int(np.ceil(np.log2(M.shape[0]))))
    return np.abs(np.fft.fft(M, fft_size, axis=0)) ** 2


def remove_periodic(profiles, period, offset=0):
    """Subtract from each range profile the average of the profiles at the same position within a cycle of `period`
    pulses (profile i has position (i + offset) % period). profiles: (npulse, nrange), as for range_doppler.
    This removes everything that repeats exactly every `period` pulses: static returns and their range sidelobes
    even when the emitted content or energy differs from pulse to pulse but recurs cyclically (a frame with a fixed
    preamble, pilots or a silent gap), which the single average of remove_static leaves behind at Doppler multiples
    of 1/period cycle per repetition interval. A reflector whose Doppler is a multiple of 1/period cycle per
    interval (speed zero included) is removed with it; others lose about period/npulse of their power.
    Returns an array like profiles. Cost: negligible."""
    M = np.array(profiles, np.complex128)
    pos = (np.arange(M.shape[0]) + int(offset)) % int(period)
    for p in range(int(period)):
        sel = pos == p
        if sel.any():
            M[sel] -= M[sel].mean(0)
    return M


def mirror_ratio(power):
    """Doppler asymmetry of a range-Doppler map (rows in FFT order, as returned by range_doppler): each cell's power
    divided by the power of the cell at the opposite Doppler and the same range (row -k). A return whose strength
    changes from pulse to pulse while its phase stays put (a static reflector under an emission of uneven energy)
    spreads equally to +k and -k and scores about 1; a reflector at one constant speed sits on one side only and
    scores high. Rows 0 and fft_size/2 are their own mirror and score 1. In noise alone the ratio exceeds r with
    probability 1/(1 + r), so it is a test to combine with a power threshold, not a detector. Two reflectors at
    opposite speeds and the same range hide each other. Returns an array like power. Cost: negligible."""
    p = np.asarray(power, np.float64)
    return p / (np.roll(p[::-1], 1, axis=0) + 1e-300)


def doppler_scan(profiles, times, freqs, remove_static=True):
    """Doppler spectrum of range profiles taken at arbitrary instants (a staggered or jittered repetition interval).
    profiles: (npulse, nrange), one matched_filter output per pulse; times: the instant of each pulse; freqs: the
    Doppler shifts to try, in the reciprocal unit of times (seconds and Hz, or samples and cycles/sample).
    Returns power[i, d] = |sum_m profiles[m, d] exp(-2j pi freqs[i] times[m])|^2, shape (len(freqs), nrange).
    remove_static subtracts the average profile first, as in range_doppler. With evenly spaced pulses a line
    repeats at full height every repetition rate; with uneven spacing the copy k repetition rates away is weakened
    to |mean_m exp(2j pi k jitter_m / interval)|^2 of the true line (jitter_m = how far pulse m is from an even
    grid), and a noise-like floor of about 1/npulse of the line spreads over all other frequencies. A line is
    about 1/(times[-1] - times[0]) wide, so freqs must be at least that dense to find it. No window is applied.
    Cost: len(freqs) * npulse * nrange complex multiply-adds (no FFT): about 13 M for 520 x 96 x 262."""
    M = np.asarray(profiles, np.complex128)
    if remove_static:
        M = M - M.mean(0)
    t = np.asarray(times, np.float64).ravel()
    f = np.asarray(freqs, np.float64).ravel()
    return np.abs(np.exp(-2j * np.pi * f[:, None] * t[None, :]) @ M) ** 2


class StreamedRangeDoppler:
    """Range-Doppler map of a continuous emission, built up as the samples arrive.

    The emitted waveform (any content: data, pilots, gaps) is cut into chunks of `chunk` samples. Each chunk is
    correlated with what was heard `delays[j]` samples later, giving one range profile per chunk
    (P[c, j] = sum_n heard[s_c + delays[j] + n] conj(emitted[s_c + n]), s_c the chunk's first sample), and the
    profile is added at once into a running Doppler sum over `freqs` (cycles per sample; Hz / fs). Only the sums
    are kept, so memory and the cost of a step do not grow with the length of the observation, and power() can be
    read after any push.

    push(emitted=None, heard=None) appends samples to either stream; both run on one clock (heard[i] is what the
    antenna received at the instant emitted[i] left), may arrive in pieces of any size and at different times, and
    every chunk is processed as soon as its last delayed sample has been heard. Returns the number of chunks added.

    power() returns |Z|^2, shape (len(freqs), len(delays)), with Z[i, j] = sum_c P[c, j] exp(-2j pi freqs[i] s_c)
    minus the static part:
      remove_static=True      the average profile, as in doppler_scan (the two agree exactly for equal chunks);
      remove_static="energy"  the average profile scaled by each chunk's emitted energy: a static return of gain g
                              gives P[c] = g * energy_c, so this also removes it when the energy differs from
                              chunk to chunk (gaps, amplitude changes), which the plain average leaves behind as
                              lines at the Doppler of the energy pattern's repetition;
      remove_static=False     nothing.
    Speed zero is removed with the static part. Read `chunks` for the number of chunks summed so far.

    Limits: a Doppler shift f loses sinc(f * chunk)^2 of its power inside a chunk, so chunk must stay well below
    1 / max|f|; a line is about 1 / (chunks * chunk) cycles per sample wide, so freqs must be at least that dense;
    with evenly spaced chunks the spectrum repeats every 1 / chunk. Content other than the wanted echo (noise,
    other emitters, the range sidelobes of the waveform's own strong static returns) stays as a floor that falls
    relative to the peak in proportion to the number of samples summed; a waveform that repeats itself gives
    range sidelobes that do not average out. No window is applied. A reflector that moves by more than a delay
    cell during the observation smears across cells.
    Cost per chunk: len(delays) * chunk multiply-adds for the profile plus len(freqs) * len(delays) for the Doppler
    sum (no FFT): about 0.1 M for 311 delays, 301 freqs, chunk 40. power() costs len(freqs) * len(delays)."""

    def __init__(self, delays, freqs, chunk, remove_static=True):
        self.delays = np.asarray(delays, np.int64).ravel()
        self.freqs = np.asarray(freqs, np.float64).ravel()
        self.chunk = int(chunk)
        if self.chunk < 1 or self.delays.size == 0 or self.delays.min() < 0:
            raise ValueError("chunk must be positive and delays non-negative")
        if remove_static not in (True, False, "energy"):
            raise ValueError("remove_static must be True, False or 'energy'")
        self.remove_static = remove_static
        self.chunks = 0
        self._emitted = np.zeros(0, np.complex128)
        self._heard = np.zeros(0, np.complex128)
        self._e0 = 0                                    # stream index of _emitted[0]
        self._h0 = 0                                    # stream index of _heard[0]
        self._next = 0                                  # stream index of the next chunk's first sample
        shape = (self.freqs.size, self.delays.size)
        self._acc = np.zeros(shape, np.complex128)                  # sum_c e_c P_c
        self._rot = np.zeros(self.freqs.size, np.complex128)        # sum_c e_c
        self._rot_energy = np.zeros(self.freqs.size, np.complex128)  # sum_c e_c energy_c
        self._profile = np.zeros(self.delays.size, np.complex128)   # sum_c P_c
        self._energy = 0.0

    def push(self, emitted=None, heard=None):
        if emitted is not None:
            self._emitted = np.concatenate([self._emitted, np.asarray(emitted, np.complex128).ravel()])
        if heard is not None:
            self._heard = np.concatenate([self._heard, np.asarray(heard, np.complex128).ravel()])
        L, dmax = self.chunk, int(self.delays.max())
        ready = min(self._e0 + len(self._emitted) - self._next,
                    self._h0 + len(self._heard) - dmax - self._next) // L
        done = 0
        n = np.arange(L)
        while done < ready:
            cnt = min(ready - done, 64)
            s = self._next + L * np.arange(cnt)
            S = self._emitted[(s - self._e0)[:, None] + n[None, :]]
            H = self._heard[(s - self._h0)[:, None, None] + self.delays[None, :, None] + n[None, None, :]]
            P = np.einsum("cdn,cn->cd", H, np.conj(S))
            E = np.exp(-2j * np.pi * np.outer(self.freqs, s))
            en = np.sum(np.abs(S) ** 2, axis=1)
            self._acc += E @ P
            self._rot += E.sum(axis=1)
            self._rot_energy += E @ en
            self._profile += P.sum(axis=0)
            self._energy += float(en.sum())
            self._next += cnt * L
            done += cnt
        if done:
            self.chunks += done
            ke = min(self._next - self._e0, len(self._emitted))
            self._emitted, self._e0 = self._emitted[ke:], self._e0 + ke
            kh = min(self._next + int(self.delays.min()) - self._h0, len(self._heard))
            self._heard, self._h0 = self._heard[kh:], self._h0 + kh
        return done

    def power(self):
        Z = self._acc
        if self.remove_static == "energy" and self._energy > 0:
            Z = Z - np.outer(self._rot_energy, self._profile) / self._energy
        elif self.remove_static is True and self.chunks:
            Z = Z - np.outer(self._rot, self._profile) / self.chunks
        return np.abs(Z) ** 2


def cfar(power, guard=2, train=8, factor=12.0):
    """Cell-averaging constant-false-alarm detector along the last axis: a cell is a detection when it exceeds
    `factor` times the mean of the `train` cells on each side beyond `guard` guard cells (edges wrap).
    Returns a boolean array like power."""
    p = np.asarray(power, np.float64)
    tot = np.zeros_like(p)
    for s in range(guard + 1, guard + train + 1):
        tot += np.roll(p, s, -1) + np.roll(p, -s, -1)
    return p > factor * tot / (2 * train)


def peak(power, refine=True):
    """Strongest cell of a 2-D map with sub-cell refinement (parabola along each axis; the first axis wraps).
    Returns (row, col, value, ratio_to_median) with row, col fractional; row is returned in -n/2..n/2."""
    P = np.asarray(power, np.float64)
    k, d = np.unravel_index(int(np.argmax(P)), P.shape)
    n = P.shape[0]

    def para(a, b, c):
        den = a - 2 * b + c
        return 0.0 if den == 0 else float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))
    dk = para(P[(k - 1) % n, d], P[k, d], P[(k + 1) % n, d]) if refine else 0.0
    dd = para(P[k, d - 1], P[k, d], P[k, d + 1]) if refine and 0 < d < P.shape[1] - 1 else 0.0
    kk = k + dk
    if kk > n / 2:
        kk -= n
    return float(kk), float(d + dd), float(P[k, d]), float(P[k, d] / max(np.median(P), 1e-30))


def synth_echo(emitted, delay, doppler_hz, amplitude, fs, n0=0):
    """For your own experiments: what a single ideal point reflector returns for a waveform you emitted. The
    waveform is delayed by `delay` samples (may be fractional), scaled by `amplitude` and shifted by doppler_hz.
    Returns len(emitted) samples on the emitter's clock (the tail that would arrive later is cut); n0 is the sample
    index of emitted[0] so that the Doppler phase runs on across consecutive pieces. No noise, leakage, clutter or
    other emitters: add those yourself."""
    x = np.asarray(emitted, np.complex128)
    d0 = int(np.floor(delay))
    fr = delay - d0
    y = np.zeros(len(x), np.complex128)
    if d0 < len(x):
        y[d0:] = x[:len(x) - d0]
        if fr > 0:
            y[1:] = (1 - fr) * y[1:] + fr * y[:-1]
    return amplitude * y * np.exp(2j * np.pi * doppler_hz * (n0 + np.arange(len(x))) / fs)


def delay_to_range_m(delay_samples, cfg):
    """Round-trip delay in samples -> one-way distance in metres (c / (2 fs) per sample)."""
    return float(delay_samples) * C_LIGHT / (2.0 * cfg["fs"])


def range_m_to_delay(range_m, cfg):
    """One-way distance in metres -> round-trip delay in samples."""
    return 2.0 * float(range_m) * cfg["fs"] / C_LIGHT


def doppler_to_speed_mps(doppler_hz, carrier_hz):
    """Echo Doppler shift in Hz -> radial speed in m/s, positive when approaching (shift = 2 v f / c)."""
    return float(doppler_hz) * C_LIGHT / (2.0 * float(carrier_hz))


def speed_to_doppler_hz(speed_mps, carrier_hz):
    """Radial speed -> echo Doppler shift in Hz."""
    return 2.0 * float(speed_mps) * float(carrier_hz) / C_LIGHT


def ambiguity(pri_samples, cfg, carrier_hz):
    """What a pulse repetition interval allows: returns (unambiguous_range_m, unambiguous_speed_mps) where speeds
    within +-unambiguous_speed_mps are distinguishable."""
    r = pri_samples * C_LIGHT / (2.0 * cfg["fs"])
    v = (cfg["fs"] / pri_samples) / 2.0 * C_LIGHT / (2.0 * float(carrier_hz))
    return float(r), float(v)
