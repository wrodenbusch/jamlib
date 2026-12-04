"""Measurements for your own experiments on recordings (and for adapting on the air)."""
import numpy as np


def psd(x, fft_size=256):
    """Averaged power spectrum (Welch, Hann window, half-overlapping segments). Returns (freqs, power) with freqs in
    cycles/sample ascending from -0.5; power is scaled so its mean equals the mean power of x."""
    x = np.asarray(x, np.complex128)
    w = np.hanning(fft_size)
    step = fft_size // 2
    segs = [x[i:i + fft_size] * w for i in range(0, len(x) - fft_size + 1, step)]
    if not segs:
        segs = [np.concatenate([x, np.zeros(fft_size - len(x))]) * w]
    P = np.mean(np.abs(np.fft.fft(np.array(segs), axis=1)) ** 2, 0) / float(np.sum(w ** 2))
    return np.fft.fftshift(np.fft.fftfreq(fft_size)), np.fft.fftshift(P)


def papr_db(x):
    """Peak-to-average power ratio of a waveform in dB."""
    p = np.abs(np.asarray(x)) ** 2
    return float(10 * np.log10(p.max() / max(p.mean(), 1e-30)))


def delay_spread(h, floor=0.05):
    """From channel taps: returns (rms_delay_spread, excess_delay) in samples, ignoring taps below `floor` of the
    strongest (estimation noise). rms is power-weighted; excess is last minus first significant tap."""
    a = np.abs(np.asarray(h)) ** 2
    a = np.where(a >= (floor ** 2) * a.max(), a, 0.0)
    k = np.arange(len(a))
    m = float(np.sum(k * a) / a.sum())
    nz = np.nonzero(a)[0]
    return float(np.sqrt(np.sum((k - m) ** 2 * a) / a.sum())), int(nz[-1] - nz[0])


def coherence_bandwidth(h, level=0.5):
    """From channel taps: the frequency separation (cycles/sample) at which the channel's frequency response
    decorrelates to `level`."""
    H = np.fft.fft(np.asarray(h, np.complex128), 1024)
    ac = np.abs(np.fft.ifft(np.abs(np.fft.fft(H)) ** 2))
    ac = ac / ac[0]
    below = np.nonzero(ac[:512] < level)[0]
    return float((below[0] if len(below) else 512) / 1024.0)


def coherence_time(taps_over_time, dt, level=0.5):
    """From a list of tap estimates of one link taken every dt (any time unit): the lag at which their correlation
    falls to `level`, in the same unit (returns the full span if it never does). Estimation noise in the taps makes
    the answer look shorter than it is. Also returns the correlation curve."""
    H = np.asarray(taps_over_time, np.complex128)
    n = len(H)
    cor = np.array([abs(np.sum(H[k:] * np.conj(H[:n - k]))) / max(np.sqrt(np.sum(np.abs(H[k:]) ** 2) * np.sum(np.abs(H[:n - k]) ** 2)), 1e-30)
                    for k in range(n)])
    below = np.nonzero(cor < level)[0]
    return float((below[0] if len(below) else n) * dt), cor


def doppler_spectrum(gain_over_time, dt):
    """From one complex gain sampled every dt seconds (e.g. the strongest tap, block after block): returns
    (freqs_hz, power) of its fluctuation. A steady frequency offset appears as a single line, fading as a spread."""
    g = np.asarray(gain_over_time, np.complex128)
    P = np.abs(np.fft.fftshift(np.fft.fft(g * np.hanning(len(g)), 4 * len(g)))) ** 2
    return np.fft.fftshift(np.fft.fftfreq(4 * len(g), dt)), P


def snr_m2m4(symbols):
    """Blind SNR estimate (linear ratio) for constant-magnitude symbols (PSK) in complex Gaussian noise, from the
    second and fourth moments. Needs a few hundred symbols; unreliable below about -3 dB."""
    a = np.abs(np.asarray(symbols)) ** 2
    m2, m4 = float(a.mean()), float((a ** 2).mean())
    s = np.sqrt(max(2 * m2 * m2 - m4, 0.0))
    return float(s / max(m2 - s, 1e-12))


def evm_snr(symbols, reference):
    """SNR (linear) of received symbols against the symbols actually sent, after the best single complex gain:
    returns (snr, gain)."""
    s, r = np.asarray(symbols, np.complex128), np.asarray(reference, np.complex128)
    g = np.vdot(r, s) / max(np.vdot(r, r).real, 1e-30)
    e = s - g * r
    return float(np.abs(g) ** 2 * np.mean(np.abs(r) ** 2) / max(np.mean(np.abs(e) ** 2), 1e-30)), complex(g)


def spectrogram(x, fft_size=64, hop=None):
    """Power over time and frequency: rows are consecutive windows (hop samples apart, default fft_size), columns are
    frequencies ascending from -0.5 cycles/sample."""
    x = np.asarray(x, np.complex128)
    hop = hop or fft_size
    n = (len(x) - fft_size) // hop + 1
    idx = np.arange(fft_size)[None, :] + hop * np.arange(n)[:, None]
    return np.fft.fftshift(np.abs(np.fft.fft(x[idx] * np.hanning(fft_size), axis=1)) ** 2, axes=1)


def read_recording(samples_bytes):
    """Interpret the raw contents of a .sigmf-data recording (complex64, little-endian) as an array. Entries cannot
    open files; your own experiment scripts can, and may pass the bytes here."""
    return np.frombuffer(samples_bytes, np.complex64)
