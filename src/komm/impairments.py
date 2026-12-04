"""Corrections for imperfect radio hardware."""
import numpy as np


def remove_dc(x):
    """Subtract the mean of x. Returns (y, dc). Also removes any part of your own signal that sits exactly at the
    centre frequency over this stretch."""
    x = np.asarray(x, np.complex128)
    dc = x.mean()
    return x - dc, complex(dc)


def iq_imbalance_estimate(x):
    """Blind estimate of receiver I/Q gain and phase mismatch from signal statistics, for a zero-mean signal whose
    true I and Q are uncorrelated with equal power (noise and most modulations qualify; a strong unmodulated tone
    does not unless it is well off centre). Model: I' = I, Q' = g * (Q cos(phi) + I sin(phi)).
    Returns (g, phi). Accuracy improves as 1/sqrt(samples)."""
    x = np.asarray(x, np.complex128)
    i, q = x.real, x.imag
    pi = float(np.mean(i * i))
    pq = float(np.mean(q * q))
    c = float(np.mean(i * q))
    g = np.sqrt(pq / max(pi, 1e-18))
    s = c / max(np.sqrt(pi * pq), 1e-18)
    return float(g), float(np.arcsin(np.clip(s, -1, 1)))


def iq_correct(x, g, phi):
    """Undo the mismatch model of iq_imbalance_estimate. Returns the corrected complex signal."""
    x = np.asarray(x, np.complex128)
    i = x.real
    q = (x.imag / g - i * np.sin(phi)) / np.cos(phi)
    return i + 1j * q


def image_rejection_db(g, phi):
    """How far below the wanted signal its mirror image (at the negated frequency) sits for a given mismatch."""
    a = 1 + g * np.exp(-1j * phi)
    b = 1 - g * np.exp(1j * phi)
    return float(20 * np.log10(abs(a) / max(abs(b), 1e-12)))


def agc(x, target_rms=1.0):
    """Scale x to a given RMS. Returns (y, gain)."""
    r = float(np.sqrt(np.mean(np.abs(x) ** 2)))
    g = target_rms / max(r, 1e-12)
    return np.asarray(x) * g, g


_LOADING = {1: 0.80, 2: 1.71, 3: 2.15, 4: 2.51, 5: 2.82, 6: 3.11, 7: 3.37, 8: 3.61}


def loading_factor(num_bits):
    """Full-scale level, in units of the per-component standard deviation, at which a uniform quantiser with that
    many num_bits per component gives the least total distortion (clipping plus rounding) for a Gaussian input.
    1 bit means sign only: the value is then the best reconstruction magnitude."""
    return _LOADING[int(min(max(num_bits, 1), 8))]


def quantizer_snr_db(num_bits):
    """Signal to distortion ratio of that best-loaded uniform quantiser on a Gaussian input (about 4.4, 9.3, 14.3,
    19.4 dB for 1-4 num_bits, then roughly 5.5 dB per extra bit)."""
    t = {1: 4.40, 2: 9.25, 3: 14.27, 4: 19.38, 5: 24.57, 6: 29.83, 7: 35.17, 8: 40.57}
    return t[int(min(max(num_bits, 1), 8))]
