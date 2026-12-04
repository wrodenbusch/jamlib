"""Shared helpers for the IQ-extension unit tests (one test_<module>.py per topic module)."""
import numpy as np

import komm
from komm import coding
from komm import equalization as chan
from komm import impairments as hw
from komm import interference as interf
from komm import measurement as meas
from komm import pipe, radar
from komm import synchronization as sync
from komm import waveforms as mod

CON = {"bpsk": (komm.PSKConstellation(2), komm.ReflectedLabeling(1)),
       "qpsk": (komm.PSKConstellation(4, phase_offset=1 / 8), komm.ReflectedLabeling(2)),
       "qam16": (komm.QAMConstellation(16, deltas=2 / np.sqrt(10)), komm.ReflectedRectangularLabeling(4))}


def kmap(bits, s):
    con, lab = CON[s]
    return con.indices_to_symbols(lab.bits_to_indices(np.asarray(bits)))


def kdemap(sym, nv, s):
    return mod.llr(sym, nv, *CON[s])

R = np.random.default_rng(1234)
def cn(n, p=1.0):
    return np.sqrt(p / 2) * (R.standard_normal(n) + 1j * R.standard_normal(n))


def rbits(n):
    return R.integers(0, 2, n).astype(np.uint8)
