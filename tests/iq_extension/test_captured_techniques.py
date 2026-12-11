"""Tests for the blocks captured from competition entries (see EXTENSIONS.md)."""
import numpy as np

import komm
from komm import coding, equalization, interference, pipe
from komm import synchronization as sync
from komm import coding, equalization, interference, pipe, radar
from komm import coding, equalization, interference, pipe, synchronization


def test_successive_refinement_matches_single_quantizer():
    rng = np.random.default_rng(1)
    x = rng.uniform(-1.2, 1.2, 5000)
    sr = komm.SuccessiveRefinementQuantizer(stage_bits=[2, 1, 3], full_scale=1.0)
    stages = sr.encode(x)
    assert [int(s.max()) < (1 << b) for s, b in zip(stages, [2, 1, 3])] == [True] * 3
    full = pipe._dequantize(pipe._quantize(x, 6, 1.0), 6, 1.0)
    assert np.allclose(sr.decode(stages), full)
    errors = [np.mean((sr.decode(stages[:k]) - np.clip(x, -1, 1)) ** 2) for k in (1, 2, 3)]
    assert errors[0] > 3 * errors[1] > 9 * errors[2]


def test_shaped_quantize_moves_error_to_low_weight():
    rng = np.random.default_rng(2)
    n = 2048
    x = 0.5 * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    weight = np.ones(256)
    weight[96:160] = 0.01  # error matters little at the band edge
    taps = pipe.noise_shaping_filter(weight, num_taps=8)
    assert np.allclose(pipe.noise_shaping_filter(np.ones(256), 8), 0, atol=1e-6)

    def weighted_error(qi, qq):
        y = pipe._dequantize(qi, 3, 2.0) + 1j * pipe._dequantize(qq, 3, 2.0)
        e = np.abs(np.fft.fft((y - x).reshape(-1, 256), axis=1)) ** 2
        return float((e * weight).sum())

    plain = weighted_error(*pipe.shaped_quantize(x, 3, 2.0, []))
    shaped = weighted_error(*pipe.shaped_quantize(x, 3, 2.0, taps))
    assert shaped < 0.75 * plain
    q0 = pipe.shaped_quantize(x, 3, 2.0, [])
    assert np.array_equal(q0[0], pipe._quantize(x.real, 3, 2.0))


def test_cancel_echoes_and_cross_copy_prior():
    rng = np.random.default_rng(3)
    s = 1.0 - 2.0 * rng.integers(0, 2, 400)
    h = np.array([0.3, 1.0, 0.0, 0.6j])
    r = np.convolve(s, h)[:400]
    clean, keep = equalization.cancel_echoes(r, h, s)
    assert keep == 1
    assert np.allclose(clean[1:], s[:-1])
    untouched, _ = equalization.cancel_echoes(r, h, np.zeros(400))
    assert np.allclose(untouched, r)
    llr = np.array([[1.0, -2.0], [0.5, 4.0], [-1.0, 1.0]])
    prior = equalization.cross_copy_prior(llr)
    assert np.allclose(prior, [[-0.5, 5.0], [0.0, -1.0], [1.5, 2.0]])
    assert np.allclose(equalization.soft_bpsk([0.0, 100.0, -100.0]), [0.0, 1.0, -1.0])


def test_gap_detection():
    rng = np.random.default_rng(4)
    blocks = rng.standard_normal((6, 1000)) + 1j * rng.standard_normal((6, 1000))
    noise = blocks[0].copy()
    blocks[:, 300:340] *= 0.05
    start, depth = interference.find_gap(np.abs(blocks) ** 2, 40)
    assert abs(start - 300) <= 2 and depth > 0.9
    assert interference.gap_depth(blocks[2], start, 40) > 0.9
    assert abs(interference.gap_depth(noise, start, 40)) < 0.5
    wrapped = np.roll(blocks, -310, axis=1)  # gap straddles the block edge
    start2, depth2 = interference.find_gap(np.abs(wrapped) ** 2, 40)
    assert abs(start2 - 990) <= 2 and depth2 > 0.9


def test_chunks_round_trip_and_rejection():
    rng = np.random.default_rng(5)
    bits = rng.integers(0, 2, 1000).astype(np.uint8)
    rows = coding.chunks_encode(bits, 96)
    assert rows.shape == (11, 8 + 96 + 16)
    asm = komm.ChunkAssembler(1000, 96)
    bad = rows[3].copy()
    bad[20] ^= 1
    assert asm.add(bad) is None
    for i in (5, 0, 10, 1, 2, 4, 6, 7, 8, 9):
        assert asm.add(rows[i]) == i
    assert not asm.complete and list(asm.missing()) == [3]
    assert asm.add(rows[3]) == 3 and asm.complete
    assert np.array_equal(asm.message(), bits)


def _full_band_frame(rng, offset, noise=0.0):
    """Two copies of a keyed sequence around QPSK data, one sample per symbol, arriving `offset` samples late."""
    pre = komm.KeyedSequence(96, 77).sequence
    data = np.exp(1j * (np.pi / 4 + np.pi / 2 * rng.integers(0, 4, 600)))
    x = np.zeros(1000, np.complex128)
    x[20:20 + 792] = np.concatenate([pre, data, pre])
    y = sync.fractional_delay(x, offset)
    y = y + noise * (rng.standard_normal(1000) + 1j * rng.standard_normal(1000))
    return pre, data, x, y


def test_fractional_delay_is_exact_for_a_full_band_signal():
    rng = np.random.default_rng(5)
    _, _, x, _ = _full_band_frame(rng, 0.0)
    assert np.allclose(sync.fractional_delay(x, 3), np.roll(x, 3))
    assert np.allclose(sync.fractional_delay(x, -2.0), np.roll(x, -2))
    assert np.allclose(sync.fractional_delay(sync.fractional_delay(x, 0.5), 0.5), np.roll(x, 1))
    assert np.allclose(sync.fractional_delay(sync.fractional_delay(x, 0.37), -0.37), x)
    # a tone inside the band is delayed by exactly the phase its frequency calls for
    t = np.arange(256)
    tone = np.exp(2j * np.pi * 37 / 256 * t)
    assert np.allclose(sync.fractional_delay(tone, 0.3), np.exp(2j * np.pi * 37 / 256 * (t - 0.3)))
    # undoing a half-sample delay: exact here, visibly lossy by cubic interpolation of the same samples
    late = sync.fractional_delay(x, 0.5)
    exact = sync.fractional_delay(late, -0.5)[20:812]
    cubic = sync.resample(late, 1.0, 0.5, 1000)[20:812]
    err_exact = np.mean(np.abs(exact - x[20:812]) ** 2)
    err_cubic = np.mean(np.abs(cubic - x[20:812]) ** 2)
    assert err_exact < 1e-20 and err_cubic > 0.02


def test_timing_search_finds_sub_sample_offset():
    rng = np.random.default_rng(6)
    positions = [20, 20 + 96 + 600]
    for true in (-0.6, 0.0, 0.35, 0.5):
        pre, data, x, y = _full_band_frame(rng, true, noise=0.5)   # 3 dB per sample
        y = y * np.exp(1j * 1.1)                                     # unknown carrier phase
        offset, score = sync.timing_search(y, pre, positions)
        assert abs(offset - true) <= 0.1 and score > 0
        # one position alone also works, and the score matches a direct correlation at the best offset
        o1, s1 = sync.timing_search(y, pre, 20)
        assert abs(o1 - true) <= 0.15
        direct = abs(np.vdot(pre, sync.fractional_delay(y, -o1)[20:116]))
        assert abs(s1 - direct) < 1e-6 * direct
    # noiseless half-sample offset: integer timing leaves heavy self-interference, the corrected frame none
    pre, data, x, y = _full_band_frame(rng, 0.5)
    offset, _ = sync.timing_search(y, pre, positions)
    assert abs(offset - 0.5) < 1e-9
    fixed = sync.fractional_delay(y, -offset)[116:716]
    assert np.mean(np.abs(fixed - data) ** 2) < 1e-20
    assert np.mean(np.abs(y[116:716] - data) ** 2) > 0.2
    # a coarser grid over a wider span
    offset, _ = sync.timing_search(sync.fractional_delay(x, 1.75), pre, positions, span=2.0, step=0.25)
    assert abs(offset - 1.75) < 1e-9


def test_detect_cfo_finds_a_weak_frame_at_unknown_carrier_offset():
    rng = np.random.default_rng(11)
    pre = sync.KeyedSequence(96, 77).sequence.astype(np.complex128)

    def block(amp, f, noise=0.5):
        k = int(rng.integers(0, 97))
        data = np.exp(1j * (np.pi / 4 + np.pi / 2 * rng.integers(0, 4, 712)))
        x = noise * (rng.standard_normal(1000) + 1j * rng.standard_normal(1000))
        x[k:k + 904] += amp * np.concatenate([pre, data, pre]) * np.exp(2j * np.pi * (f * np.arange(904) + rng.random()))
        return x, k

    # noiseless: exact position, offset to the nearest grid point, with one copy or two
    x, k = block(1.0, 0.005, noise=0.0)
    for offsets in (0, [0, 808]):
        idx, f, metric = sync.detect_cfo(x, pre, 0.006, 25, offsets, max_index=96)
        assert idx == k and abs(f - 0.005) <= 0.00026 and metric > 5
    # weak frame (-8 dB per sample) at 0.005 cycles/sample: the offset-blind detector mostly misses it
    n, joint, blind = 60, 0, 0
    for _ in range(n):
        x, k = block(0.28, 0.005)
        joint += sync.detect_cfo(x, pre, 0.006, 25, [0, 808], max_index=96)[0] == k
        blind += sync.detect(x[:192], pre)[0] == k
    assert joint >= 54 and blind <= 40
    # noise alone scores well below a frame; an x too short for the copies returns no index
    quiet = 0.5 * (rng.standard_normal(1000) + 1j * rng.standard_normal(1000))
    assert sync.detect_cfo(quiet, pre, 0.006, 25, [0, 808], max_index=96)[2] < 2.5
    assert sync.detect_cfo(x[:900], pre, 0.006, 25, [0, 808]) == (None, 0.0, 0.0)
def _pilot_frames(ref, period, num, f0, rate, amp=1.0, noise=0.0, seed=3):
    """num frames of [pilot, QPSK data] under a carrier f0 + rate*n cycles/sample; returns (x, data, true f per frame)."""
    rng = np.random.default_rng(seed)
    nd = period - len(ref)
    data = np.exp(1j * (np.pi / 4 + np.pi / 2 * rng.integers(0, 4, (num, nd))))
    tx = np.concatenate([np.concatenate([amp * ref, d]) for d in data])
    n = np.arange(len(tx))
    x = tx * np.exp(2j * np.pi * (f0 * n + 0.5 * rate * n * n) + 0.7j)
    x = x + np.sqrt(noise / 2) * (rng.standard_normal(len(x)) + 1j * rng.standard_normal(len(x)))
    return x, data, f0 + rate * (np.arange(num) * period + (len(ref) - 1) / 2)


def test_pilot_carrier_tracker_follows_offset_beyond_spacing_ambiguity():
    ref = komm.KeyedSequence(128, 11).sequence
    period = 1000                                   # pilot spacing alone is ambiguous beyond +-0.0005
    x, data, f_true = _pilot_frames(ref, period, 30, 0.003, 0.0)
    trk = komm.PilotCarrierTracker(ref, period, f0=0.0032)        # start 0.4 of the ambiguity away
    for k in range(30):
        g = trk.update(x[k * period:k * period + 128])
    assert abs(trk.f - 0.003) < 1e-6 and abs(abs(g) - 1) < 1e-3
    y = x[29 * period + 128:30 * period] * np.exp(-1j * trk.phase(np.arange(128, period)))
    assert np.max(np.abs(y - data[29])) < 0.02      # data after the pilot comes out upright
    alias = komm.PilotCarrierTracker(ref, period, f0=0.0038)      # 0.8 of the ambiguity away: settles one alias off
    for k in range(30):
        alias.update(x[k * period:k * period + 128])
    assert abs(alias.f - 0.004) < 1e-5


def test_pilot_carrier_tracker_ramp_noise_and_gaps():
    ref = komm.KeyedSequence(256, 12).sequence
    period, num, rate = 1000, 120, 4e-9             # 4 kHz/s at 1 MHz sampling, 1 ms frames
    x, data, f_true = _pilot_frames(ref, period, num, -0.003, rate, amp=0.5, noise=1.4)
    f0, _ = komm.synchronization.cfo_search(x[:256], ref, 0.0045, 65)
    trk = komm.PilotCarrierTracker(ref, period, f0=f0)
    err_f, err_sym, single = [], [], []
    for k in range(num):
        if k in (50, 51):                           # two pilots lost
            continue
        g = trk.update(x[k * period:k * period + 256], skipped=2 if k == 52 else 0)
        single.append(komm.synchronization.cfo_search(x[k * period:k * period + 256], ref, 0.0045, 65)[0] - f_true[k])
        if k >= 20:
            err_f.append(trk.f - f_true[k])
            y = x[k * period + 256:(k + 1) * period] * np.exp(-1j * trk.phase(np.arange(256, period)))
            err_sym.append(np.mean(np.sign(y.real) != np.sign(data[k].real)))
    assert abs(abs(g) - 0.5) < 0.15
    assert np.sqrt(np.mean(np.square(err_f))) < 0.25 * np.std(single)    # far steadier than one pilot on its own
    assert np.sqrt(np.mean(np.square(err_f))) < 6e-5                      # and nowhere near an alias (1e-3 away)
    assert np.mean(err_sym) < 0.30                  # raw bit errors of QPSK at this noise are about 0.20
    lag = 2 * np.pi * rate * period ** 2 / trk.gain2
    assert lag < 0.2                                # documented steady phase lag for this ramp


def test_pilot_carrier_tracker_reference_with_gap():
    burst = komm.KeyedSequence(48, 13).sequence
    ref = np.concatenate([burst, np.zeros(80), burst])
    period = 500
    n = np.arange(20 * period)
    x = np.tile(np.concatenate([ref, np.zeros(period - len(ref))]), 20) * 0.8 * np.exp(2j * np.pi * -0.0021 * n)
    trk = komm.PilotCarrierTracker(ref, period, f0=-0.002)
    for k in range(20):
        g = trk.update(x[k * period:k * period + len(ref)])
    assert abs(trk.f + 0.0021) < 1e-6 and abs(abs(g) - 0.8) < 1e-3


def test_pilot_carrier_tracker_long_pilot_then_short_ones():
    ref = komm.KeyedSequence(256, 14).sequence
    period, num, f = 1000, 25, 0.0027
    rng = np.random.default_rng(5)
    lens = [256] * 3 + [64] * (num - 3)             # long pilots to acquire, short ones afterwards
    data = [np.exp(1j * (np.pi / 4 + np.pi / 2 * rng.integers(0, 4, period - m))) for m in lens]
    tx = np.concatenate([np.concatenate([ref[:m], d]) for m, d in zip(lens, data)])
    x = 0.9 * tx * np.exp(2j * np.pi * f * np.arange(len(tx)) - 1.1j)
    trk = komm.PilotCarrierTracker(ref, period, f0=0.0029)
    for k, m in enumerate(lens):
        g = trk.update(x[k * period:k * period + m])
        expected = 0.9 * np.exp(1j * (2 * np.pi * f * k * period - 1.1))
        if k >= 12:
            assert abs(g - expected) < 0.02        # gain is referred to the pilot's first sample at either length
    assert abs(trk.f - f) < 1e-6
    y = x[(num - 1) * period + 64:num * period] * np.exp(-1j * trk.phase(np.arange(64, period))) / 0.9
    assert np.max(np.abs(y - data[-1])) < 0.02
def test_estimate_taps_masked_ignores_removed_samples():
    rng = np.random.default_rng(7)
    h = np.array([1.0, 0.3j, -0.2, 0.1])
    err_zeroed, err_masked, noise = [], [], []
    for trial in range(200):
        ref = komm.KeyedSequence(128, trial).sequence.astype(np.complex128)
        z = np.convolve(ref, h)[:128] + 0.5 * (rng.standard_normal(128) + 1j * rng.standard_normal(128))
        removed = np.zeros(128, bool)
        start = int(rng.integers(0, 100))
        removed[start:start + 28] = True          # a burst that a blanker took out
        z = np.where(removed, 0, z)
        h0, _ = equalization.estimate_taps(z, ref, 4)
        h1, nv = equalization.estimate_taps_masked(z, ref, 4, ~removed)
        err_zeroed.append(np.sum(np.abs(h0 - h) ** 2))
        err_masked.append(np.sum(np.abs(h1 - h) ** 2))
        noise.append(nv)
    assert np.mean(err_masked) < 0.5 * np.mean(err_zeroed)
    assert abs(np.mean(noise) - 0.5) < 0.05       # the removed samples are not counted as noise
    # with nothing removed it is estimate_taps
    ref = komm.KeyedSequence(128, 3).sequence.astype(np.complex128)
    z = np.convolve(ref, h)[:128]
    a, na = equalization.estimate_taps(z, ref, 4)
    b, nb = equalization.estimate_taps_masked(z, ref, 4, np.ones(128, bool))
    assert np.allclose(a, b) and np.isclose(na, nb)
    # nothing usable: no estimate, and it says so
    c, nc = equalization.estimate_taps_masked(z, ref, 4, np.zeros(128, bool))
    assert not c.any() and nc == float("inf")
def _fading_frames(num_frames, lag, f, seed, amp=0.32, noise=0.5, loud=()):
    """Frames of 400 samples: reference at `lag` and again 200 later, a new Rayleigh gain per frame, carrier offset f."""
    rng = np.random.default_rng(seed)
    ref = sync.KeyedSequence(96, 77).sequence
    frames = []
    for t in range(num_frames):
        x = np.zeros(400, np.complex128)
        x[lag:lag + 96] = ref
        x[lag + 200:lag + 296] = ref
        g = (rng.standard_normal() + 1j * rng.standard_normal()) / np.sqrt(2)
        x = amp * g * x * np.exp(2j * np.pi * f * (400 * t + np.arange(400)))
        p = 16.0 if t in loud else noise
        frames.append(x + np.sqrt(p / 2) * (rng.standard_normal(400) + 1j * rng.standard_normal(400)))
    return ref, frames


def test_frame_sync_accumulates_timing_where_single_frames_fail():
    ref, frames = _fading_frames(300, lag=31, f=374e-6, seed=5, loud=range(10, 40))
    single = [sync.detect(x[:64 + 96], ref)[0] for x in frames]
    assert np.mean(np.array(single) == 31) < 0.9          # frame-by-frame timing is often wrong here
    fs = komm.FrameSync(ref, max_lag=64, spacing=200)
    for x in frames:
        fs.add(x)
    assert fs.lag == 31 and fs.num_frames == 300
    assert abs(fs.cfo - 374e-6) < 30e-6
    assert fs.metric > 3.0 / 96                            # well above the no-signal level of 1/len(reference)


def test_frame_sync_without_signal_and_without_spacing():
    rng = np.random.default_rng(6)
    ref = sync.KeyedSequence(96, 77).sequence
    fs = sync.FrameSync(ref, max_lag=64)
    for _ in range(200):
        fs.add(rng.standard_normal(400) + 1j * rng.standard_normal(400))
    assert fs.cfo is None and abs(fs.metric - 1.0 / 96) < 0.5 / 96
    clean = np.zeros(400, np.complex128)
    clean[20:116] = 0.5j * ref
    one = sync.FrameSync(ref, max_lag=64)
    assert one.add(clean) == 20 and one.metric > 0.999
    try:
        one.add(clean[:100])
        assert False
    except ValueError:
        pass
def test_cfo_resolve_coarse_fine():
    # series shake_mixed round 1 (entry B): the same preamble in two blocks 1000 samples apart gives the offset
    # modulo 0.001; a brute-force search on one 128-sample preamble picks the alias.
    import numpy as np
    from komm import synchronization as sync
    rng = np.random.default_rng(5)
    ref = sync.KeyedSequence(128, 7).sequence
    n = np.arange(128)
    assert abs(sync.cfo_resolve(0.0001, 0.0032, 1000) - 0.0031) < 1e-12
    assert abs(sync.cfo_resolve(-0.0004, -0.0047, 1000) + 0.0044) < 1e-12
    e_coarse, e_res = [], []
    for f in rng.uniform(-0.0048, 0.0048, 60):
        noise = lambda: np.sqrt(0.25) * (rng.standard_normal(128) + 1j * rng.standard_normal(128))
        a = ref * np.exp(2j * np.pi * f * n) + noise()
        b = ref * np.exp(2j * np.pi * f * (n + 1000)) + noise()
        coarse = sync.cfo_search(a, ref, 0.005, 65)[0]
        fine = sync.cfo_from_pair(a, b, 1000)
        assert abs(fine) <= 0.0005 + 1e-12
        e_coarse.append(abs(coarse - f))
        e_res.append(abs(sync.cfo_resolve(fine, coarse, 1000) - f))
    assert np.median(e_res) < 3e-5 and np.median(e_res) < 0.25 * np.median(e_coarse)
    assert np.mean(np.array(e_res) < 1e-4) > 0.9
def test_doppler_scan_tells_folded_speeds_apart_when_pulses_are_jittered():
    rng = np.random.default_rng(11)
    fs, pri, npulse, d0, fd = 1e6, 1000, 96, 17, 700.0
    freqs = np.arange(-1200.0, 1200.1, 5.0)
    i_true, i_fold = int(np.argmin(np.abs(freqs - fd))), int(np.argmin(np.abs(freqs - (fd - 1000.0))))
    for jitter in (550, 0):
        starts = np.arange(npulse) * pri + (rng.integers(0, jitter + 1, npulse) if jitter else 0)
        t = starts / fs
        prof = (rng.standard_normal((npulse, 40)) + 1j * rng.standard_normal((npulse, 40))) / np.sqrt(2)
        prof[:, d0] += 3.0 * np.exp(2j * np.pi * fd * t)
        prof[:, 5] += 40.0                                    # leakage / static reflector
        P = radar.doppler_scan(prof, t, freqs)
        assert P.shape == (len(freqs), 40)
        assert int(np.argmax(P.max(0))) == d0                 # static column removed, target column wins
        assert P[:, 5].max() < 0.01 * radar.doppler_scan(prof, t, freqs, remove_static=False)[:, 5].max()
        if jitter:
            k, d = np.unravel_index(int(np.argmax(P)), P.shape)
            assert (k, d) == (i_true, d0)
            # the copy one repetition rate away: |sinc(0.55)|^2 = 0.33 of the true line for jitter uniform on 0..550
            assert 0.15 < P[i_fold, d0] / P[i_true, d0] < 0.55
        else:
            assert abs(P[i_fold, d0] / P[i_true, d0] - 1) < 1e-6   # evenly spaced: indistinguishable
    # on evenly spaced pulses and FFT bin frequencies it is range_doppler without a window
    n = 32
    prof = rng.standard_normal((n, 6)) + 1j * rng.standard_normal((n, 6))
    P = radar.doppler_scan(prof, np.arange(n) * pri / fs, np.arange(n) * fs / (n * pri))
    assert np.allclose(P, radar.range_doppler(prof, fft_size=n, window=False))
def _pulse_power(n, period, first, width, rng, level=60.0, drop=()):
    p = np.abs(rng.standard_normal(n) + 1j * rng.standard_normal(n)) ** 2 * 0.25
    k = 0
    while first + k * period < n:
        if k not in drop:
            s = int(round(first + k * period))
            p[s:s + width] += level
        k += 1
    return p


def test_pulse_tracker_predicts_fractional_period_across_blocks():
    rng = np.random.default_rng(5)
    period, first, width = 4321.4, 777, 90
    p = _pulse_power(60000, period, first, width, rng, drop=(3, 4))
    p[first + 30:first + 50] = 0.1                       # a dip inside the first pulse is not a second pulse
    tr = interference.PulseTracker(threshold=4.0, min_gap=1000)
    assert tr.fit() is None and not tr.mask(0, 1000).any()
    for b in range(40):                                  # 1000-sample blocks; some pulses straddle a boundary
        tr.update(p[b * 1000:(b + 1) * 1000], b * 1000)
    a, est = tr.fit()
    r = (a - first) % est
    assert abs(est - period) < 0.5 and min(r, est - r) < 8
    assert width <= tr.width <= width + 16
    truth = np.zeros(20000, bool)
    for k in range(9, 14):
        s = int(round(first + k * period))
        truth[s - 40000:s - 40000 + width + 300] = True
    m = tr.mask(40000, 20000, before=20, after=300 + 20)
    assert not (truth & ~m).any()                        # every protected sample is covered
    assert m.mean() < truth.mean() + 0.02                # and little else


def test_pulse_tracker_reports_nothing_without_a_train():
    rng = np.random.default_rng(6)
    tr = interference.PulseTracker(threshold=4.0, min_gap=1000)
    for b in range(20):
        tr.update(np.abs(rng.standard_normal(1000) + 1j * rng.standard_normal(1000)) ** 2 * 0.25, b * 1000)
    assert tr.fit() is None and tr.starts == []
    p = np.zeros(12000)
    for s in (500, 3100, 9000):                          # three pulses that fit no common period
        p[s:s + 80] = 50.0
    tr.update(p, 0)
    assert tr.fit() is None and not tr.mask(12000, 5000, 50, 300).any()


def _pulse_trace(n=60000, period=5617.7, width=130, strays=(3000, 9500, 20011, 41234)):
    rng = np.random.default_rng(7)
    p = rng.exponential(0.5, n)
    starts = [int(round(700 + k * period)) for k in range(int((n - 900) // period) + 1)]
    for s in starts:
        p[s:s + width] += 100.0
    for s in strays:
        p[s:s + 12] += 60.0
    return p, starts


def test_pulse_tracker_min_width_ignores_short_bursts():
    from komm.interference import PulseTracker
    p, starts = _pulse_trace()
    plain = PulseTracker(4.0, min_gap=1000)
    strict = PulseTracker(4.0, min_gap=1000, min_width=60)
    for b in range(0, len(p), 1000):
        plain.update(p[b:b + 1000], b)
        strict.update(p[b:b + 1000], b)
    assert plain.fit() is None                              # the short bursts spoil the fit
    a, period = strict.fit()
    assert abs(period - 5617.7) < 1.0
    assert len(strict.starts) == len(starts)
    assert max(abs(s - t) for s, t in zip(strict.starts, starts)) <= 8
    assert 130 <= strict.width <= 130 + 16
    m = strict.mask(0, len(p))
    assert all(m[s:s + 130].all() for s in starts)
    assert m.mean() < 0.05


def test_pulse_tracker_min_width_same_for_any_block_size():
    from komm.interference import PulseTracker
    p, _ = _pulse_trace(strays=(990, 5995, 20011))          # bursts and pulses that straddle block edges
    got = []
    for size in (1000, 137, len(p)):
        tr = PulseTracker(4.0, min_gap=1000, min_width=60)
        for b in range(0, len(p), size):
            tr.update(p[b:b + size], b)
        got.append((list(tr.starts), tr.width))
    assert got[0] == got[1] == got[2]


def test_pulse_tracker_min_width_zero_keeps_every_run():
    from komm.interference import PulseTracker
    p, starts = _pulse_trace(strays=(3000,))
    tr = PulseTracker(4.0, min_gap=1000)
    for b in range(0, len(p), 1000):
        tr.update(p[b:b + 1000], b)
    assert len(tr.starts) == len(starts) + 1
def test_detect_repeats_finds_unknown_repeated_sequence_at_any_offset():
    from komm import synchronization as sync
    rng = np.random.default_rng(11)
    period, reps, start = 125, 8, 700
    base = np.exp(2j * np.pi * rng.random(period))
    errors = []
    for cfo in (-0.003, 0.0, 0.0031):
        x = np.zeros(4000, complex)
        x[start:start + period * reps] = np.tile(base, reps)
        x[start + period * reps:] = np.exp(2j * np.pi * rng.random(4000 - start - period * reps))
        clean = x * np.exp(2j * np.pi * cfo * np.arange(4000) + 1j)
        k, m, f = sync.detect_repeats(clean[600:], period, reps)
        assert k == start - 600 and m > 0.99 and abs(f - cfo) < 1e-9
        noisy = 0.8 * clean + np.sqrt(0.5) * (rng.standard_normal(4000) + 1j * rng.standard_normal(4000))
        k, m, f = sync.detect_repeats(noisy, period, reps, threshold=0.05)
        assert k is not None and abs(k - start) < 60 and abs(f - cfo) < 2e-4
        assert 0.05 < m < 0.4  # about (S/(S+N))^2 = 0.15 at S = 0.64
        errors.append(k - start)
        # the coarse index plus a search with the known sequence gives the exact start
        seg = sync.derotate(noisy[k - 60:k + 60 + period * reps], f)
        j, _ = sync.detect(seg, np.tile(base, reps))
        assert k - 60 + j == start


def test_detect_repeats_rejects_noise_and_short_input():
    from komm import synchronization as sync
    rng = np.random.default_rng(12)
    noise = rng.standard_normal(6000) + 1j * rng.standard_normal(6000)
    k, m, _ = sync.detect_repeats(noise, 125, 8, threshold=0.03)
    assert k is None and m < 0.03
    assert sync.detect_repeats(noise[:500], 125, 8) == (None, 0.0, 0.0)
def _repeat_bursts(rng, f, gains, period=64, noise=0.5):
    """One keyed sequence sent twice in a row per burst, at carrier offset f, in complex noise of the given power."""
    ref = np.tile(komm.KeyedSequence(period, 11).sequence, 2)
    n = np.arange(2 * period)
    out = []
    for g in gains:
        w = np.sqrt(noise / 2) * (rng.standard_normal(2 * period) + 1j * rng.standard_normal(2 * period))
        out.append(g * np.exp(1j * rng.uniform(0, 2 * np.pi)) * ref * np.exp(2j * np.pi * f * n) + w)
    return out


def test_carrier_offset_pool_beats_single_bursts_and_their_mean():
    rng = np.random.default_rng(6)
    f, period = 2e-3, 64
    single, pooled, mean_of_estimates = [], [], []
    for _ in range(40):
        # 30 bursts at -3 dB, then 30 with the signal absent (detector false alarms)
        bursts = _repeat_bursts(rng, f, [0.5] * 30 + [0.0] * 30)
        pool = synchronization.CarrierOffsetPool(period)
        each = [synchronization.cfo_from_repeats(x, period) for x in bursts]
        for x in bursts:
            est = pool.add(x[:period], x[period:])
        assert pool.count == 60 and est == pool.estimate
        single.append(each[0] - f)
        pooled.append(est - f)
        mean_of_estimates.append(np.mean(each) - f)
    rms = lambda e: float(np.sqrt(np.mean(np.square(e))))
    assert rms(pooled) < rms(single) / 2.5        # 30 bursts with signal, less what the 30 empty ones add
    assert rms(pooled) < rms(mean_of_estimates) / 4  # empty bursts halve a plain mean; the pool is not biased


def test_carrier_offset_pool_single_burst_ambiguity_and_forgetting():
    rng = np.random.default_rng(7)
    period = 64
    x = _repeat_bursts(rng, 2e-4, [1.0])[0]
    pool = synchronization.CarrierOffsetPool(period)
    assert pool.estimate == 0.0 and pool.count == 0
    assert np.isclose(pool.add(x[:period], x[period:]), synchronization.cfo_from_pair(x[:period], x[period:], period))
    # near the ambiguity limit per-burst estimates wrap to the other sign and their mean collapses; the pool does not
    edge = 0.49 / period
    bursts = _repeat_bursts(rng, edge, [0.7] * 200)
    pool = synchronization.CarrierOffsetPool(period)
    for b in bursts:
        pool.add(b[:period], b[period:])
    each = [synchronization.cfo_from_repeats(b, period) for b in bursts]
    assert min(each) < 0 < max(each)
    assert abs(abs(pool.estimate) - edge) < 0.02 / period < abs(np.mean(each) - edge)
    # the offset steps: a forgetting pool follows, an unbounded one stays in between
    before = _repeat_bursts(rng, -3e-4, [1.0] * 100)
    after = _repeat_bursts(rng, 3e-4, [1.0] * 30)
    keep, forget = synchronization.CarrierOffsetPool(period), synchronization.CarrierOffsetPool(period, forget=0.8)
    for b in before + after:
        keep.add(b[:period], b[period:])
        forget.add(b[:period], b[period:])
    assert abs(forget.estimate - 3e-4) < 5e-5 < abs(keep.estimate - 3e-4)
    assert komm.CarrierOffsetPool is synchronization.CarrierOffsetPool
def test_frame_sync_finds_timing_single_frames_cannot():
    # multi-frame timing of frames too weak to detect alone (first captured as RepeatDetector, series
    # shake_shortwave_hf round 2; folded into FrameSync, which already accumulated per-lag totals)
    rng = np.random.default_rng(7)
    ref = komm.KeyedSequence(192, 11).sequence
    max_lag, true_lag, frames, trials = 45, 28, 32, 20

    def frame():
        x = np.sqrt(0.25) * (rng.standard_normal(400) + 1j * rng.standard_normal(400))   # noise power 0.5
        gain = 0.07 * (rng.standard_normal() + 1j * rng.standard_normal())               # fading, mean power ~0.01
        x[true_lag:true_lag + 192] += gain * ref
        return x

    single = accumulated = 0
    for _ in range(trials):
        det = synchronization.FrameSync(ref, max_lag)
        for _ in range(frames):
            x = frame()
            det.add(x)
            single += synchronization.FrameSync(ref, max_lag).add(x) == true_lag
        accumulated += det.lag == true_lag
        assert 0.0 < det.metric < 1.0
    assert single < 0.6 * trials * frames          # one frame at a time is unreliable
    assert accumulated == trials                   # the running total is not
    assert det.contrast() > 4.0

    det = synchronization.FrameSync(ref, max_lag)
    assert det.metric == 0.0 and det.contrast() == 0.0
    clean = np.zeros(400, complex)
    clean[5:197] = ref
    assert det.add(clean) == 5 and np.isclose(det.metric, 1.0)
    try:
        det.add(clean[:100])
        assert False
    except ValueError:
        pass
    fading = synchronization.FrameSync(ref, max_lag, forget=0.5)   # old frames fade out
    fading.add(clean)
    for _ in range(12):
        moved = np.zeros(400, complex)
        moved[20:212] = ref
        fading.add(moved)
    assert fading.lag == 20 and fading._weight < 2.0 + 1e-9
    assert not hasattr(synchronization, "RepeatDetector")


def _pilot_case(rng, n=800, every=16, noise=0.0, phase=0.0, slope=0.0):
    s = np.exp(1j * (np.pi / 4 + np.pi / 2 * rng.integers(0, 4, n)))
    idx = np.arange(every - 1, n, every)
    w = np.sqrt(noise / 2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    return s, idx, s * np.exp(1j * (phase + slope * np.arange(n))) + w


def test_pilot_phase_line_recovers_phase_and_slope():
    rng = np.random.default_rng(5)
    # a phase near pi and a drift of several turns over the stretch: angles of single pilots would wrap
    for phase, slope in ((3.1, 0.02), (-3.0, -0.15), (0.3, 0.0), (1.0, 0.19)):
        s, idx, y = _pilot_case(rng, phase=phase, slope=slope)
        out, ph, sl = sync.pilot_phase_line(y, idx, s[idx])
        assert abs(sl - slope) < 2e-5 and abs(np.angle(np.exp(1j * (ph - phase)))) < 5e-3
        assert np.max(np.abs(out - s)) < 0.02
    # unequally spaced pilots, a scalar pilot value, and a single pilot (phase only)
    s, _, _ = _pilot_case(rng)
    idx = np.sort(rng.choice(800, 40, replace=False))
    s[idx] = 1j
    out, ph, sl = sync.pilot_phase_line(s * np.exp(1j * (-2.0 + 0.004 * np.arange(800))), idx, 1j, max_slope=0.05)
    assert abs(sl - 0.004) < 2e-5 and np.max(np.abs(out - s)) < 0.02
    out, ph, sl = sync.pilot_phase_line(s * np.exp(0.7j), idx[:1], 1j)
    assert sl == 0.0 and abs(ph - 0.7) < 1e-9


def test_pilot_phase_line_averages_noise_over_all_pilots():
    # 0 dB per symbol, 50 pilots: the line is good to about 0.1 rad where single pilots are off by about 0.7 rad
    rng = np.random.default_rng(6)
    err_line, err_interp, err_none, ph_err = [], [], [], []
    for _ in range(40):
        phase, slope = rng.uniform(-np.pi, np.pi), rng.uniform(-0.01, 0.01)
        s, idx, y = _pilot_case(rng, noise=1.0, phase=phase, slope=slope)
        data = np.setdiff1d(np.arange(800), idx)
        out, ph, sl = sync.pilot_phase_line(y, idx, s[idx])
        wrong = lambda z: np.mean((np.sign(z[data].real) != np.sign(s[data].real))
                                  | (np.sign(z[data].imag) != np.sign(s[data].imag)))
        err_line.append(wrong(out))
        err_interp.append(wrong(sync.pilot_phase_interp(y, idx, s[idx])[0]))
        err_none.append(wrong(s + (y - s * np.exp(1j * (phase + slope * np.arange(800))))))
        ph_err.append(np.max(np.abs(np.angle(np.exp(1j * (ph + sl * np.arange(800) - phase - slope * np.arange(800)))))))
    assert np.median(ph_err) < 0.25
    assert np.mean(err_line) < np.mean(err_none) + 0.02            # close to knowing the phase exactly
    assert np.mean(err_line) < 0.75 * np.mean(err_interp)


def _known_bursts(rng, ref, f, amps, noise=1.0):
    n = np.arange(len(ref))
    return [a * np.exp(1j * rng.uniform(0, 2 * np.pi)) * ref * np.exp(2j * np.pi * f * n)
            + np.sqrt(noise / 2) * (rng.standard_normal(len(ref)) + 1j * rng.standard_normal(len(ref))) for a in amps]


def test_carrier_search_pool_locks_where_single_bursts_do_not():
    # (pooled carrier-grid score across frames, cheap3_board_bringup round 2)
    rng = np.random.default_rng(11)
    ref = synchronization.KeyedSequence(128, 5).sequence
    fmax, steps, amp = 0.05, 257, 10 ** (-18 / 20)
    pooled, median, wrong, contrast = [], [], [], []
    for _ in range(30):
        f = rng.uniform(-0.04, 0.04)
        pool = synchronization.CarrierSearchPool(ref, fmax, steps)
        bursts = _known_bursts(rng, ref, f, [amp] * 32)
        for x in bursts:
            est = pool.add(x)
        assert pool.count == 32 and est == pool.estimate
        each = np.array([synchronization.cfo_search(x, ref, fmax, steps)[0] for x in bursts])
        pooled.append(est - f)
        median.append(np.median(each) - f)
        wrong.append(np.mean(np.abs(each - f) > 1 / len(ref)))
        contrast.append(pool.contrast())
    rms = lambda e: float(np.sqrt(np.mean(np.square(e))))
    assert np.mean(wrong) > 0.4                       # most single bursts pick a noise cell
    assert np.max(np.abs(pooled)) < 0.5 / len(ref)    # the pooled total never does
    assert rms(pooled) < 1e-3 and rms(pooled) < rms(median) / 5
    noise_only = []
    for _ in range(30):
        pool = synchronization.CarrierSearchPool(ref, fmax, steps)
        for x in _known_bursts(rng, ref, 0.0, [0.0] * 32):
            pool.add(x)
        noise_only.append(pool.contrast())
    assert np.median(contrast) > 3 * np.median(noise_only) and np.min(contrast) > np.median(noise_only)


def test_carrier_search_pool_single_burst_references_and_forgetting():
    rng = np.random.default_rng(12)
    ref = synchronization.KeyedSequence(128, 5).sequence
    other = synchronization.KeyedSequence(128, 6).sequence
    pool = synchronization.CarrierSearchPool(ref, 0.01, 65)
    assert pool.estimate == 0.0 and pool.count == 0 and pool.contrast() == 0.0
    x = _known_bursts(rng, ref, 3.3e-3, [1.0])[0]
    step = pool.freqs[1] - pool.freqs[0]
    assert abs(pool.add(x) - synchronization.cfo_search(x, ref, 0.01, 65)[0]) < step / 2
    assert abs(pool.estimate - 3.3e-3) < 2e-4
    # bursts carrying different known sequences pool into one estimate
    mixed = synchronization.CarrierSearchPool(ref, 0.01, 65)
    for i in range(16):
        r = other if i % 2 else ref
        mixed.add(_known_bursts(rng, r, -4.1e-3, [0.3])[0], None if r is ref else r)
    assert abs(mixed.estimate + 4.1e-3) < 4e-4
    try:
        mixed.add(x[:100])
        assert False
    except ValueError:
        pass
    # the offset steps: a forgetting pool follows, an unbounded one keeps the old peak
    keep = synchronization.CarrierSearchPool(ref, 0.01, 65)
    forget = synchronization.CarrierSearchPool(ref, 0.01, 65, forget=0.8)
    for x in _known_bursts(rng, ref, -6e-3, [1.0] * 100) + _known_bursts(rng, ref, 6e-3, [1.0] * 30):
        keep.add(x)
        forget.add(x)
    assert abs(forget.estimate - 6e-3) < 2e-4 and abs(keep.estimate + 6e-3) < 2e-4
    assert komm.CarrierSearchPool is synchronization.CarrierSearchPool


# ---- settled held ideas from stage 4 (measurements: jammergym/tests/held_ideas.py) -------------------------------------

def test_whitening_filter_flattens_coloured_noise():
    import numpy as np
    from komm.interference import whitening_filter
    rng = np.random.default_rng(1)
    w = (rng.normal(size=20000) + 1j * rng.normal(size=20000)) / np.sqrt(2)
    lp = np.sinc(0.3 * np.arange(-40, 41)) * np.hanning(81)
    x = np.convolve(w, lp)[:20000] + 0.03 * (rng.normal(size=20000) + 1j * rng.normal(size=20000))
    f = whitening_filter(x[:4000], 16)
    assert f[0] == 1 and len(f) == 16
    y = np.convolve(x[4000:], f)[16:-16]
    def flatness(z):
        s = np.abs(np.fft.fft(z[: 16384])) ** 2
        s = np.convolve(s, np.ones(256) / 256, "same")[256:-256]
        return np.exp(np.mean(np.log(s))) / np.mean(s)
    assert flatness(y) > 2 * flatness(x[4000:])


def test_learn_repeated_finds_and_cancels_a_hidden_sequence():
    import numpy as np
    from komm.interference import learn_repeated, cancel
    rng = np.random.default_rng(2)
    p = np.exp(2j * np.pi * rng.uniform(size=128)) * 3.0
    blocks = []
    for _ in range(17):
        x = (rng.normal(size=1000) + 1j * rng.normal(size=1000)) / np.sqrt(2)
        x[300:428] += p * np.exp(1j * rng.uniform(0, 6.28))
        blocks.append(x)
    tpl, start = learn_repeated(blocks[:16], 128)
    assert abs(start - 300) <= 2
    seg = blocks[16][start:start + 128]
    res = cancel(seg, tpl, num_taps=1)[0]
    assert np.sum(np.abs(res) ** 2) < 0.3 * np.sum(np.abs(seg) ** 2)


def test_stream_decoder_decodes_incrementally_with_fewer_iterations():
    import numpy as np
    import komm
    rng = np.random.default_rng(3)
    k, piece = 1024, 512
    bits = rng.integers(0, 2, k).astype(np.uint8)
    ir = komm.IncrementalRedundancy(k, 0.25, seed=3)
    cw = ir.encode(bits)
    st = komm.StreamDecoder(ir.code)
    total = 0
    for b in range(20):
        pos = ir.positions(b * piece, piece)
        y = (1.0 - 2.0 * cw[pos]) + rng.normal(0, np.sqrt(10 ** 0.1 / 2), piece)
        ir.add(b * piece, 4.0 * y / 10 ** 0.1)
        dec, ok, used = st.step(ir.acc)
        total += used
        if ok:
            break
    assert ok and np.array_equal(dec, bits)
    assert total <= 14 * (b + 1)


def test_occupancy_predictor_learns_rhythm_and_reaction():
    import komm
    # a user on 2 blocks of every 5
    P = komm.OccupancyPredictor(history=4, own_history=1)
    col = sent = 0
    for t in range(2000):
        send = P.predict(True) < 0.35
        busy = (t % 5) < 2
        if send and t > 500:
            sent += 1
            col += busy
        P.commit(send)
        P.update(busy, send)
    assert sent > 300 and col / sent < 0.05
    # a user that answers each of your blocks: the predictor must expect it after you send
    Q = komm.OccupancyPredictor()
    prev = False
    for t in range(601):                    # ends right after a block in which you sent (t = 600)
        send = t % 3 == 0
        busy = prev
        Q.commit(send)
        Q.update(busy, send)
        prev = send
    assert Q.predict(False) > 0.8           # it answers your last block
    Q.commit(False); Q.update(True, False)
    assert Q.predict(False) < 0.2           # and is quiet the block after
    assert 0 < komm.OccupancyPredictor().predict(True) == 0.25
