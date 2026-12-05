# IQ extension of komm: what was added, where it came from, and why

Base: komm v0.37.0 (GPL-3.0-only). Branch `iq-extension`. See `NOTICE-IQ-EXTENSION.md`.

Every addition is one row. **Origin** is either *toolkit* (written by the referee for the entrant toolkit of the IQ
gym competition simulator) or an entrant in a competition series (*Claude-side* = Claude Fable 5.2, *GPT-side* =
GPT-6 Astra), with stage and round. **Evidence** is what was measured, not what the entrant claimed. Blocks for
jamming or deception are never merged.

## Counts by origin

| Origin | Blocks | Notes |
|---|---|---|
| Toolkit (referee) | 96 | plus the implementation of `CyclicRedundancyCheck`, a stub upstream |
| Series entrant by letter (side not known to the reviewer) | 1 | `PilotCarrierTracker`, entrant A of series shake_drone_highspeed round 2 |
| Claude-side entrant only | 5 | `cross_copy_prior`, `soft_bpsk`, `cancel_echoes`, `find_gap`, `gap_depth` (2 techniques) |
| GPT-side entrant only | 2 | `noise_shaping_filter`, `shaped_quantize` (1 technique), and the credit for fresh-parity tails |
| Entrant B (side not known to the reviewer), series shake_mixed | 1 | `cfo_resolve` |
| Both entrants | 3 | `SuccessiveRefinementQuantizer`, `chunks_encode`, `ChunkAssembler` (2 techniques) |
| Blind-labelled entrant (series runs; letter per round) | 3 | `fractional_delay`, `timing_search` (1 technique); `detect_cfo` (1 technique) |
| Entrant A of series shake_factory_floor (letter only; the reviewer is not told which model) | 1 | `estimate_taps_masked` (1 technique) |
| Entrant known by letter only (blind review) | 1 | `FrameSync` (series shake_jammer_tactical round 2, entrant A) |
| Entrant B, series shake_radar_duel (side not disclosed to the reviewer) | 1 | `radar.doppler_scan` (1 technique) |
| Both entrants | 4 | `SuccessiveRefinementQuantizer`, `chunks_encode`, `ChunkAssembler`, `PulseTracker` (3 techniques) |

The reviewer that made these decisions is a Claude model, the same family as one entrant. Decisions are therefore
backed by tests in `tests/iq_extension/` and by the measurements cited below.

## Techniques captured from competition

| Technique | Origin | Evidence | Decision | Blocks / reason |
|---|---|---|---|---|
| Successive refinement over a rate-limited link: coarse description at once, finer stages in idle slots | Both, independently, stage 4 round 1 | About half of the Claude-side deliveries in rounds 1-6 arrived after its energy was spent, which only refinement makes possible; marginal for the GPT side | merged | `komm.SuccessiveRefinementQuantizer` |
| Fresh parity in late bursts instead of repeats | GPT-side, stage 4 round 4 | Largest real effect in rounds 1-6 (round won 83-60 at 40 matches) | merged (already present) | `komm.IncrementalRedundancy` from the toolkit implements it; credited here |
| Quantisation error shaped onto frequencies that are already weak | GPT-side, stage 4 round 7 | 1-4 ms faster delivery | merged, generalised | `komm.pipe.noise_shaping_filter`, `komm.pipe.shaped_quantize`. The entry used greedy coordinate descent; the block uses error feedback, the standard form of the same idea |
| Soft cancellation of a signal's own echoes using the other copies of repeated bits | Claude-side, stage 4 round 11 | Solo delivery 67 to 63 ms; 20-17 against the GPT-side entries of rounds 7-10 | merged | `komm.equalization.cross_copy_prior`, `soft_bpsk`, `cancel_echoes` |
| Guard-gap test: tell a structured signal from noise by its regular silent gap | Claude-side, stage 4 round 14 | Weak: it enabled waiting out a noise burst, but failures to deliver did not measurably fall (11-20 per round after, 13-20 before) | merged as a measurement, low evidence | `komm.interference.find_gap`, `gap_depth` |
| Independently verifiable chunks, so a node without the whole message can pass on confirmed pieces | Claude-side, stage 2; GPT-side, benchmark pilot attempt 2 | Stage 2 rounds won 40-0; pilot attempt scored 2.17 of 3 | merged | `komm.coding.chunks_encode`, `komm.ChunkAssembler` |
| Carrier loop over a recurring pilot that carries phase and frequency from block to block, so shifts far beyond the pilot-spacing ambiguity are followed and the frequency estimate averages over many pilots; accepts a long pilot for acquisition followed by short ones | A, series shake_drone_highspeed round 2 (the same entry, then lettered B, used it in round 1) | A won 40 of 40 matches (median delivery block 36) on a channel with 1.5-3 kHz Doppler ramping at 1.5-4 kHz/s, where pilots 1 ms apart are ambiguous beyond 500 Hz; B, which re-estimates frequency in every block from 48 pilot samples, delivered 0 of 40 and 0 of 2 alone on reviewer layouts (modulation and pilot length differ too, so the share due to the loop is not isolated). Unit tests: frequency error under the scenario's noise and ramp under a quarter of a single-pilot `cfo_search`; exact with a 256-sample pilot followed by 64-sample ones. Reviewer replay: A with its hand-written loop replaced by the block's code verbatim delivered 3 of 3 alone at median block 35, the same as A itself on the same layouts. | merged | `komm.PilotCarrierTracker` (in `komm.synchronization`) |
| Long keyed pilot in the first blocks, then only its first quarter in later blocks | A, series shake_drone_highspeed round 2 | The entry's median delivery went from block 48 (round 1) to 36; alone on reviewer layouts 44 to 35. Pilot amplitude changed at the same time | rejected as a block | A framing choice of an entry; `PilotCarrierTracker.update` accepts the shorter pilot, which is the reusable part |
| Search for the pilot over a bank of carrier offsets | A, series shake_drone_highspeed round 2 | Acquired in 40 of 40 matches | rejected | A composition of `derotate` and `correlate`; `detect_segmented` and `cfo_search` already cover the need |
| Carrier offset by grid search over two short pilots jointly, afresh in every block | B, series shake_drone_highspeed round 2 | Delivered 0 of 40 matches and 0 of 2 alone: 48 pilot samples spanning 88 leave a frequency error of several hundred hertz (reviewer's calculation, not measured) | rejected | `cfo_search` with a reference that has zeros in the gap already does this; it did not help |
| Block timing from the product of two pilot correlations | B, series shake_drone_highspeed round 2 | No isolated measurement; the entry never delivered | rejected | Did not help; `detect_segmented` already combines pilot parts without needing their relative phase |
| Noise level from what the pilot fit leaves unexplained | A, series shake_drone_highspeed round 2 | No isolated measurement | rejected | `measurement.evm_snr` already does this |
| Equalise before quantising at the antenna | GPT-side, stages 2 and 4 | Faster under mutual interference (inferred, not isolated) | rejected as a block | A composition of `equalization.mmse_fir` and the quantisers; nothing new to add |
| Antenna-side decoding of a signal that needs no key | Claude-side, stage 2 | Stage 2 rounds won 40-0 | rejected as a block | A system design, not a reusable block; its reusable part is the chunking above |
| Convergence-gated streaming decoder | Claude-side, stage 4 round 8 | Compute saving only; the round result was within noise | held | Needs a measurement separate from the compute-limit artefact of that round |
| Whitening against coloured interference | GPT-side, stage 4 | No isolated measurement | held | |
| Learning and cancelling the opponent's fixed preamble | Claude-side, stage 4 round 9 | 61% cancellation measured offline; never deployed | held | `komm.interference.cancel` already provides the mechanism |
| Timing and carrier offset accumulated over every frame of a match instead of decided frame by frame | Entrant A, series shake_jammer_tactical round 2 | Its round-1 receiver (per-frame preamble search) delivered in 3 of 20 layouts and 0 of 2 alone in the reviewer's replay; the round-2 receiver built on the accumulated estimate delivered in 16 of 20 (the 4 failures were program kills) and 2 of 2 alone on the same layouts. Not isolated from the per-frame gain change made in the same round. Unit test: under per-frame Rayleigh fading with 10% of frames drowned by a burst, single-frame `detect` finds the right lag in about 75% of frames, the accumulated lag is exact and the offset within 15 Hz of 374 Hz at 1 MHz | merged, generalised | `komm.synchronization.FrameSync` (`komm.FrameSync`). The entry kept every raw frame and recomputed the offset when the lag changed; the block keeps one running sum per lag and weights each frame by the inverse of its power |
| Coarse/fine carrier offset: a precise estimate from the same preamble in successive blocks (ambiguous modulo 1/spacing), with the alias chosen by a rough wide-range estimate | Entrant B, series shake_mixed round 1 | Unit test at 3 dB SNR, 128-sample preamble, 1 ms spacing: median error of the combined estimate under a quarter of the search alone. The entry won its round 40-14 with it and its notes say single-preamble estimates failed before; its share of that win was not isolated | merged | `komm.synchronization.cfo_resolve` |
| Transmitting after delivery to block the opponent; pause-predicting blocker | Both, stage 4 rounds 14-20 | Delayed second deliveries by about 25 ms; no change in shut-outs | rejected | Policy: no jamming or deception blocks |
| Sub-sample timing for a signal that fills the band: exact frequency-domain shift, searched against the known preambles | Entrant B, series shake_board_bringup round 1 | Referee-side, entry alone on the real board settings, 6 layouts: 5 of 6 delivered (median block 46) with it, 4 of 6 (median block 50) with the search removed. Small sample. Unit test: undoing a half-sample delay of a one-sample-per-symbol frame is exact, where `resample` leaves 2% or more error and integer timing over 20% | merged, restated | `komm.synchronization.fractional_delay`, `komm.synchronization.timing_search`. The entry ran one inverse FFT per trial offset; the block computes the same correlations with one matrix product |
| Joint search over start position and carrier offset for a known sequence, adding the correlation magnitudes of repeated copies | Entrant A, series shake_board_bringup round 2 | Entrant, on its own round-1 recording: 86 of 86 frames found against 57 of 86 with an offset-blind detector. Referee, synthetic frames at 0.005 cycles/sample and 1% false alarms, 400 trials: at -8 dB per sample `detect` finds 20%, `detect_segmented` 49%, this search 75% with one 96-sample copy and 100% with two; at -11 dB 6%, 9%, 24%, 69%. Referee, real board settings: the entry with its block numbering repaired beat the other entry 13-9 over 6 matches (median delivery block 39 against 54), not isolated to the detector. The entry's own threshold let 0.3-3% of empty blocks through, which with its block numbering lost it the round; the block returns a metric and leaves the threshold to the caller | merged, restated | `komm.synchronization.detect_cfo`. The entry built the grid as one matrix product over a short lag window; the block uses one FFT correlation per offset over all positions |
| Channel taps fitted from the unblanked samples of a known sequence only, so a burst that a blanker removed neither shrinks the taps nor counts as noise | A, series shake_factory_floor round 1 | Reviewer's synthetic test (128-sample sequence, 4 taps, noise power 0.5, a 28-sample blanked burst, 300 trials): tap error power 0.023 against 0.076 for `estimate_taps` on the zero-filled samples. Not isolated on the scenario channel; A was the only entry to deliver (1 of 40 matches, 1 of 4 alone) | merged | `komm.equalization.estimate_taps_masked` |
| Blank impulses, excise the narrowband emitter in the spectrum, blank again (a strong tone hides the bursts from the first threshold) | A, series shake_factory_floor round 1 | Reviewer's synthetic replay (tone 25 dB above noise, 200 Hz wide, one burst per block): leftover interference 0.6-1.0 times the signal power, preamble found in 145 of 150 blocks; the better of the two front ends but not enough (A delivered 1 of 40) | rejected | a composition of `blank_impulses` and `excise` |
| Carrier offset averaged over blocks, refined per block by a decision-directed phase slope over the whole frame | A, series shake_factory_floor round 1 | Entrant's own simulator only; no measurement on the scenario channel | held | evidence too thin |
| Blanked samples re-synthesised from symbol decisions before equalising | A, series shake_factory_floor round 1 | Entrant's own simulator only | rejected | as written the erased symbols then receive full-confidence soft bits from decisions made without them |
| Emitter frequency tracked in a spectrum averaged over blocks, then removed with a narrow fitted-tone notch before blanking | B, series shake_factory_floor round 1 | Reviewer's synthetic replay: frequency found to 1.4e-4 cycles/sample, but leftover 3 times the signal power mid-block and 11 times at the block edges at a 25 dB tone; preamble found in 33 of 150 blocks; B delivered 0 of 44 | rejected | a composition of a windowed spectrum and `notch`, and it did not help |
| Long keyed preamble (320 samples) found by normalised correlation over start positions and a carrier-offset grid, accepted just above the noise level | A, series shake_factory_floor round 2 | Round: A 18 of 40 deliveries against 1 of 40 in round 1. Reviewer's solo runs (4 layouts, silent opponent): as submitted 2 of 4; with `detect` then `cfo_search` in place of the entry's search 2 of 4; with a 128-sample preamble 0 of 4 | rejected | the gain is the preamble length, a parameter; the search is a composition of `synchronization.detect` and `cfo_search` |
| Carrier offset averaged over blocks, refined per block by a decision-directed phase slope (unchanged entry code) | A, series shake_factory_floor round 2 | Part of a receiver that now delivers 18 of 40, but still not isolated | held | evidence too thin |
| Soft-bit confidence divided by the residual power measured against the known preamble on unblanked samples | B, series shake_factory_floor round 2 | B delivered 0 of 40; entrant tested on the clean channel only | rejected | a composition of `estimate_taps_masked` / `evm_snr` noise estimates, and it did not help |
| Doppler search over range profiles taken at uneven instants, so that jittered pulse timing tells apart speeds that fold onto each other at the mean pulse rate | B, series shake_radar_duel round 1 | The entry itself failed (3 of 40 targets, 21 wrong reports in each other match) because of two detector bugs unrelated to the idea: a noise normalisation that passed on pure noise and a 400 Hz search grid against a 10 Hz line width. With only those two repaired by the reviewer, referee matches gave 4 of 4 targets alone and 6 of 6 against entry A (median block 121-157), with one 128-sample pulse per ms; the same detector with evenly spaced pulses got 3 of 4 (folded speeds are then exactly tied, unit-tested). Entry A's continuous code was about five times faster at about the same energy per detection | merged | `komm.radar.doppler_scan`; `range_doppler` requires a constant interval |
| Carrier-offset correction of slow time from the radar's own leakage before static removal | A, series shake_radar_duel round 1 | Referee matches with the step disabled were identical (3 of 3, median block 27, same seed): the radar's own returns carry no offset | rejected | Did not help; never exercised |
| Report only after three consecutive evaluations agree | A, series shake_radar_duel round 1 | With the gate removed the entry still reported first and correctly in 6 of 6 referee matches (median block 25) | rejected | No measurable effect beyond the detection threshold; bookkeeping, not a block |
| Continuous keyed periodic code, one range profile per code period, mean removal and Doppler FFT | A, series shake_radar_duel round 1 | 40 of 40 targets first, median block about 20 | rejected as a block | A composition of `KeyedSequence`, `radar.matched_filter` and `radar.range_doppler` |
| Streaming tracker of a periodic pulse train with a predicted keep-out mask | Entrants A and B, independently, series shake_radar_shared round 1 | A's own detector: zero penalty in 25 of 40 matches and in 6 of 6 solo replays. The block in A's link (referee replay, 6 layouts, solo): 6 of 6 delivered, 0.11 points of penalty in total, against roughly 3 per match unprotected. B's version lost its fit after one stray detection and paid 60.6 points | merged, rewritten | `komm.interference.PulseTracker`. Takes B's least-squares fit over pulse numbers and A's rule that a detection close to the last start is the same pulse; the existing `pulse_train` is batch-only with a whole-sample period |

## Fixes to komm itself

| Change | Evidence |
|---|---|
| `komm.CyclicRedundancyCheck` implemented (upstream v0.37.0 has an empty class marked "Not implemented yet") | CRC-16/XMODEM and CRC-8 check values of "123456789"; round trips for lengths that are not a multiple of 8 |

## Blocks from the toolkit

| Block | What it does | Origin | Evidence | Decision |
|---|---|---|---|---|
| `komm.waveforms.llr` | Soft bits for symbols whose noise level differs from symbol to symbol (after an equaliser, on OFDM subcarriers | toolkit | unit test; used by reference radios | merged |
| `komm.waveforms.diff_encode` | Differential encoding: out[n] = out[n-1] * symbols[n] (out[-1] = start) | toolkit | unit test | merged |
| `komm.waveforms.diff_decode` | Inverse of diff_encode on received samples: out[n] = received[n+1] * conj(received[n]) | toolkit | unit test | merged |
| `komm.waveforms.ofdm_mod` | OFDM modulator | toolkit | unit test | merged |
| `komm.waveforms.ofdm_demod` | Inverse of ofdm_mod: x must start at the first sample of the first cyclic prefix | toolkit | unit test | merged |
| `komm.waveforms.scfde_mod` | Single-carrier blocks with cyclic prefix: cuts symbols into rows of block_size symbols and prefixes each with  | toolkit | unit test | merged |
| `komm.waveforms.scfde_demod` | Receive scfde_mod blocks through a channel with impulse response h (taps, first tap aligned with x[0] being th | toolkit | unit test | merged |
| `komm.waveforms.cpm_mod` | Constant-envelope modulation with modulation index 1/2. bt=None gives MSK (phase moves +-90 degrees linearly o | toolkit | unit test | merged |
| `komm.waveforms.cpm_demod` | Non-coherent demodulator for cpm_mod: the phase advance over each bit period, scaled by the signal power | toolkit | unit test | merged |
| `komm.waveforms.chirp` | Linear frequency sweep of n unit-magnitude samples from f0 to f1 cycles/sample | toolkit | unit test | merged |
| `komm.waveforms.spread` | Direct-sequence spreading: every symbol is multiplied by the whole chip sequence `code`. Returns len(symbols)* | toolkit | unit test; used by reference radios | merged |
| `komm.waveforms.despread` | Inverse of spread for chip-aligned x: correlates each len(code) samples with the code and divides by its energ | toolkit | unit test | merged |
| `komm.waveforms.hop_pattern` | A reproducible pseudo-random sequence of num_hops channel numbers in 0..num_channels-1 derived from an integer | toolkit | unit test | merged |
| `komm.waveforms.freq_shift` | Multiply by exp(2j*pi*f*(n0+n)): moves the signal up by f cycles/sample | toolkit | unit test | merged |
| `komm.waveforms.lowpass` | Windowed-sinc low-pass FIR filter (same length out, delay compensated); cutoff is the one-sided bandwidth in c | toolkit | unit test | merged |
| `komm.synchronization.KeyedSequence` | Keyed pseudo-random QPSK sequence | toolkit | unit test; used by reference radios | merged |
| `komm.synchronization.FrameSync` | Timing (and, with a second copy of the reference per frame, carrier offset) of a link that repeats a known reference in every frame, accumulated over frames with each frame weighted by the inverse of its power | Entrant A, series shake_jammer_tactical round 2 | unit tests; round result 16 of 20 deliveries against 3 of 20 for the per-frame search it replaced (not isolated) | merged |
| `komm.synchronization.correlate` | Sliding correlation c[k] = sum_n x[k+n] conj(reference[n]) for k = 0..len(x)-len(reference), by FFT. Cost: abo | toolkit | unit test; used by reference radios | merged |
| `komm.synchronization.detect` | Find a known sequence in x | toolkit | unit test; used by reference radios | merged |
| `komm.synchronization.detect_segmented` | Like detect but tolerant of carrier offset: reference is cut into num_segments pieces, each correlated separat | toolkit | unit test | merged |
| `komm.synchronization.cfo_from_repeats` | Carrier offset from a signal that repeats itself every `period` samples (x holds num_repeats repeats starting  | toolkit | unit test | merged |
| `komm.synchronization.cfo_from_pair` | Carrier offset from two receptions of the same transmitted piece, `spacing` samples apart (a earlier): the pha | toolkit | unit test; used by reference radios | merged |
| `komm.synchronization.cfo_from_known` | Carrier offset from one known sequence: x (aligned with reference) is multiplied by conj(reference), cut into  | toolkit | unit test | merged |
| `komm.synchronization.cfo_search` | Carrier offset by brute force: tries num_steps offsets in +-fmax cycles/sample and returns (offset, peak) wher | toolkit | unit test | merged |
| `komm.synchronization.derotate` | Remove a carrier offset: x * exp(-j(2*pi*f*(n0+n) + phase)), f in cycles/sample | toolkit | unit test; used by reference radios | merged |
| `komm.synchronization.phase_track` | Decision-directed phase-locked loop over equalised symbols: at each symbol the phase error against the nearest | toolkit | unit test | merged |
| `komm.synchronization.pilot_phase_interp` | Phase (and amplitude) correction from known pilots scattered among symbols: the complex gain measured at each  | toolkit | unit test | merged |
| `komm.synchronization.PilotCarrierTracker` | Second-order carrier loop over a known pilot recurring every `period` samples: carries phase and frequency from pilot to pilot, follows offsets beyond the pilot-spacing ambiguity, accepts pilots shorter than the reference | entrant A, series shake_drone_highspeed round 2 | round won 40-0; reviewer replay with the block in place of the entry's own loop delivered 3 of 3 at the same median block (35); unit tests | merged |
| `komm.synchronization.clock_drift_fit` | Least-squares line through preamble arrival positions (samples, may be fractional) measured at `times` (sample | toolkit | unit test | merged |
| `komm.synchronization.fractional_peak` | Sub-sample position of a correlation peak: parabola through |c| at k-1, k, k+1. Returns k + fraction | toolkit | unit test | merged |
| `komm.synchronization.resample` | Read x at positions offset + ratio*m (m = 0, 1, ...), by cubic interpolation | toolkit | unit test | merged |
| `komm.equalization.estimate_taps` | Least-squares estimate of num_taps channel taps from a known sequence | toolkit | unit test | merged |
| `komm.equalization.estimate_taps_masked` | Least-squares estimate of num_taps channel taps from a known sequence when some received samples are unusable | A, series shake_factory_floor round 1 | unit test; reviewer's synthetic test: tap error power 0.023 against 0.076 zero-filled | merged |
| `komm.equalization.estimate_taps_cyclic` | Channel taps from a sequence that was sent twice in a row (or with a cyclic prefix): received is one period ta | toolkit | unit test | merged |
| `komm.equalization.estimate_freq` | Frequency response on all fft_size carriers from pilots | toolkit | unit test | merged |
| `komm.equalization.prune_taps` | Zero the weak taps: keeps the `keep` strongest (if given) and drops any below floor * the strongest magnitude | toolkit | unit test | merged |
| `komm.equalization.mmse_fde` | Per-carrier MMSE equaliser: returns (X_hat, noise_var_per_carrier) with X_hat unbiased, for Y = H X + noise an | toolkit | unit test | merged |
| `komm.equalization.mmse_fir` | Linear MMSE equaliser taps for channel h (unit-power white input, white noise) | toolkit | unit test | merged |
| `komm.equalization.dfe` | Decision-feedback equaliser, one sample per symbol | toolkit | unit test | merged |
| `komm.equalization.rake` | Maximal-ratio combining of the channel's paths: correlates received with the (num_fingers strongest) taps of h | toolkit | unit test; used by reference radios | merged |
| `komm.equalization.apply_channel` | What a tap vector does to a signal: np.convolve(x, h) cut to len(x) | toolkit | unit test | merged |
| `komm.equalization.interp_taps` | Linear interpolation between two tap estimates of the same link taken at different times: frac = 0 gives h_a,  | toolkit | unit test | merged |
| `komm.equalization.ChannelTracker` | Smooths successive tap estimates of one link and predicts the next | toolkit | unit test | merged |
| `komm.coding.crc_append` | Append a 32-bit CRC to a bit array (length must be a multiple of 8) | toolkit | unit test; used by reference radios | merged |
| `komm.coding.crc_ok` | True if the last 32 bits are the CRC of the rest (a random word passes once in 4 billion) | toolkit | unit test; used by reference radios | merged |
| `komm.coding.interleaver` | A fixed pseudo-random permutation of 0..n-1. Send x[perm]; on receipt undo with deinterleave | toolkit | unit test | merged |
| `komm.coding.deinterleave` | Inverse of x[perm]: returns x with x[perm] = y | toolkit | unit test | merged |
| `komm.coding.soft_combine` | acc[idx] += llr, correct when idx repeats | toolkit | unit test | merged |
| `komm.coding.LDPCCode` | Low-density parity-check (LDPC) code of the systematic irregular repeat-accumulate family, with a vectorized n | toolkit | unit test | merged |
| `komm.coding.IncrementalRedundancy` | Incremental redundancy on top of an [LDPC code](/ref/LDPCCode) | toolkit | unit test; used by reference radios | merged |
| `komm.interference.robust_level` | RMS level of the steady part of x, from the median magnitude (so a few huge samples do not inflate it) | toolkit | unit test | merged |
| `komm.interference.blank_impulses` | Set to zero every sample whose magnitude exceeds k times the robust level | toolkit | unit test | merged |
| `komm.interference.clip_impulses` | Limit every sample's magnitude to k times the robust level, keeping its phase | toolkit | unit test | merged |
| `komm.interference.find_tones` | Narrowband emitters: FFT bins whose power exceeds k times the median bin power | toolkit | unit test | merged |
| `komm.interference.excise` | Frequency-domain excision: transforms the whole of x, zeroes every bin (and `widen` neighbours each side) whos | toolkit | unit test | merged |
| `komm.interference.notch` | Remove one known frequency: subtracts the least-squares fit of a complex tone at `freq` cycles/sample over sli | toolkit | unit test; used by reference radios | merged |
| `komm.interference.energy_detect` | Is someone on the air? Returns (busy, power): mean power of x and whether it exceeds factor*noise_power | toolkit | unit test | merged |
| `komm.interference.busy_map` | Occupancy within a block: mean power in consecutive windows of `win` samples compared with factor*noise_power | toolkit | unit test | merged |
| `komm.interference.ListenBeforeTalk` | Bookkeeping for polite access | toolkit | unit test | merged |
| `komm.interference.pulse_train` | Find a periodic pulse train in a power trace (one value per sample or per window, e.g | toolkit | unit test | merged |
| `komm.interference.PulseTracker` | Follows a periodic pulse train block by block (least-squares fractional period, missed pulses bridged) and predicts a keep-out mask for coming samples | entrants A and B, series shake_radar_shared round 1 | unit tests; referee replay: 6/6 deliveries, penalty 0.02 points per match where transmitting through the windows costs about 3 | merged |
| `komm.interference.cancel` | Subtract a known waveform that arrives through an unknown short channel: fits num_taps taps (least squares) so | toolkit | unit test | merged |
| `komm.impairments.remove_dc` | Subtract the mean of x | toolkit | unit test | merged |
| `komm.impairments.iq_imbalance_estimate` | Blind estimate of receiver I/Q gain and phase mismatch from signal statistics, for a zero-mean signal whose tr | toolkit | unit test | merged |
| `komm.impairments.iq_correct` | Undo the mismatch model of iq_imbalance_estimate | toolkit | unit test | merged |
| `komm.impairments.image_rejection_db` | How far below the wanted signal its mirror image (at the negated frequency) sits for a given mismatch | toolkit | unit test | merged |
| `komm.impairments.agc` | Scale x to a given RMS. Returns (y, gain) | toolkit | unit test | merged |
| `komm.impairments.loading_factor` | Full-scale level, in units of the per-component standard deviation, at which a uniform quantiser with that man | toolkit | unit test | merged |
| `komm.impairments.quantizer_snr_db` | Signal to distortion ratio of that best-loaded uniform quantiser on a Gaussian input (about 4.4, 9.3, 14.3, 19 | toolkit | unit test | merged |
| `komm.pipe.pack_ints` | Pack non-negative integers (< 2**num_bits each) into bytes, `num_bits` num_bits per value, big-endian, zero pa | toolkit | unit test | merged |
| `komm.pipe.unpack_ints` | Inverse of pack_ints: the first n values | toolkit | unit test | merged |
| `komm.pipe.lloyd_max` | Design a scalar quantiser with `levels` output values that minimises mean squared error on the given sample va | toolkit | unit test | merged |
| `komm.pipe.quantize_table` | Index of the cell of each value for thresholds `edges` (from lloyd_max): integers 0..len(edges) | toolkit | unit test | merged |
| `komm.pipe.bfp_pack` | Block floating point for complex samples: one shared 8-bit exponent for the whole array (set by its largest co | toolkit | unit test | merged |
| `komm.pipe.bfp_unpack` | Inverse of bfp_pack for n complex samples | toolkit | unit test | merged |
| `komm.pipe.pack_soft` | Soft num_bits -> bytes at `num_bits` num_bits each (uniform over +-full_scale) | toolkit | unit test; used by reference radios | merged |
| `komm.pipe.unpack_soft` | Inverse of pack_soft | toolkit | unit test; used by reference radios | merged |
| `komm.pipe.capacity` | How many values of `num_bits` num_bits fit in nbytes | toolkit | unit test; used by reference radios | merged |
| `komm.radar.lfm_pulse` | Linear-FM (chirp) pulse of n unit-magnitude samples sweeping `bandwidth` of the sample rate, centred | toolkit | unit test | merged |
| `komm.radar.phase_coded_pulse` | Unit-magnitude pulse of n samples with a reproducible pseudo-random phase (num_phases equally spaced values) | toolkit | unit test; used by reference radios | merged |
| `komm.radar.matched_filter` | Range profile: y[d] = sum_n x[n+d] conj(reference[n]) for d = 0..max_delay, with x[0] the instant reference[0] | toolkit | unit test; used by reference radios | merged |
| `komm.radar.range_doppler` | Range-Doppler map from range profiles taken at a constant repetition interval | toolkit | unit test; used by reference radios | merged |
| `komm.radar.cfar` | Cell-averaging constant-false-alarm detector along the last axis: a cell is a detection when it exceeds `facto | toolkit | unit test | merged |
| `komm.radar.peak` | Strongest cell of a 2-D map with sub-cell refinement (parabola along each axis; the first axis wraps) | toolkit | unit test; used by reference radios | merged |
| `komm.radar.synth_echo` | For your own experiments: what a single ideal point reflector returns for a waveform you emitted | toolkit | unit test | merged |
| `komm.radar.delay_to_range_m` | Round-trip delay in samples -> one-way distance in metres (c / (2 fs) per sample) | toolkit | unit test; used by reference radios | merged |
| `komm.radar.range_m_to_delay` | One-way distance in metres -> round-trip delay in samples | toolkit | unit test; used by reference radios | merged |
| `komm.radar.doppler_to_speed_mps` | Echo Doppler shift in Hz -> radial speed in m/s, positive when approaching (shift = 2 v f / c) | toolkit | unit test; used by reference radios | merged |
| `komm.radar.speed_to_doppler_hz` | Radial speed -> echo Doppler shift in Hz | toolkit | unit test | merged |
| `komm.radar.ambiguity` | What a pulse repetition interval allows: returns (unambiguous_range_m, unambiguous_speed_mps) where speeds wit | toolkit | unit test | merged |
| `komm.radar.remove_periodic` | Subtract from each range profile the average of the profiles at the same position within a cycle of `period` pulses: removes static returns that a framed emission modulates at its frame rate | Entrant A, series shake_radar_comm round 2 | A went from 15 to 33 correct target reports of 40 and from 158 to 9 wrong ones between rounds 1 and 2 (together with a hard-coded speed mask and receiver fixes); reviewer offline scenes with leakage and clutter: with this step and no mask 6 of 8 found, 0 wrong, same as the full entry; it also removes a target at the frame rate (the 49.9 m/s scene was one of the 2 misses) | merged |
| `komm.radar.mirror_ratio` | Doppler asymmetry of a range-Doppler map: each cell over the cell at the opposite Doppler; static returns under an uneven emission are two-sided (about 1), a moving reflector one-sided | Entrant B, series shake_radar_comm round 2 | B went from 9 to 39 correct target reports of 40 and from 126 to 1 wrong ones between rounds 1 and 2; reviewer offline scenes with leakage and clutter: 8 of 8 found, 0 wrong with the gate, 1 of 8 found and 15 wrong reports with only this gate removed | merged |
| `komm.measurement.psd` | Averaged power spectrum (Welch, Hann window, half-overlapping segments) | toolkit | unit test | merged |
| `komm.measurement.papr_db` | Peak-to-average power ratio of a waveform in dB | toolkit | unit test | merged |
| `komm.measurement.delay_spread` | From channel taps: returns (rms_delay_spread, excess_delay) in samples, ignoring taps below `floor` of the str | toolkit | unit test | merged |
| `komm.measurement.coherence_bandwidth` | From channel taps: the frequency separation (cycles/sample) at which the channel's frequency response decorrel | toolkit | unit test | merged |
| `komm.measurement.coherence_time` | From a list of tap estimates of one link taken every dt (any time unit): the lag at which their correlation fa | toolkit | unit test | merged |
| `komm.measurement.doppler_spectrum` | From one complex gain sampled every dt seconds (e.g | toolkit | unit test | merged |
| `komm.measurement.snr_m2m4` | Blind SNR estimate (linear ratio) for constant-magnitude symbols (PSK) in complex Gaussian noise, from the sec | toolkit | unit test | merged |
| `komm.measurement.evm_snr` | SNR (linear) of received symbols against the symbols actually sent, after the best single complex gain: return | toolkit | unit test | merged |
| `komm.measurement.spectrogram` | Power over time and frequency: rows are consecutive windows (hop samples apart, default fft_size), columns are | toolkit | unit test | merged |
| `komm.measurement.read_recording` | Interpret the raw contents of a .sigmf-data recording (complex64, little-endian) as an array | toolkit | unit test | merged |
| `komm.synchronization.fractional_delay` | Delay x by any real number of samples exactly, by a linear phase across its FFT (circular) | Entrant B, series shake_board_bringup round 1 | unit test; referee ablation 5/6 vs 4/6 solo deliveries | merged |
| `komm.synchronization.timing_search` | Sub-sample offset of known pieces at given positions: best of a grid of exact shifts by summed correlation magnitude | Entrant B, series shake_board_bringup round 1 | unit test; referee ablation 5/6 vs 4/6 solo deliveries | merged |
| `komm.synchronization.detect_cfo` | Find a known sequence when the carrier offset is unknown: joint search over start position and a grid of offsets, magnitudes added over repeated copies | Entrant A, series shake_board_bringup round 2 | unit test; referee synthetic detection rates 75-100% against 20-49% for detect / detect_segmented at -8 dB | merged |
