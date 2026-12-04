"""Unit tests for komm.interf: round trips and known values. Run with pytest."""

import numpy as np

from ._common import R, CON, kmap, kdemap, cn, rbits, komm, mod, sync, chan, coding, interf, hw, pipe, radar, meas  # noqa: E402,F401


def test_impulses():
    x = cn(2000, 1.0)
    assert abs(interf.robust_level(x) - 1) < 0.1
    idx = R.permutation(2000)[:40]
    y = x.copy()
    y[idx] += 30
    assert abs(interf.robust_level(y) - 1) < 0.1
    z, m = interf.blank_impulses(y, 4)
    assert m[idx].all() and m.sum() < 60 and np.all(z[m] == 0)
    z2, m2 = interf.clip_impulses(y, 4)
    assert np.max(np.abs(z2)) < 4.5 and np.allclose(np.angle(z2[idx]), np.angle(y[idx]))


def test_narrowband():
    n = np.arange(1024)
    x = cn(1024, 1.0) + 8 * np.exp(2j * np.pi * 0.123 * n)
    b, f = interf.find_tones(x)
    assert len(b) >= 1 and np.min(np.abs(f - 0.123)) < 2 / 1024
    x2 = cn(1024, 1.0) + 8 * np.exp(2j * np.pi * -0.2 * n)
    assert np.min(np.abs(interf.find_tones(x2)[1] + 0.2)) < 2 / 1024
    y, frac = interf.excise(x)
    assert 0 < frac < 0.03 and np.mean(np.abs(y) ** 2) < 1.3
    z = interf.notch(x, 0.123, 0.01)
    assert np.mean(np.abs(z[100:-100]) ** 2) < 1.3


def test_occupancy():
    busy, p = interf.energy_detect(cn(1000, 1.0), 1.0, 2.0)
    assert not busy and abs(p - 1) < 0.2
    assert interf.energy_detect(cn(1000, 3.0), 1.0, 2.0)[0]
    x = cn(1000, 1.0)
    x[400:600] += 3
    f, pw = interf.busy_map(x, 1.0, 50, 3.0)
    assert len(f) == 20 and f[8:12].all() and not f[:8].any() and not f[12:].any()
    L = interf.ListenBeforeTalk(1.0, 2.0, idle_min=2, window=1)
    q = cn(1000, 1.0)
    assert [L.update(cn(1000, 9.0)), L.update(q), L.update(q), L.update(q)] == [False, False, True, True]
    assert L.idle_run == 3 and L.busy_run == 0
    L.note_collision()
    assert L.w == 2
    L.note_success()
    assert L.w == 1
    L2 = interf.ListenBeforeTalk(1.0, 2.0, idle_min=1, window=8, seed=3)
    needs = set()
    for _ in range(30):
        L2.update(cn(100, 9.0))
        L2.update(cn(100, 1.0))
        needs.add(L2.need)
    assert len(needs) > 3 and min(needs) >= 1 and max(needs) <= 8


def test_pulses_and_cancel():
    p = np.abs(cn(6000, 1.0)) ** 2
    for k in range(0, 6000, 730):
        p[k + 211:k + 211 + 60] += 25
    T, ph, duty, strength = interf.pulse_train(p, 300, 1500)
    assert T == 730 and abs(ph - 211) <= 2 and abs(duty - 60 / 730) < 0.02 and strength > 0.3
    assert interf.pulse_train(np.abs(cn(6000, 1.0)) ** 2, 300, 1500)[3] < 0.15
    ref = sync.KeyedSequence(1000, 8).sequence
    h = np.array([0, 2.0, 0.5j, 0])
    want = cn(1000, 1.0)
    x = np.convolve(ref, h)[:1000] + want
    y, he, frac = interf.cancel(x, ref, 4)
    assert np.max(np.abs(he - h)) < 0.15 and frac > 0.75 and np.mean(np.abs(y - want) ** 2) < 0.05
    y2, he2, _ = interf.cancel(np.concatenate([ref[2:], [0, 0]]), ref, 4, lead=2)   # ref arrives 2 samples EARLY
    assert abs(he2[0] - 1) < 0.01 and np.mean(np.abs(y2) ** 2) < 0.01
