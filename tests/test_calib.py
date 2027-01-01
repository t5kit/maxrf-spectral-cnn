import numpy as np

from maxrf_spectral_cnn.calib import (
    REFERENCE_PEAKS,
    TRAIN_AXIS,
    assess,
    edges_from_centres,
    energy_from_calibration,
    measure_peaks,
    rebin_matrix,
)


def toy_sum_spectrum(energy, shift=0.0, gain=1.0, extra_fwhm=0.0, rh=True):
    """Sum spectrum on ``energy`` with the reference peaks, as recorded by a detector
    whose axis reads E' = gain * E + shift (so the peaks appear shifted)."""
    de = np.median(np.diff(energy))
    y = 2000.0 + 50 * np.exp(-energy / 8) * 1000
    for p in REFERENCE_PEAKS:
        if p.name == "Rh-Ka" and not rh:
            continue
        fw = np.hypot(p.fwhm, extra_fwhm)
        s = fw / 2.3548
        c = gain * p.energy + shift
        y = y + 2e6 * de / (s * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((energy - c) / s) ** 2)
    return y


def test_rebin_keeps_counts_and_identity():
    r = rebin_matrix(TRAIN_AXIS)
    np.testing.assert_allclose(r, np.eye(1024), atol=1e-6)
    e2 = energy_from_calibration(2048, 0.5 * 15 / 1024, 15 / 1024)
    spec = np.random.default_rng(0).poisson(20, 2048).astype(float)
    out = spec @ rebin_matrix(e2)
    assert abs(out.sum() - spec.sum()) < 1e-3 * spec.sum()
    assert len(edges_from_centres(e2)) == 2049


def test_peaks_found_at_reference():
    peaks = measure_peaks(toy_sum_spectrum(TRAIN_AXIS))
    for p in peaks:
        assert p.found, p.name
        assert abs(p.shift_ev) <= 6, (p.name, p.shift_ev)
        assert abs(p.fwhm_diff_ev) <= 12, (p.name, p.fwhm_diff_ev)


def _levels(a):
    return {c.name: c.level for c in a.checks}


def test_assess_ok_and_corrects_offset():
    a = assess(toy_sum_spectrum(TRAIN_AXIS), TRAIN_AXIS, 5000, (1300, 2.6e6))
    assert not a.stopped and a.correction is None
    # Peaks recorded 45 eV too high: corrected back, residual within the limit.
    a = assess(toy_sum_spectrum(TRAIN_AXIS, shift=0.045), TRAIN_AXIS, 5000, (1300, 2.6e6))
    assert not a.stopped
    assert a.correction is not None
    off, gain = a.correction
    assert abs(off + gain * 10.0 - 10.0 + 0.045) < 0.01  # maps 10.045 keV back to 10 keV
    assert _levels(a)["calibration"] == "ok"


def test_assess_corrects_gain():
    a = assess(toy_sum_spectrum(TRAIN_AXIS, gain=1.01), TRAIN_AXIS, 5000, (1300, 2.6e6))
    assert not a.stopped, a.checks
    assert abs(a.correction[1] - 1 / 1.01) < 2e-3


def test_assess_stops():
    rng = (1300, 2.6e6)
    a = assess(toy_sum_spectrum(TRAIN_AXIS, extra_fwhm=0.2), TRAIN_AXIS, 5000, rng)
    assert _levels(a)["resolution"] == "stop"
    msg = next(c.message for c in a.checks if c.name == "resolution")
    assert "--weights robust" in msg  # wider peaks: the robust model is suggested
    a = assess(toy_sum_spectrum(TRAIN_AXIS, rh=False), TRAIN_AXIS, 5000, rng)
    assert _levels(a)["Rh tube"] == "stop"
    a = assess(toy_sum_spectrum(TRAIN_AXIS), None, 5000, rng)
    assert a.stopped
    a = assess(toy_sum_spectrum(TRAIN_AXIS), TRAIN_AXIS, 5000, rng, min_value=-3)
    assert _levels(a)["raw counts"] == "stop"
    short = TRAIN_AXIS[TRAIN_AXIS < 18]
    a = assess(toy_sum_spectrum(short), short, 5000, rng)
    assert _levels(a)["energy range"] == "stop"


def test_assess_counts_warning():
    a = assess(toy_sum_spectrum(TRAIN_AXIS), TRAIN_AXIS, 300, (1300, 2.6e6))
    assert _levels(a)["counts"] == "warn" and not a.stopped
