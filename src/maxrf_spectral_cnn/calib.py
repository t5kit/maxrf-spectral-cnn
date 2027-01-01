"""Energy axis of a scan: rebinning to the training axis, peak check, recalibration.

The network was trained on one energy axis only (the axis of the Zenodo files: 1024 bins
of 30/1024 keV from 0 to 30 keV) and on one detector resolution. It reads "a peak at this
channel with this width" as an element, so a scan must be put on the same axis first:

1. ``rebin_matrix``: count-preserving rebinning from the scan's own axis (any number of
   channels, any linear or quadratic calibration) to the training axis.
2. ``measure_peaks``: position and width (FWHM) of a few peaks that almost every painting
   scan with an Rh tube shows (Ar-K from air, Ca, Fe, Pb-L, the Rh-K scatter), measured on
   the sum spectrum with a Gaussian + linear background fit.
3. ``recalibrate``: a linear correction of the scan's axis from the measured positions, so
   that the peaks land where they are in the training data.

The reference positions and widths (``REFERENCE_PEAKS``) are measured with the same fit
on the sum spectra of the four painting scans of the Zenodo record that we have checked
against the reference maps (``scripts/calib_reference.py``). They are the validated
domain: on these scans the CNN agrees with the deconvolution. The sum of synthetic
training spectra gives nearly the same values (peaks 4-24 eV lower, Pb Lα 16 eV
narrower); moving a real scan by 6-20 eV toward them changes the results little.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: Training axis: 1024 bin centres from 0 to 30 keV (the ``x`` dataset of the Zenodo files).
N_BINS = 1024
E_MAX = 30.0
BIN_KEV = E_MAX / N_BINS
TRAIN_AXIS = (np.arange(N_BINS) + 0.5) * BIN_KEV


@dataclass(frozen=True)
class RefPeak:
    name: str
    energy: float  # keV: fitted centre on the synthetic sum spectrum
    fwhm: float  # keV: fitted FWHM on the synthetic sum spectrum
    window: float  # keV: half width of the fit window (kept clear of neighbour peaks)
    calibrate: bool = True  # used for the axis correction
    search: float = 0.08  # keV: the centre is searched within ± this of ``energy``


#: Mean of Vergine, Vergine_Detail, EternoA and Schiele (spread of the centres: 4-12 eV,
#: of the widths: 4-12 eV). In brackets: the same fit on 200,000 synthetic training spectra.
#: Tabulated energies: Ar Kα 2.957, Ca Kα 3.691, Fe Kα 6.400, Pb Lα1 10.551, Pb Lβ1 12.614,
#: Rh Kα 20.21 (tube line scattered by the painting; blended with its Compton peak).
REFERENCE_PEAKS: tuple[RefPeak, ...] = (
    RefPeak("Ar-Ka", 2.958, 0.103, 0.12),  # (2.943, 0.092)
    RefPeak("Ca-Ka", 3.692, 0.115, 0.15),  # (3.671, 0.116)
    RefPeak("Fe-Ka", 6.400, 0.142, 0.20),  # (6.392, 0.148)
    RefPeak("Pb-La", 10.545, 0.185, 0.25),  # (10.526, 0.168)
    RefPeak("Pb-Lb", 12.617, 0.189, 0.25),  # (12.608, 0.184)
    RefPeak("Rh-Ka", 20.160, 0.270, 0.40, calibrate=False, search=0.15),  # anode check only
)


def edges_from_centres(centres: np.ndarray) -> np.ndarray:
    """Bin edges (n + 1) from bin centres (n), half way between centres."""
    c = np.asarray(centres, dtype=np.float64)
    mid = (c[1:] + c[:-1]) / 2
    return np.concatenate([[c[0] - (mid[0] - c[0])], mid, [c[-1] + (c[-1] - mid[-1])]])


def energy_from_calibration(n_channels: int, a: float, b: float, c: float = 0.0) -> np.ndarray:
    """Energy (keV) of each channel, PyMca convention: E = a + b * ch + c * ch**2."""
    ch = np.arange(n_channels, dtype=np.float64)
    return a + b * ch + c * ch**2


def rebin_matrix(energy: np.ndarray, target: np.ndarray = TRAIN_AXIS) -> np.ndarray:
    """Matrix R (n_in, n_out) such that ``spectrum @ R`` is on the target axis.

    Each input bin spreads its counts over the target bins in proportion to the overlap
    of the two bins, so the total counts inside the common range are kept. Counts outside
    the target range (e.g. above 30 keV) are dropped; target bins outside the input range
    stay 0.
    """
    lo_in, hi_in = _lo_hi(edges_from_centres(energy))
    lo_out, hi_out = _lo_hi(edges_from_centres(target))
    overlap = np.minimum(hi_in[:, None], hi_out[None]) - np.maximum(lo_in[:, None], lo_out[None])
    width = (hi_in - lo_in)[:, None]
    return (np.clip(overlap, 0, None) / width).astype(np.float32)


def _lo_hi(edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a, b = edges[:-1], edges[1:]
    return np.minimum(a, b), np.maximum(a, b)


def is_training_axis(energy: np.ndarray, tol_kev: float = 1e-4) -> bool:
    return len(energy) == N_BINS and float(np.abs(energy - TRAIN_AXIS).max()) < tol_kev


@dataclass(frozen=True)
class PeakFit:
    name: str
    found: bool
    centre: float  # keV
    fwhm: float  # keV
    counts: float  # net counts of the peak in the sum spectrum
    significance: float  # net counts / sqrt(background counts under the peak)
    ref: RefPeak

    @property
    def shift_ev(self) -> float:
        return (self.centre - self.ref.energy) * 1000

    @property
    def fwhm_diff_ev(self) -> float:
        return (self.fwhm - self.ref.fwhm) * 1000


def fit_peak(
    spectrum: np.ndarray, energy: np.ndarray, ref: RefPeak, min_significance: float = 20.0
) -> PeakFit:
    """Gaussian + linear background, least squares over a grid of centres and widths.

    ``spectrum`` is a sum spectrum (large counts) on the axis ``energy`` (bin centres).
    """
    sel = np.abs(energy - ref.energy) <= ref.window
    e, y = energy[sel], spectrum[sel].astype(np.float64)
    none = PeakFit(ref.name, False, np.nan, np.nan, 0.0, 0.0, ref)
    if len(e) < 6 or y.sum() <= 0:
        return none
    de = float(np.median(np.abs(np.diff(energy))))
    centres = ref.energy + np.arange(-ref.search, ref.search + 1e-4, 0.002)
    fwhms = np.arange(0.06, 0.40, 0.004)
    w = 1 / np.sqrt(np.maximum(y, 1))  # Poisson weights
    w = w / w.mean()
    best = (np.inf, None)
    x0 = (e - ref.energy) / ref.window
    for c in centres:
        s = fwhms[:, None] / 2.3548
        g = np.exp(-0.5 * ((e[None] - c) / s) ** 2) * de / (s * np.sqrt(2 * np.pi))  # area 1
        # Design matrices for all widths at once: (n_w, n_e, 3) = [peak, 1, x].
        a = np.stack([g, np.ones_like(g), np.broadcast_to(x0, g.shape)], axis=-1) * w[:, None]
        yw = y * w
        ata = np.einsum("wek,wel->wkl", a, a)
        aty = np.einsum("wek,e->wk", a, yw)
        sol = np.linalg.solve(
            ata + 1e-12 * np.eye(3) * ata.trace(axis1=1, axis2=2)[:, None, None], aty[..., None]
        )[..., 0]
        res = ((np.einsum("wek,wk->we", a, sol) - yw[None]) ** 2).sum(1)
        i = int(np.argmin(res))
        if res[i] < best[0]:
            best = (res[i], (c, fwhms[i], sol[i]))
    _, (c, fw, sol) = best
    area = float(sol[0])
    s = fw / 2.3548
    under = np.abs(e - c) <= 1.2 * fw / 2
    bg = float(np.clip(sol[1] + sol[2] * x0[under], 0, None).sum())
    signif = area / np.sqrt(max(bg, 1.0))
    # A best fit on the border of the grid is no fit.
    edge = abs(c - ref.energy) > ref.search - 1e-3 or fw < 0.061 or fw > 0.399
    found = area > 0 and signif >= min_significance and not edge and s > 0
    return PeakFit(ref.name, bool(found), float(c), float(fw), area, float(signif), ref)


def measure_peaks(spectrum: np.ndarray, energy: np.ndarray = TRAIN_AXIS) -> list[PeakFit]:
    return [fit_peak(spectrum, energy, r) for r in REFERENCE_PEAKS]


def linear_correction(peaks: list[PeakFit]) -> tuple[float, float] | None:
    """(offset keV, gain) so that ``offset + gain * E_measured`` matches the reference.

    With one usable peak: offset only. With none: None.
    """
    use = [p for p in peaks if p.found and p.ref.calibrate]
    if not use:
        return None
    em = np.array([p.centre for p in use])
    er = np.array([p.ref.energy for p in use])
    wt = np.sqrt(np.array([p.significance for p in use]))
    if len(use) == 1 or np.ptp(em) < 2.0:
        return float(np.average(er - em, weights=wt)), 1.0
    a = np.stack([np.ones_like(em), em], 1) * wt[:, None]
    off, gain = np.linalg.lstsq(a, er * wt, rcond=None)[0]
    return float(off), float(gain)


# --- Checks before inference -----------------------------------------------------------

#: Limits of the checks (eV). Peak positions: after the correction. Width: median over the
#: peaks found, against the reference widths. See the calibration test in the README.
SHIFT_OK_EV, SHIFT_STOP_EV = 15.0, 30.0
FWHM_OK_EV, FWHM_STOP_EV = 20.0, 35.0
#: Shifts below this are left alone (the validated scans are within 4-12 eV).
CORRECT_ABOVE_EV = 10.0


@dataclass(frozen=True)
class Check:
    name: str
    level: str  # "ok", "warn" or "stop"
    message: str


@dataclass
class Assessment:
    checks: list[Check]
    energy: np.ndarray | None  # corrected axis of the scan (keV per channel)
    correction: tuple[float, float] | None  # (offset keV, gain) applied to the file axis
    peaks_before: list[PeakFit]
    peaks_after: list[PeakFit]

    @property
    def stopped(self) -> bool:
        return any(c.level == "stop" for c in self.checks)


def _level(value: float, ok: float, stop: float) -> str:
    return "ok" if value <= ok else ("warn" if value <= stop else "stop")


def assess(
    sum_spectrum: np.ndarray,
    energy: np.ndarray | None,
    mean_counts: float,
    count_range: tuple[float, float],
    min_value: float = 0.0,
    non_integer_frac: float = 0.0,
    recalibrate: bool = True,
) -> Assessment:
    """Checks that a scan is like the training data; corrected energy axis.

    ``sum_spectrum`` is on the scan's own channels, ``energy`` its axis (keV).
    ``count_range``: total counts per spectrum that the model was trained on.
    """
    checks: list[Check] = []
    add = checks.append
    if energy is None:
        add(Check("energy axis", "stop",
                  "the file has no energy axis: give the calibration with --calib A B [C] "
                  "(keV; E = A + B*channel + C*channel^2, as in PyMca)"))  # fmt: skip
        return Assessment(checks, None, None, [], [])

    # Data: raw counts.
    if min_value < 0:
        add(Check("raw counts", "stop",
                  f"negative values in the spectra (min {min_value:g}): the model needs raw "
                  "counts, not background-subtracted or processed spectra"))  # fmt: skip
    elif non_integer_frac > 0.01 and mean_counts < 50:
        add(Check("raw counts", "warn",
                  f"{non_integer_frac:.0%} of the values are not whole numbers and there are "
                  f"only {mean_counts:.1f} per spectrum: the spectra look normalised; the "
                  "model needs counts (the results scale with the input)"))  # fmt: skip
    elif non_integer_frac > 0.01:
        add(Check("raw counts", "ok",
                  f"non-negative; {non_integer_frac:.0%} of the values are not whole numbers "
                  "(e.g. rebinned spectra, as in the Zenodo scans)"))  # fmt: skip
    else:
        add(Check("raw counts", "ok", "whole, non-negative counts"))

    # Energy range.
    e_hi = float(np.max(energy))
    if e_hi < 21.0:
        add(Check("energy range", "stop",
                  f"the spectra end at {e_hi:.1f} keV; the model needs 0-30 keV "
                  "(at least up to the Rh-K scatter at 20.2 keV)"))  # fmt: skip
    elif e_hi < 29.0:
        add(Check("energy range", "warn",
                  f"the spectra end at {e_hi:.1f} keV; the model was trained on 0-30 keV; "
                  "the missing part is set to 0"))  # fmt: skip
    else:
        add(Check("energy range", "ok", f"up to {e_hi:.1f} keV"))

    def on_train_axis(e: np.ndarray) -> np.ndarray:
        return sum_spectrum.astype(np.float64) @ rebin_matrix(e).astype(np.float64)

    before = measure_peaks(on_train_axis(energy))
    cal = [p for p in before if p.found and p.ref.calibrate]
    corrected, correction, after = energy, None, before
    if not cal:
        add(Check("calibration", "stop",
                  "none of the reference peaks (Ar, Ca, Fe Kα, Pb Lα/Lβ) found within "
                  "±80 eV of its energy: check the energy calibration (--calib)"))  # fmt: skip
        return Assessment(checks, energy, None, before, before)
    if recalibrate and max(abs(p.shift_ev) for p in cal) > CORRECT_ABOVE_EV:
        off_t, gain_t = 0.0, 1.0
        for _ in range(3):  # a large gain error hides the high-energy peaks at first
            step = linear_correction(after)
            if step is None:
                break
            off_t, gain_t = step[0] + step[1] * off_t, step[1] * gain_t
            corrected = off_t + gain_t * energy
            after = measure_peaks(on_train_axis(corrected))
            found = [p for p in after if p.found and p.ref.calibrate]
            if found and max(abs(p.shift_ev) for p in found) <= CORRECT_ABOVE_EV:
                break
        correction = (off_t, gain_t)

    # Anode: Rh-K scattered by the painting.
    rh = next(p for p in after if p.name == "Rh-Ka")
    if rh.found:
        add(Check("Rh tube", "ok", f"Rh-K scatter peak found at {rh.centre:.2f} keV"))
    else:
        add(Check("Rh tube", "stop",
                  "no Rh-K scatter peak near 20.2 keV: the model was trained for an X-ray "
                  "tube with a rhodium anode (or the energy calibration is far off)"))  # fmt: skip

    cal_after = [p for p in after if p.found and p.ref.calibrate]
    names = ", ".join(f"{p.name} {p.shift_ev:+.0f}" for p in cal_after)
    worst_after = max((abs(p.shift_ev) for p in cal_after), default=np.inf)
    lvl = _level(worst_after, SHIFT_OK_EV, SHIFT_STOP_EV)
    span = np.ptp([p.ref.energy for p in cal_after]) if cal_after else 0.0
    if span < 3.0 and lvl == "ok":  # one peak, or only Ar and Ca: the gain is not checked
        lvl = "warn"
    msg = f"peak positions vs reference (eV): {names}"
    if correction is not None:
        off, gain = correction
        msg += f"; axis corrected by offset {off * 1000:+.1f} eV, gain {gain:.5f}"
    if span < 3.0:
        msg += "; the reference peaks found lie close together: the gain is not checked"
    if lvl == "stop":
        msg += "; the calibration does not match the training data closely enough"
    add(Check("calibration", lvl, msg))

    # Resolution.
    widths = [p for p in after if p.found and p.name in ("Ca-Ka", "Fe-Ka", "Pb-La", "Pb-Lb")]
    if widths:
        d = float(np.median([p.fwhm_diff_ev for p in widths]))
        desc = ", ".join(f"{p.name} {p.fwhm * 1000:.0f}" for p in widths)
        lvl = _level(abs(d), FWHM_OK_EV, FWHM_STOP_EV)
        msg = f"peak widths FWHM (eV): {desc}; {d:+.0f} eV against the training detector"
        if lvl != "ok":
            msg += "; a detector with another resolution gives wrong and false lines"
            if d > 0:
                msg += "; try the model trained on wider peaks (--weights robust)"
        add(Check("resolution", lvl, msg))
    else:
        add(Check("resolution", "warn", "no peak to measure the resolution"))

    # Counts.
    lo, hi = count_range
    if mean_counts < lo / 2:  # the validated scans go down to ~840 counts per spectrum
        add(
            Check(
                "counts",
                "warn",
                f"{mean_counts:.0f} counts per spectrum on average, well below the training "
                f"range ({lo:.0f}-{hi:.0f}): weak lines come out too low or as 0"
                + ("; try the low-count model (--weights lowcount)" if lo > 500 else ""),
            )
        )
    elif mean_counts > hi:
        add(Check("counts", "warn",
                  f"{mean_counts:.0f} counts per spectrum, above the training range "
                  f"({lo:.0f}-{hi:.0f})"))  # fmt: skip
    else:
        add(Check("counts", "ok", f"{mean_counts:.0f} counts per spectrum on average"))
    return Assessment(checks, corrected, correction, before, after)
