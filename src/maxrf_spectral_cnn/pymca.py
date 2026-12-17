"""PyMca (deconvolution) baseline: configuration, fast linear fit, per-pixel timing.

PyMca5 is a dev dependency (``uv sync`` installs it); it is imported only when used.
Configuration (our assumptions; the authors' configuration is not published):
- peaks: element families of the scan's reference names (e.g. Pb-L -> Pb L)
- calibration from the file's energy axis, refined (zero, gain, noise, Fano) by a
  non-linear fit of a sum spectrum
- SNIP background, Gaussian peaks, Si escape peaks, no attenuators, no pile-up
- one excitation energy (only the relative intensities within a family depend on it)
"""

from __future__ import annotations

import copy
import time

import numpy as np


def family(name: str) -> tuple[str, str] | None:
    """'Pb-L' -> ('Pb', 'L'); None for names that are not an element family."""
    el, _, fam = name.partition("-")
    return (el, fam) if fam in ("K", "L", "M") and el.isalpha() else None


def make_config(energy: np.ndarray, names: list[str], emin: float, emax: float,
                excitation: float) -> dict:  # fmt: skip
    from PyMca5.PyMcaPhysics.xrf import ClassMcaTheory

    cfg = ClassMcaTheory.McaTheory().getConfiguration()
    peaks: dict[str, list[str]] = {}
    for n in names:
        f = family(n)
        if f:
            peaks.setdefault(f[0], []).append(f[1])
    cfg["peaks"] = {el: fams if len(fams) > 1 else fams[0] for el, fams in peaks.items()}
    gain = float(energy[1] - energy[0])
    zero = float(energy[0])
    cfg["detector"].update(zero=zero, gain=gain, noise=0.08, fano=0.114, detele="Si",
                           deltazero=0.05, deltagain=0.0005)  # fmt: skip
    chan = lambda e: int(round((e - zero) / gain))  # noqa: E731
    cfg["fit"].update(
        xmin=chan(emin), xmax=chan(emax), energy=[excitation], energyweight=[1.0],
        energyflag=[1], energyscatter=[0], scatterflag=0, hypermetflag=1, escapeflag=1,
        sumflag=0, stripflag=1, stripalgorithm=1, snipwidth=20, fitweight=1, maxiter=20,
        linearfitflag=0, continuum=0,
    )  # fmt: skip
    return cfg


def refine_on_sum(cfg: dict, ysum: np.ndarray) -> tuple[dict, dict]:
    """Non-linear fit of the sum spectrum.

    Returns the configuration with zero/gain/noise/fano updated, and PyMca's digested
    result (energy, ydata, yfit, continuum) for a plot.
    """
    from PyMca5.PyMcaPhysics.xrf import ClassMcaTheory

    m = ClassMcaTheory.McaTheory()
    m.setConfiguration(cfg)
    x = np.arange(len(ysum), dtype=np.float64)
    m.setData(x=x, y=ysum, xmin=cfg["fit"]["xmin"], xmax=cfg["fit"]["xmax"])
    m.estimate()
    fitresult, result = m.startfit(digest=1)
    new = copy.deepcopy(cfg)
    for key, par in (("zero", "Zero"), ("gain", "Gain"), ("noise", "Noise"), ("fano", "Fano")):
        new["detector"][key] = float(m.fittedpar[m.PARAMETERS.index(par)])
    print("sum-spectrum fit: chisq {:.2f}; zero {:.4f} gain {:.5f} noise {:.4f} fano {:.3f}"
          .format(result["chisq"], *(new["detector"][k] for k in
                                     ("zero", "gain", "noise", "fano"))))  # fmt: skip

    return new, result


def fast_fit(cfg: dict, cube: np.ndarray) -> tuple[dict[str, np.ndarray], float]:
    """PyMca fast linear fit of every pixel; maps per family ('Pb-L': (h, w)), seconds."""
    from PyMca5.PyMcaPhysics.xrf.FastXRFLinearFit import FastXRFLinearFit

    fit = FastXRFLinearFit()
    fit.setFitConfiguration(cfg)
    t0 = time.perf_counter()
    buf = fit.fitMultipleSpectra(y=cube, weight=0, refit=True, save=False)
    dt = time.perf_counter() - t0
    params = np.asarray(buf["parameters"])
    out = {}
    for label, img in zip(buf.labels("parameters"), params, strict=True):
        el, _, fam = str(label).partition(" ")
        if fam in ("K", "L", "M"):
            out[f"{el}-{fam}"] = np.asarray(img, dtype=np.float32)
    return out, dt


def time_full_fit(cfg: dict, spectra: np.ndarray) -> float:
    """Seconds per spectrum of a full non-linear PyMca fit (the classical per-pixel fit)."""
    from PyMca5.PyMcaPhysics.xrf import ClassMcaTheory

    m = ClassMcaTheory.McaTheory()
    m.setConfiguration(cfg)
    x = np.arange(spectra.shape[1], dtype=np.float64)
    t0 = time.perf_counter()
    for y in spectra:
        m.setData(x=x, y=y, xmin=cfg["fit"]["xmin"], xmax=cfg["fit"]["xmax"])
        m.estimate()
        m.startfit(digest=0)
    return (time.perf_counter() - t0) / len(spectra)
