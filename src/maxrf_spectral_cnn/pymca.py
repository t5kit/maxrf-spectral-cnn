"""PyMca (deconvolution) baseline: configuration, fast linear fit, per-pixel timing.

PyMca5 is a dev dependency (``uv sync`` installs it); it is imported only when used.
Configuration (our assumptions; the authors' configuration is not published):
- peaks: element families of the scan's reference names (e.g. Pb-L -> Pb L)
- calibration from the file's energy axis, refined (zero, gain, noise, Fano) by a
  non-linear fit of a sum spectrum
- SNIP background, Si escape peaks
- ``Setup`` adds the physics left out of the simple configuration: a sample matrix
  (e.g. the lead-white preparation), air path, detector window and crystal, the Rh tube
  spectrum, pile-up and peak tails. The default ``Setup()`` is the simple configuration
  (one excitation energy, no attenuators, Gaussian peaks, no pile-up).
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass

import numpy as np


def family(name: str) -> tuple[str, str] | None:
    """'Pb-L' -> ('Pb', 'L'); None for names that are not an element family."""
    el, _, fam = name.partition("-")
    return (el, fam) if fam in ("K", "L", "M") and el.isalpha() else None


@dataclass(frozen=True)
class Setup:
    """Physics in the PyMca configuration beyond the simple one (all off by default)."""

    matrix: str | None = None  # chemical formula of a thick sample, e.g. "Pb3C2O8H2"
    matrix_density: float = 6.14  # g/cm3 (hydrocerussite)
    air_cm: float = 0.0  # air between sample and detector
    be_window_um: float = 0.0  # detector Be window
    si_detector_mm: float = 0.0  # detector crystal (efficiency at high energy)
    tube_kv: float | None = None  # Rh tube spectrum (needs a matrix); None: one energy
    tube_window_um: float = 125.0  # tube Be window
    pileup: bool = False
    tails: bool = False  # short tail, long tail and step (PyMca hypermet)
    split_l: tuple[str, ...] = ()  # fit L1, L2, L3 of these elements separately
    excitation_kev: float | None = None  # one-energy excitation (overrides the default)


def apply_setup(cfg: dict, setup: Setup, excitation: float) -> dict:
    cfg = copy.deepcopy(cfg)
    att = cfg["attenuators"]
    if setup.matrix:
        cfg["materials"]["Sample"] = {
            "Comment": "sample matrix", "Density": setup.matrix_density, "Thickness": 0.1,
            "CompoundList": [setup.matrix], "CompoundFraction": [1.0],
        }  # fmt: skip
        att["Matrix"] = [1, "Sample", setup.matrix_density, 0.1, 45.0, 45.0, 0, 90.0]
    if setup.air_cm:
        att["atmosphere"] = [1, "Air", 0.0012048, setup.air_cm, 1.0]
    if setup.be_window_um:
        att["window"] = [1, "Be1", 1.848, setup.be_window_um * 1e-4, 1.0]
    if setup.si_detector_mm:
        att["Detector"] = [1, "Si1", 2.33, setup.si_detector_mm * 0.1, 1.0]
    if setup.tube_kv:
        if not setup.matrix:
            raise ValueError("PyMca needs a matrix with a tube spectrum")
        from PyMca5.PyMcaPhysics.xrf import XRayTubeEbel

        e, w, flag = XRayTubeEbel.generateLists(
            "Rh", setup.tube_kv, window=["Be", 1.848, setup.tube_window_um * 1e-4]
        )
        keep = e > 1.0
        n = int(keep.sum())
        cfg["fit"].update(energy=list(e[keep]), energyweight=list(w[keep] / w[keep].sum()),
                          energyflag=[1] * n, energyscatter=[0] * n)  # fmt: skip
    else:
        excitation = setup.excitation_kev or excitation
        cfg["fit"].update(energy=[excitation], energyweight=[1.0], energyflag=[1],
                          energyscatter=[0])  # fmt: skip
    for el in setup.split_l:
        fams = cfg["peaks"].get(el)
        fams = [fams] if isinstance(fams, str) else list(fams or [])
        if "L" in fams:
            fams = [f for f in fams if f != "L"] + ["L1", "L2", "L3"]
            cfg["peaks"][el] = fams
    cfg["fit"]["sumflag"] = 1 if setup.pileup else 0
    cfg["fit"]["hypermetflag"] = 15 if setup.tails else 1
    cfg["concentrations"]["usematrix"] = 0
    return cfg


def make_config(energy: np.ndarray, names: list[str], emin: float, emax: float,
                excitation: float, setup: Setup | None = None) -> dict:  # fmt: skip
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
    return apply_setup(cfg, setup or Setup(), excitation)


def read_config(path: str) -> dict:
    """A PyMca .cfg file (e.g. one made with the PyMca GUI)."""
    from PyMca5.PyMcaIO import ConfigDict

    cd = ConfigDict.ConfigDict()
    cd.read(str(path))
    return dict(cd)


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
    for key, par in (("zero", "Zero"), ("gain", "Gain"), ("noise", "Noise"), ("fano", "Fano"),
                     ("sum", "Sum")):  # fmt: skip
        new["detector"][key] = float(m.fittedpar[m.PARAMETERS.index(par)])
    print("sum-spectrum fit: chisq {:.2f}; zero {:.4f} gain {:.5f} noise {:.4f} fano {:.3f}"
          .format(result["chisq"], *(new["detector"][k] for k in
                                     ("zero", "gain", "noise", "fano"))))  # fmt: skip

    return new, result


def fast_fit(cfg: dict, cube: np.ndarray) -> tuple[dict[str, np.ndarray], float]:
    """PyMca fast linear fit of every pixel; maps per family ('Pb-L': (h, w)), seconds.

    Sub-shells fitted separately (Pb L1, L2, L3) are also summed into their family.
    """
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
        if fam in ("K", "L", "M", "L1", "L2", "L3"):
            out[f"{el}-{fam}"] = np.asarray(img, dtype=np.float32)
            if fam[0] == "L" and len(fam) == 2:
                out[f"{el}-L"] = out.get(f"{el}-L", 0) + out[f"{el}-{fam}"]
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
