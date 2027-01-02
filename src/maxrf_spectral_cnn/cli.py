"""``maxrf-maps``: elemental maps of an MA-XRF scan with the CNN.

    maxrf-maps SCAN.h5                       # maps next to the scan, in SCAN_maps/
    maxrf-maps SCAN.h5 --compare PYMCA_DIR   # and side by side with a PyMca fit
    maxrf-maps SCAN.npy --calib 0.0 0.0293   # a NumPy cube with its energy calibration
    maxrf-maps SCAN.h5 --check-only          # only the checks, no maps

Before computing, the command checks that the scan is like the data the network was
trained on (raw counts, 0-30 keV, Rh tube, energy calibration, detector resolution, counts
per spectrum) and puts the spectra on the training energy axis. If a check fails it stops
and says why; ``--force`` computes anyway and marks the results as unverified.
Exit codes: 0 done, 1 error, 2 stopped by a check.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from . import __version__
from .calib import assess, is_training_axis, rebin_matrix
from .lines import RELIABLE, display_name
from .scanio import ScanError, open_scan, sample_rows
from .weights import RELEASES, count_range

MARK = {"ok": "  ok  ", "warn": " WARN ", "stop": " STOP "}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="maxrf-maps",
        description="Elemental maps (PNG, TIFF, NumPy) of an MA-XRF scan with a 1D CNN "
        "(unofficial implementation of Preisler et al., Sci. Adv. 2024). "
        "Values are net counts of each line, not concentrations.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("\n\n", 1)[1].split("Exit codes")[0],
    )
    p.add_argument("scan", type=Path,
                   help="scan: HDF5 (.h5, .hdf5, .nxs), NumPy (.npy), Lispix (.rpl + .raw), "
                   "EDF (a folder with one file per row, or one file)")  # fmt: skip
    p.add_argument("-o", "--out", type=Path, help="output folder (default: SCAN_maps/ next to "
                   "the scan)")  # fmt: skip
    g = p.add_argument_group("input")
    g.add_argument("--dataset", help="HDF5 dataset with the spectra (default: data, or the "
                   "only 3D dataset)")  # fmt: skip
    g.add_argument("--channels-first", action="store_true",
                   help="the spectra are stored as (channels, rows, cols); "
                   "EDF: channels along Dim_2")  # fmt: skip
    g.add_argument("--energy-dataset", help="HDF5 dataset with the energy of each channel "
                   "(keV or eV; default: x if present)")  # fmt: skip
    g.add_argument("--calib", type=float, nargs="+", metavar=("A", "B"),
                   help="energy calibration in keV: E = A + B*channel (+ C*channel^2); "
                   "replaces the axis in the file")  # fmt: skip
    g = p.add_argument_group("model")
    g.add_argument("--weights", default="base",
                   help=f"release name ({', '.join(RELEASES)}) or a weights file "
                   "(default: base; lowcount below ~1,300 counts per spectrum; "
                   "robust for peaks wider than the training detector's)")  # fmt: skip
    g.add_argument("--device", default="auto", help="auto, cpu, mps or cuda")
    g.add_argument("--batch-size", type=int, default=8192)
    g = p.add_argument_group("checks")
    g.add_argument("--check-only", action="store_true", help="run the checks and stop")
    g.add_argument("--force", action="store_true",
                   help="compute even if a check fails (results marked unverified)")  # fmt: skip
    g.add_argument("--no-recalibrate", action="store_true",
                   help="do not correct the energy axis from the peak positions")  # fmt: skip
    g = p.add_argument_group("output")
    g.add_argument("--lines", help="draw these lines only, e.g. Pb-L,Hg-L,Cu-K (any line)")
    g.add_argument("--cmap", default="gray", help="colour map of the PNGs (default gray; "
                   "e.g. viridis, inferno, magma)")  # fmt: skip
    g.add_argument("--rgb", help="three lines for rgb.png as R,G,B, e.g. Hg-L,Cu-K,Pb-L "
                   "(default: the three strongest reliable lines)")  # fmt: skip
    g.add_argument("--compare", type=Path, help="PyMca results to compare with: folder of "
                   "TIFF/EDF images, CSV, or HDF5")  # fmt: skip
    g.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def _split(s: str | None) -> list[str] | None:
    return [t.strip() for t in s.split(",") if t.strip()] if s else None


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    try:
        return run(a)
    except (ScanError, FileNotFoundError, ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


def run(a: argparse.Namespace) -> int:
    if a.calib is not None and len(a.calib) not in (2, 3):
        raise ValueError("--calib takes 2 or 3 numbers: A B [C]")
    scan = open_scan(a.scan, dataset=a.dataset, channel_axis=0 if a.channels_first else -1,
                     energy_dataset=a.energy_dataset,
                     calibration=tuple(a.calib) if a.calib else None)  # fmt: skip
    out = a.out or a.scan.with_name(a.scan.stem + "_maps")
    rows, cols, ch = scan.shape
    print(f"{scan.path.name}: {rows} x {cols} pixels, {ch} channels; energy axis: "
          f"{scan.energy_source}")  # fmt: skip

    from .weights import load_file, resolve

    wpath = resolve(a.weights)
    ck = load_file(wpath)
    crange = count_range(ck)

    t0 = time.perf_counter()
    smp = sample_rows(scan)
    res = assess(smp.sum_spectrum, scan.energy, float(smp.totals.mean()), crange,
                 smp.min_value, smp.non_integer_frac,
                 recalibrate=not a.no_recalibrate)  # fmt: skip
    print(f"checks ({smp.n_pixels} sampled spectra, {time.perf_counter() - t0:.1f} s):")
    for c in res.checks:
        print(f"  [{MARK[c.level]}] {c.name}: {c.message}")
    report = {
        "tool": f"maxrf-maps {__version__}",
        "scan": str(scan.path.name),
        "shape": [rows, cols, ch],
        "energy_axis": scan.energy_source,
        "weights": {
            "file": wpath.name,
            "name": ck.get("name", a.weights),
            "count_range": list(crange),
        },  # fmt: skip
        "checks": [c.__dict__ for c in res.checks],
        "energy_correction": None
        if res.correction is None
        else {"offset_kev": res.correction[0], "gain": res.correction[1]},  # fmt: skip
        "forced": False,
        "notice": "Net counts of each line (peak areas), not concentrations. Unofficial "
        "implementation, research use; check important results with a deconvolution (PyMca).",
    }
    if res.stopped and not a.force:
        print("stopped: the scan is not like the training data (see STOP above). "
              "Use --force to compute anyway; the results would be unverified.")  # fmt: skip
        if not a.check_only:
            _write_report(out, report)
        return 2
    if res.stopped:
        report["forced"] = True
        print("--force: computing anyway; the results are UNVERIFIED")
    if a.check_only:
        return 0

    import torch

    from .infer import device_name, load_model, predict_cube
    from .outputs import write_numbers, write_pictures
    from .train import pick_device

    dev = pick_device(a.device)
    model, lines, _ = load_model(wpath, dev)
    energy = res.energy
    if energy is None and ch != 1024:
        raise ValueError("no energy axis: give the calibration with --calib A B [C]")
    rebin = None if energy is None or is_training_axis(energy) else rebin_matrix(energy)
    model(torch.zeros(8, 1024, device=dev))  # warm-up

    def progress(done: int, total: int) -> None:
        print(f"\r  {done}/{total} rows", end="", flush=True)

    maps, timing = predict_cube(model, scan, dev, a.batch_size, rebin=rebin, progress=progress)
    print(f"\r{timing['n_spectra']} spectra in {timing['total_s']:.1f} s "
          f"({timing['spectra_per_s']:.0f} spectra/s on {device_name(dev)})")  # fmt: skip
    report["timing"] = {**timing, "device": device_name(dev)}

    stats = write_numbers(out, maps, lines)
    only = _split(a.lines)
    rgb = _split(a.rgb)
    for name in (only or []) + (rgb or []):
        if name not in lines:
            raise ValueError(f"unknown line {name!r}; lines: {', '.join(lines)}")
    if rgb is not None and len(rgb) != 3:
        raise ValueError("--rgb takes three lines")
    drawn = write_pictures(out, maps, lines, stats, a.cmap, only, rgb)
    report["drawn"] = drawn
    if a.compare:
        from .compare import read_reference_maps, write_comparison

        ref = read_reference_maps(a.compare)
        rows_cmp = write_comparison(out / "compare", maps, lines, ref,
                                    only or drawn["png"] + drawn["png_check"])  # fmt: skip
        report["compare"] = {"reference": str(a.compare.name), "lines": rows_cmp}
        print(f"compared with {a.compare.name}: {len(rows_cmp)} lines in common")
        for r in rows_cmp:
            if r["line"] in RELIABLE:
                print(f"  {display_name(r['line']):6} r = {r['pearson']:.3f}, "
                      f"sum ratio {r['sum_ratio']:.2f}")  # fmt: skip
    _write_report(out, report)
    present = [s["line"] for s in stats if s["present"] and s["line"] in drawn["png"]]
    print(f"saved in {out}/: maps.npy, tiff/ ({len(lines)} lines), summary.csv, "
          f"png/ ({len(drawn['png'])}), png_check/ ({len(drawn['png_check'])}), overview.png"
          f"{', rgb.png' if 'rgb' in drawn else ''}, report.txt")  # fmt: skip
    if present:
        print("main lines: " + ", ".join(display_name(n) for n in present))
    return 0


def _write_report(out: Path, report: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=1, default=_json) + "\n")
    lines = [f"{report['tool']} - {report['scan']}", ""]
    if report.get("forced"):
        lines += ["RESULTS UNVERIFIED: computed with --force although a check failed.", ""]
    lines += ["Checks:"] + [f"  [{c['level']}] {c['name']}: {c['message']}"
                            for c in report["checks"]]  # fmt: skip
    if "timing" in report:
        t = report["timing"]
        lines += ["", f"{t['n_spectra']} spectra in {t['total_s']:.1f} s on {t['device']}"]
    lines += ["", f"Weights: {report['weights']['file']}", "", report["notice"]]
    (out / "report.txt").write_text("\n".join(lines) + "\n")


def _json(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


if __name__ == "__main__":
    sys.exit(main())
