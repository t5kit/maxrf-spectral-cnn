import json

import h5py
import numpy as np
import torch
from test_calib import toy_sum_spectrum

from maxrf_spectral_cnn.calib import TRAIN_AXIS
from maxrf_spectral_cnn.cli import main
from maxrf_spectral_cnn.lines import OUTPUT_LINES
from maxrf_spectral_cnn.model import SpectralCNN
from maxrf_spectral_cnn.weights import export


def _weights(path):
    torch.manual_seed(0)
    m = SpectralCNN()
    ck = {"model": m.state_dict(), "output_lines": list(OUTPUT_LINES), "step": 3,
          "config": {"extra_relu": False, "phase_steps": (1, 1, 1), "scale_range": (0.05, 100),
                     "batch_size": 512, "lr": 1e-4, "data": []}}  # fmt: skip
    torch.save(export(ck, "toy"), path)
    return path


def _scan(path, rh=True, rows=6, cols=8):
    shape = toy_sum_spectrum(TRAIN_AXIS, rh=rh)
    shape = shape / shape.sum() * 5000
    rng = np.random.default_rng(0)
    with h5py.File(path, "w") as f:
        f.create_dataset("data", data=rng.poisson(shape, size=(rows, cols, 1024)).astype(float))
        f.create_dataset("x", data=TRAIN_AXIS)
    return path


def test_cli_end_to_end(tmp_path):
    w = _weights(tmp_path / "w.pt")
    scan = _scan(tmp_path / "scan.h5")
    out = tmp_path / "out"
    code = main([str(scan), "-o", str(out), "--weights", str(w), "--device", "cpu",
                 "--lines", "Pb-L,Fe-K", "--rgb", "Pb-L,Fe-K,Ca-K"])  # fmt: skip
    assert code == 0
    maps = np.load(out / "maps.npy")
    assert maps.shape == (6, 8, len(OUTPUT_LINES))
    assert (out / "tiff" / "Pb-L.tif").exists() and (out / "png" / "Pb-L.png").exists()
    assert (out / "rgb.png").exists() and (out / "summary.csv").exists()
    rep = json.loads((out / "report.json").read_text())
    assert not rep["forced"] and rep["drawn"]["png"] == ["Pb-L", "Fe-K"]


def test_cli_stops_and_force(tmp_path):
    w = _weights(tmp_path / "w.pt")
    scan = _scan(tmp_path / "scan.h5", rh=False)
    out = tmp_path / "out"
    assert main([str(scan), "-o", str(out), "--weights", str(w), "--device", "cpu"]) == 2
    assert "Rh tube" in (out / "report.txt").read_text()
    assert not (out / "maps.npy").exists()
    assert main([str(scan), "-o", str(out), "--weights", str(w), "--device", "cpu",
                 "--force"]) == 0  # fmt: skip
    assert json.loads((out / "report.json").read_text())["forced"]
    assert "UNVERIFIED" in (out / "report.txt").read_text()
