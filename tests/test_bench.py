import json

import torch

from maxrf_spectral_cnn.bench import model_only, row_from_timing_json
from maxrf_spectral_cnn.model import SpectralCNN


def test_model_only_runs():
    model = SpectralCNN(n_out=4, n_channels=64).eval()
    speed = model_only(model, torch.device("cpu"), 64, batch_size=32, n=128)
    assert speed > 0


def test_row_from_timing_json(tmp_path):
    p = tmp_path / "maps_timing.json"
    p.write_text(json.dumps({"n_spectra": 10, "spectra_per_s": 5.0, "device": "cuda (T4)"}))
    row = row_from_timing_json(p)
    assert row["device"] == "cuda (T4)" and row["spectra_per_s"] == 5.0
