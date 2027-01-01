import csv

import h5py
import numpy as np
import torch

from maxrf_spectral_cnn.data import load_split
from maxrf_spectral_cnn.train import TrainConfig, train

N_OUT = 3


def _toy_h5(path, n, c=64, seed=0):
    rng = np.random.default_rng(seed)
    cols = ["A-K", "B-K", "C-L", "thickness", "time"]
    labels = rng.uniform(0, 1e4, size=(1, n, len(cols)))
    labels[..., -1] = 1000.0
    with h5py.File(path, "w") as f:
        f.create_dataset("data", data=rng.uniform(100, 1e4, size=(1, n, c)))
        f.create_dataset("labels", data=labels)
        f.create_dataset("x", data=np.linspace(0, 30, c))
        f.attrs.create("labels", cols, dtype=h5py.string_dtype())
    return path


def test_load_split(tmp_path):
    a = _toy_h5(tmp_path / "a.h5", 40, seed=1)
    b = _toy_h5(tmp_path / "b.h5", 60, seed=2)
    names = ["C-L", "time"]
    out = load_split([a, b], names, val_frac=0.1, seed=0)
    (xt, yt), (xv, _) = out["train"], out["val"]
    assert (len(xt), len(xv)) == (90, 10)
    assert yt.shape == (90, 2) and xt.dtype == np.float32
    # Every spectrum is in exactly one part.
    with h5py.File(a) as fa, h5py.File(b) as fb:
        all_x = np.concatenate([fa["data"][0], fb["data"][0]]).astype(np.float32)
    got = np.concatenate([xt, xv])
    assert sorted(map(bytes, got)) == sorted(map(bytes, all_x))
    # The validation part of a file does not depend on the other files.
    (xv_a, _) = load_split([a], names, 0.1, 0, with_train=False)["val"]
    (xv_ba, _) = load_split([b, a], names, 0.1, 0, with_train=False)["val"]
    assert {bytes(r) for r in xv_a} <= {bytes(r) for r in xv_ba}


def _toy_data(n=256, c=64, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(100, 1e3, size=(n, c)).astype(np.float32)
    y = np.concatenate([x[:, :N_OUT] * 2, np.full((n, 1), 1000.0, np.float32)], axis=1).astype(
        np.float32
    )
    return {"train": (x[:200], y[:200]), "val": (x[200:], y[200:])}


def _cfg(out, **kw):
    base = dict(out=str(out), phase_steps=(4, 4, 4), batch_size=16, eval_every=2,
                ckpt_every=3, device="cpu", val_max=32)  # fmt: skip
    return TrainConfig(**{**base, **kw})


def test_train_phases_and_resume(tmp_path):
    data = _toy_data()
    # Run 1 stops inside phase 2; run 2 resumes and finishes.
    train(_cfg(tmp_path, stop_at_step=6), data)
    ck = torch.load(tmp_path / "last.pt", weights_only=False)
    assert ck["step"] == 6
    p1 = torch.load(tmp_path / "phase1.pt", weights_only=False)
    train(_cfg(tmp_path), data)
    ck = torch.load(tmp_path / "last.pt", weights_only=False)
    assert ck["step"] == 12
    for k in ["phase2.pt", "phase3.pt"]:
        assert (tmp_path / k).exists()
    # FC1 is frozen in phase 1 ...
    torch.manual_seed(0)
    from maxrf_spectral_cnn.model import SpectralCNN

    init = SpectralCNN(n_out=N_OUT, n_channels=64)
    assert torch.equal(p1["model"]["fc1.weight"], init.fc1.weight)
    # ... and trained afterwards.
    assert not torch.equal(ck["model"]["fc1.weight"], init.fc1.weight)
    rows = list(csv.DictReader(open(tmp_path / "log.csv")))
    steps = [int(r["step"]) for r in rows]
    assert steps == sorted(steps) and steps[-1] == 12 and 6 in steps
    assert {r["phase"] for r in rows} == {"1", "2", "3"}


def test_finetune_from_checkpoint(tmp_path):
    data = _toy_data()
    train(_cfg(tmp_path / "base"), data)
    init = tmp_path / "base" / "phase3.pt"
    start = torch.load(init, weights_only=False)["model"]
    # Phase 3 only, from the base weights, with the L2 loss and a narrow scale range;
    # a tiny learning rate keeps the weights next to the starting ones.
    train(_cfg(tmp_path / "ft", phase_steps=(0, 0, 3), init=str(init), lr=1e-12,
               loss="l2", scale_range=(0.01, 1.0)), data)  # fmt: skip
    ck = torch.load(tmp_path / "ft" / "last.pt", weights_only=False)
    assert ck["step"] == 3 and ck["config"]["loss"] == "l2"
    assert tuple(ck["config"]["scale_range"]) == (0.01, 1.0)
    assert (tmp_path / "ft" / "phase3.pt").exists()
    for k, v in start.items():
        assert torch.allclose(v, ck["model"][k], atol=1e-6), k
    rows = list(csv.DictReader(open(tmp_path / "ft" / "log.csv")))
    assert {r["phase"] for r in rows} == {"3"}


def test_train_with_detector_jitter(tmp_path):
    data = _toy_data()
    train(_cfg(tmp_path / "j", phase_steps=(0, 0, 2), jitter_offset_ev=20, jitter_gain=0.004,
               jitter_fwhm_ev=30), data)  # fmt: skip
    rows = list(csv.DictReader(open(tmp_path / "j" / "log.csv")))
    assert rows and all(r["val_loss_jitter"] not in ("", "nan") for r in rows)
