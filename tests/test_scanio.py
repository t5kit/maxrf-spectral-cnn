import h5py
import numpy as np
import pytest

from maxrf_spectral_cnn.scanio import ScanError, open_scan, sample_rows


def test_hdf5_layouts(tmp_path):
    cube = np.arange(4 * 5 * 32, dtype=np.float64).reshape(4, 5, 32)
    p = tmp_path / "a.h5"
    with h5py.File(p, "w") as f:
        f.create_dataset("entry/spectra", data=np.moveaxis(cube, -1, 0))  # channels first
        f.create_dataset("entry/energy_eV", data=np.arange(32) * 100.0)
    with pytest.raises(ScanError):
        open_scan(p, dataset="nope")
    s = open_scan(p, channel_axis=0, energy_dataset="entry/energy_eV")  # only 3D dataset
    assert s.shape == (4, 5, 32)
    np.testing.assert_allclose(s.read_rows(1, 3), cube[1:3])
    np.testing.assert_allclose(s.energy, np.arange(32) * 0.1)  # eV -> keV
    s = open_scan(p, channel_axis=0, calibration=(0.01, 0.02))
    assert s.energy[1] == pytest.approx(0.03)


def test_npy_and_sample(tmp_path):
    cube = np.random.default_rng(0).poisson(3, size=(10, 4, 32)).astype(np.float32)
    np.save(tmp_path / "c.npy", cube)
    s = open_scan(tmp_path / "c.npy")
    assert s.energy is None and s.shape == (10, 4, 32)
    smp = sample_rows(s, max_rows=3)
    assert smp.n_pixels == 12 and smp.non_integer_frac == 0
    np.testing.assert_allclose(smp.sum_spectrum, cube[[0, 4, 9]].reshape(-1, 32).sum(0))


def test_errors(tmp_path):
    (tmp_path / "x.txt").write_text("hello")
    with pytest.raises(ScanError):
        open_scan(tmp_path / "x.txt")
    with pytest.raises(ScanError):
        open_scan(tmp_path / "missing.h5")
    with h5py.File(tmp_path / "two.h5", "w") as f:
        f.create_dataset("a", data=np.zeros((2, 2, 4)))
        f.create_dataset("b", data=np.zeros((2, 2, 4)))
    with pytest.raises(ScanError, match="--dataset"):
        open_scan(tmp_path / "two.h5")
