import h5py
import numpy as np
import torch

from maxrf_spectral_cnn.infer import predict_cube, read_reference, read_scan_info, save_maps
from maxrf_spectral_cnn.model import SpectralCNN


def _toy_scan(path, rows=5, cols=7, c=64):
    rng = np.random.default_rng(0)
    with h5py.File(path, "w") as f:
        f.create_dataset("data", data=rng.uniform(0, 50, size=(rows, cols, c)))
        f.create_dataset("labels", data=rng.uniform(0, 9, size=(rows, cols, 3)))
        f.create_dataset("x", data=np.linspace(0, 30, c))
        f.attrs.create("labels", ["Fe-K", "Rh-K", "Pb-L"], dtype=h5py.string_dtype())
    return path


def test_predict_cube_matches_direct(tmp_path):
    path = _toy_scan(tmp_path / "scan.h5")
    torch.manual_seed(0)
    model = SpectralCNN(n_out=4, n_channels=64).eval()
    # Small blocks and batches so the streaming code paths are used.
    maps, timing = predict_cube(model, path, "cpu", batch_size=4, rows_per_block=2)
    with h5py.File(path) as f:
        x = torch.from_numpy(f["data"][()].astype(np.float32)).reshape(-1, 64)
    with torch.no_grad():
        direct = model(x).numpy().reshape(5, 7, 4)
    np.testing.assert_allclose(maps, direct, rtol=1e-5, atol=1e-4)
    assert timing["n_spectra"] == 35

    save_maps(tmp_path / "maps.h5", maps, ["a", "b", "c", "d"], timing)
    with h5py.File(tmp_path / "maps.h5") as f:
        assert f["maps"].shape == (5, 7, 4)
        assert list(f.attrs["lines"]) == ["a", "b", "c", "d"]


def test_reference_reader(tmp_path):
    path = _toy_scan(tmp_path / "scan.h5")
    info = read_scan_info(path)
    assert info.shape == (5, 7, 64) and info.reference_names == ("Fe-K", "Rh-K", "Pb-L")
    ref = read_reference(path, ["Pb-L", "Fe-K"])
    with h5py.File(path) as f:
        np.testing.assert_allclose(ref, f["labels"][()][..., [2, 0]], rtol=1e-6)
