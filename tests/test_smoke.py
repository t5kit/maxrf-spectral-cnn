import maxrf_spectral_cnn


def test_version():
    assert maxrf_spectral_cnn.__version__ == "0.1.0"


def test_hdf5_roundtrip(tmp_path):
    # The Zenodo data is HDF5; make sure h5py works with float32 spectra of 1024 bins.
    import h5py
    import numpy as np

    path = tmp_path / "toy.h5"
    spectra = np.random.default_rng(0).poisson(5.0, size=(8, 1024)).astype("float32")
    with h5py.File(path, "w") as f:
        f.create_dataset("data", data=spectra)
    with h5py.File(path, "r") as f:
        assert f["data"].shape == (8, 1024)
        assert np.array_equal(f["data"][:], spectra)
