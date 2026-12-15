"""Tests for the HDF5 readers, on a toy file with the layout of the Zenodo synthetic files."""

import h5py
import numpy as np
import pytest

from maxrf_spectral_cnn.data import column_indices, iter_synthetic, read_info

COLUMNS = ["Pb-L", "Pb-L1", "Pb-L3", "Fe-K", "thickness", "time"]


@pytest.fixture
def toy_file(tmp_path):
    rng = np.random.default_rng(0)
    n, c = 10, 1024
    data = rng.poisson(50.0, size=(1, n, c)).astype(np.float64)
    labels = rng.uniform(0, 1e4, size=(1, n, len(COLUMNS)))
    path = tmp_path / "toy.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("data", data=data)
        f.create_dataset("labels", data=labels)
        f.create_dataset("x", data=(np.arange(c) + 0.5) * 30.0 / c)
        f.attrs.create("labels", COLUMNS, dtype=h5py.string_dtype())
        f.attrs.create("reflayer_elements", ["Pb", "Fe"], dtype=h5py.string_dtype())
    return path, data[0], labels[0]


def test_read_info(toy_file):
    path, data, _ = toy_file
    info = read_info(path)
    assert (info.n_spectra, info.n_channels) == data.shape
    assert info.columns == tuple(COLUMNS)
    assert info.line_names == ("Pb-L", "Pb-L1", "Pb-L3", "Fe-K")
    assert info.reflayer_elements == ("Pb", "Fe")
    assert info.energy.shape == (1024,)
    assert 0 < info.energy[0] < info.energy[-1] < 30


def test_iter_chunks_cover_all_rows(toy_file):
    path, data, labels = toy_file
    chunks = list(iter_synthetic(path, chunk_size=3))
    assert [len(x) for x, _ in chunks] == [3, 3, 3, 1]
    x = np.concatenate([c[0] for c in chunks])
    y = np.concatenate([c[1] for c in chunks])
    assert x.dtype == np.float32
    np.testing.assert_allclose(x, data, rtol=1e-6)
    np.testing.assert_allclose(y, labels[:, :4], rtol=1e-6)  # meta columns dropped


def test_iter_label_order_and_range(toy_file):
    path, data, labels = toy_file
    names = ["Fe-K", "Pb-L"]  # not in file order
    ((x, y),) = list(iter_synthetic(path, chunk_size=100, label_names=names, start=2, stop=5))
    np.testing.assert_allclose(x, data[2:5], rtol=1e-6)
    np.testing.assert_allclose(y, labels[2:5][:, [3, 0]], rtol=1e-6)


def test_unknown_label_raises(toy_file):
    path, _, _ = toy_file
    with pytest.raises(KeyError):
        column_indices(read_info(path), ["Hg-L"])
