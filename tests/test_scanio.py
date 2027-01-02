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


def _write_rpl(stem, cube, record="vector", big=False, extra=""):
    rows, cols, ch = cube.shape
    arr = cube if record == "vector" else np.moveaxis(cube, -1, 0)
    dt = np.dtype(">u2" if big else "<u2")
    (stem.with_suffix(".raw")).write_bytes(arr.astype(dt).tobytes())
    stem.with_suffix(".rpl").write_text(
        "key\tvalue\n"
        f"width\t{cols}\nheight\t{rows}\ndepth\t{ch}\noffset\t0\ndata-length\t2\n"
        f"data-type\tunsigned\nbyte-order\t{'big-endian' if big else 'little-endian'}\n"
        f"record-by\t{record}\n{extra}"
    )


def test_rpl_raw(tmp_path):
    cube = np.random.default_rng(1).poisson(5, size=(6, 7, 40)).astype(np.float32)
    _write_rpl(tmp_path / "v", cube, extra="ev-per-chan\t10\n")
    s = open_scan(tmp_path / "v.rpl")
    assert s.shape == (6, 7, 40)
    np.testing.assert_array_equal(s.read_rows(2, 5), cube[2:5])
    assert s.energy[3] == pytest.approx(0.03) and "offset 0" in s.energy_source
    _write_rpl(tmp_path / "i", cube, record="image", big=True,
               extra="depth-origin\t-100\ndepth-scale\t20\ndepth-units\teV\n")  # fmt: skip
    s = open_scan(tmp_path / "i.raw")  # the .raw file works too
    np.testing.assert_array_equal(s.read_rows(0, 6), cube)
    assert s.energy[0] == pytest.approx(-0.1) and s.energy[5] == pytest.approx(0.0)
    (tmp_path / "v.raw").write_bytes(b"short")
    with pytest.raises(ScanError, match="bytes"):
        open_scan(tmp_path / "v.rpl")


def _edf_bytes(img, extra=""):
    dims = "".join(f"Dim_{i + 1} = {n} ;\n" for i, n in enumerate(img.shape[::-1]))
    head = (f"{{\nHeaderID = EH:000001:000000:000000 ;\nByteOrder = LowByteFirst ;\n"
            f"DataType = FloatValue ;\n{dims}Size = {img.size * 4} ;\n{extra}")  # fmt: skip
    head = head.ljust(1022) + "}\n"
    return head.encode() + img.astype("<f4").tobytes()


def test_edf_layouts(tmp_path):
    cube = np.random.default_rng(2).poisson(5, size=(5, 6, 30)).astype(np.float32)
    folder = tmp_path / "rows"
    folder.mkdir()
    for r in range(5):  # one file per row, numbered without zero padding
        (folder / f"scan_{r}.edf").write_bytes(
            _edf_bytes(cube[r], "MCA a = 0.01 ;\nMCA b = 0.02 ;\n")
        )
    s = open_scan(folder)
    assert s.shape == (5, 6, 30)
    np.testing.assert_array_equal(s.read_rows(0, 5), cube)
    assert s.energy[1] == pytest.approx(0.03)
    one = tmp_path / "all.edf"  # one file with one image per row
    one.write_bytes(b"".join(_edf_bytes(cube[r]) for r in range(5)))
    s = open_scan(one)
    np.testing.assert_array_equal(s.read_rows(1, 4), cube[1:4])
    assert s.energy is None
    flipped = tmp_path / "t.edf"  # channels along Dim_2
    flipped.write_bytes(b"".join(_edf_bytes(cube[r].T) for r in range(5)))
    np.testing.assert_array_equal(open_scan(flipped, channel_axis=0).read_rows(0, 5), cube)
    cube3 = tmp_path / "c.edf"
    cube3.write_bytes(_edf_bytes(cube))
    np.testing.assert_array_equal(open_scan(cube3).read_rows(2, 3), cube[2:3])
    single = tmp_path / "s.edf"
    single.write_bytes(_edf_bytes(cube[0]))
    with pytest.raises(ScanError, match="folder"):
        open_scan(single)
