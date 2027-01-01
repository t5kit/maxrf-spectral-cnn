import h5py
import numpy as np
import pytest
import tifffile

from maxrf_spectral_cnn.compare import compare, normalise, read_edf, read_reference_maps


def test_normalise():
    assert normalise("IMAGES_Pb_L") == "Pb-L"
    assert normalise("images_Fe_K") == "Fe-K"
    assert normalise("Ca Ka") == "Ca-KL"
    assert normalise("Pb-L3") == "Pb-L3"
    assert normalise("s(Pb_L)") is None
    assert normalise("chisq") is None


def _write_edf(path, img):
    head = (
        f"{{\nHeaderID = EH:000001:000000:000000 ;\nByteOrder = LowByteFirst ;\n"
        f"DataType = FloatValue ;\nDim_1 = {img.shape[1]} ;\nDim_2 = {img.shape[0]} ;\n"
    )
    head = head.ljust(510) + "}\n"
    path.write_bytes(head.encode() + img.astype("<f4").tobytes())


def test_readers(tmp_path):
    img = np.arange(12, dtype=np.float32).reshape(3, 4)
    d = tmp_path / "pymca"
    d.mkdir()
    tifffile.imwrite(d / "images_Pb_L.tif", img)
    tifffile.imwrite(d / "images_s(Pb_L).tif", img * 0)
    _write_edf(d / "images_Fe_K.edf", img * 2)
    np.testing.assert_allclose(read_edf(d / "images_Fe_K.edf"), img * 2)
    ref = read_reference_maps(d)
    assert set(ref) == {"Pb-L", "Fe-K"}

    csvp = tmp_path / "fit.csv"
    lines = ['"row";"column";"Pb_L";"s(Pb_L)"']
    lines += [f"{r};{c};{img[r, c]};0" for r in range(3) for c in range(4)]
    csvp.write_text("\n".join(lines) + "\n")
    np.testing.assert_allclose(read_reference_maps(csvp)["Pb-L"], img)

    h5 = tmp_path / "fit.h5"
    with h5py.File(h5, "w") as f:
        f.create_dataset("scan/xrf_fit/results/parameters/Cu_K", data=img)
        f.create_dataset("scan/xrf_fit/results/uncertainties/Cu_K", data=img)
    assert list(read_reference_maps(h5)) == ["Cu-K"]


def test_compare_rows():
    maps = np.random.default_rng(0).uniform(0, 50, size=(3, 4, 2)).astype(np.float32)
    rows = compare(maps, ["Pb-L", "Fe-K"], {"Pb-L": maps[..., 0].T.copy()})  # transposed ok
    assert rows[0]["line"] == "Pb-L" and rows[0]["pearson"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        compare(maps, ["Pb-L"], {"Pb-L": np.zeros((5, 5))})
