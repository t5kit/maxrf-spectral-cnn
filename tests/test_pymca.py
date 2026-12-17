import numpy as np
import pytest

pytest.importorskip("PyMca5")

from maxrf_spectral_cnn.pymca import Setup, family, make_config  # noqa: E402

ENERGY = 0.0146 + 0.0293 * np.arange(1024)


def test_family():
    assert family("Pb-L") == ("Pb", "L") and family("Fe-KL") is None and family("time") is None


def test_simple_config():
    cfg = make_config(ENERGY, ["Pb-L", "Pb-M", "Fe-K", "Rh-K"], 1.0, 28.0, 28.0)
    assert cfg["peaks"]["Pb"] == ["L", "M"] and cfg["peaks"]["Fe"] == "K"
    assert cfg["fit"]["energy"] == [28.0] and cfg["fit"]["sumflag"] == 0
    assert cfg["fit"]["xmin"] == round((1.0 - 0.0146) / 0.0293)


def test_setup_options():
    setup = Setup(matrix="Pb3C2O8H2", tube_kv=50, air_cm=1, pileup=True, tails=True,
                  split_l=("Pb",))  # fmt: skip
    cfg = make_config(ENERGY, ["Pb-L", "Pb-M"], 1.0, 28.0, 28.0, setup)
    assert cfg["attenuators"]["Matrix"][0] == 1 and cfg["attenuators"]["atmosphere"][0] == 1
    assert len(cfg["fit"]["energy"]) > 10 and abs(sum(cfg["fit"]["energyweight"]) - 1) < 1e-9
    assert cfg["peaks"]["Pb"] == ["M", "L1", "L2", "L3"]
    assert cfg["fit"]["sumflag"] == 1 and cfg["fit"]["hypermetflag"] == 15
    with pytest.raises(ValueError):
        make_config(ENERGY, ["Pb-L"], 1.0, 28.0, 28.0, Setup(tube_kv=50))
