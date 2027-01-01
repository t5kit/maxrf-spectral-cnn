import torch

from maxrf_spectral_cnn.augment import BIN_KEV, distort, sample_distortion


def _peak(centre_bin, n=1024, width=2.0):
    k = torch.arange(n, dtype=torch.float32)
    return 1e4 * torch.exp(-0.5 * ((k - centre_bin) / width) ** 2)[None]


def _centre(y):
    k = torch.arange(y.shape[1], dtype=torch.float64)
    return float((y[0].double() * k).sum() / y[0].double().sum())


def test_distort_identity_shift_gain_blur():
    x = _peak(300.5)
    z, one = torch.zeros(1), torch.ones(1)
    torch.testing.assert_close(distort(x, z, one, z), x)
    # Offset of 10 bins: the peak moves 10 bins up, counts kept.
    y = distort(x, z + 10 * BIN_KEV, one, z)
    assert abs(_centre(y) - 310.5) < 0.05
    assert abs(float(y.sum() / x.sum()) - 1) < 1e-5
    # Gain 1.01 at bin 300.5 (centre energy 300.5 * BIN): moves to 1.01 * 300.5.
    y = distort(x, z, one * 1.01, z)
    assert abs(_centre(y) - 1.01 * 300.5) < 0.05
    # Extra width: same centre and counts, wider.
    y = distort(x, z, one, z + 0.06)
    assert abs(_centre(y) - 300.5) < 0.05 and abs(float(y.sum() / x.sum()) - 1) < 1e-4
    assert float(y.max()) < 0.8 * float(x.max())


def test_sample_distortion_ranges():
    g = torch.Generator().manual_seed(0)
    off, gain, fw = sample_distortion(1000, 20, 0.004, 30, frac=0.5, generator=g)
    assert off.abs().max() <= 0.020 and (gain - 1).abs().max() <= 0.004
    assert fw.min() >= 0 and fw.max() <= 0.030
    untouched = (off == 0) & (gain == 1) & (fw == 0)
    assert 0.4 < untouched.float().mean() < 0.6
