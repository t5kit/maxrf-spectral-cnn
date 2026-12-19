import pytest
import torch

from maxrf_spectral_cnn.augment import sample_scale, scale_and_noise
from maxrf_spectral_cnn.lines import OUTPUT_LINES
from maxrf_spectral_cnn.model import MatmulCNN, SpectralCNN, set_phase
from maxrf_spectral_cnn.train import scaled_l1_loss


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return SpectralCNN().double().eval()


def test_shapes_and_no_bias(model):
    x = torch.rand(3, 1024, dtype=torch.float64)
    assert model(x).shape == (3, len(OUTPUT_LINES)) == (3, 59)
    assert model(x.unsqueeze(1)).shape == (3, 59)
    assert all("bias" not in name for name, _ in model.named_parameters())
    assert model.fc1.weight.shape == (6144, 6144)


def test_intermediate_shapes(model):
    shapes = {}
    for name in ["conv1", "conv2", "conv3", "conv4", "conv5"]:
        getattr(model, name).register_forward_hook(
            lambda m, i, o, name=name: shapes.__setitem__(name, tuple(o.shape[1:]))
        )
    model(torch.rand(1, 1024, dtype=torch.float64))
    assert shapes == {
        "conv1": (24, 1024),
        "conv2": (48, 512),
        "conv3": (96, 256),
        "conv4": (192, 128),
        "conv5": (192, 32),
    }


@pytest.mark.parametrize("extra_relu", [False, True])
def test_doubling_input_doubles_output(extra_relu):
    torch.manual_seed(1)
    net = SpectralCNN(extra_relu=extra_relu).double().eval()
    x = torch.rand(4, 1024, dtype=torch.float64) * 100
    with torch.no_grad():
        y1, y2 = net(x), net(2 * x)
    torch.testing.assert_close(y2, 2 * y1, rtol=1e-10, atol=1e-10)


def test_softplus_non_negative(model):
    model.softplus = True
    try:
        y = model(torch.rand(8, 1024, dtype=torch.float64))
        assert (y >= 0).all()
    finally:
        model.softplus = False


def test_phase1_freezes_fc1():
    torch.manual_seed(2)
    net = SpectralCNN()
    set_phase(net, 1)
    w0 = net.fc1.weight.detach().clone()
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=1e-3)
    x, y = torch.rand(4, 1024), torch.rand(4, 59)
    loss = scaled_l1_loss(net(x), y, torch.ones(4))
    loss.backward()
    opt.step()
    assert net.fc1.weight.grad is None
    assert torch.equal(net.fc1.weight, w0)
    set_phase(net, 2)
    assert net.fc1.weight.requires_grad and not net.softplus
    set_phase(net, 3)
    assert net.softplus


def test_sample_scale_range():
    g = torch.Generator().manual_seed(0)
    for dist in ["loguniform", "uniform"]:
        s = sample_scale(10_000, dist=dist, generator=g)
        assert s.min() >= 0.05 and s.max() <= 100
    s = sample_scale(100_000, generator=g)
    # Log-uniform: half of the values below the geometric mean sqrt(0.05 * 100) ~ 2.24.
    assert abs((s < (0.05 * 100) ** 0.5).float().mean().item() - 0.5) < 0.01


def test_scale_and_noise_mean_and_seed():
    spectra = torch.full((2, 1024), 1000.0)  # 1000 counts per bin over 1000 s
    labels = torch.tensor([[5000.0], [10.0]])
    scale = torch.tensor([10.0, 0.5])
    x, y = scale_and_noise(
        spectra, labels, scale, base=1000.0, generator=torch.Generator().manual_seed(0)
    )
    torch.testing.assert_close(y, torch.tensor([[50.0], [0.005]]))
    # Expected counts per bin: 1 count/s * scale -> 10 and 0.5.
    assert abs(x[0].mean().item() - 10) < 0.5 and abs(x[1].mean().item() - 0.5) < 0.1
    assert torch.equal(x, x.round())  # integer counts
    x2, _ = scale_and_noise(
        spectra, labels, scale, base=1000.0, generator=torch.Generator().manual_seed(0)
    )
    assert torch.equal(x, x2)


def test_scaled_l1_loss():
    pred = torch.tensor([[110.0, 90.0], [1.1, 0.9]])
    target = torch.tensor([[100.0, 100.0], [1.0, 1.0]])
    scale = torch.tensor([100.0, 1.0])
    # Same relative error -> same contribution: (10/100 + 0.1/1) / 2 = 0.1
    torch.testing.assert_close(scaled_l1_loss(pred, target, scale), torch.tensor(0.1))


@pytest.mark.parametrize("extra_relu", [False, True])
@pytest.mark.parametrize("softplus", [False, True])
def test_matmul_cnn_matches_conv1d(extra_relu, softplus):
    torch.manual_seed(1)
    m = SpectralCNN(extra_relu=extra_relu, softplus=softplus).double().eval()
    fast = MatmulCNN(m, chunk=3)  # several chunks
    x = torch.poisson(torch.rand(7, 1024, dtype=torch.float64) * 5)
    with torch.no_grad():
        want = m(x)
    got = fast(x)
    assert got.shape == want.shape == (7, 59)
    assert torch.allclose(got, want, rtol=1e-9, atol=1e-9)
    assert torch.allclose(fast(x.unsqueeze(1)), want, rtol=1e-9, atol=1e-9)
    assert fast.n_out == m.n_out == 59
