"""Training on the synthetic spectra: phase 1 (FC1 frozen), phase 2, phase 3 (Softplus).

Usage (local or Colab):
    python -m maxrf_spectral_cnn.train --data data/raw/Rh231_*.h5 --out results/step3

Runs resume from ``<out>/last.pt`` when it exists, so a run cut by a time limit (e.g. a
Colab session) continues where it stopped. Optimizer: Adam, lr 1e-4, batch 512 (paper).
The number of steps per phase is not given in the paper: set it with ``--phase-steps``.

Fine-tuning (our experiment, not in the paper): ``--init`` starts from the weights of a
checkpoint (e.g. ``phase3.pt``) with a new optimizer; ``--phase-steps 0 0 N`` then runs
N steps of phase 3 only. ``--scale-range`` changes the range of the scale factor (step 1)
and ``--loss l2`` replaces the L1 loss by a squared error (predicts the mean instead of
the median of the possible counts).

Detector variation (our experiment): ``--jitter-offset-ev``, ``--jitter-gain`` and
``--jitter-fwhm-ev`` move and widen the peaks of each training spectrum at random
(``augment.distort``; labels unchanged), so that the network tolerates a scan whose energy
calibration or resolution differs a little from the simulated detector.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from .augment import SCALE_RANGE, distort, sample_distortion, sample_scale, scale_and_noise
from .data import load_split
from .lines import OUTPUT_LINES
from .model import SpectralCNN, set_phase

LABEL_COLUMNS = (*OUTPUT_LINES, "time")  # live time is the base of the scale factor


def scaled_l1_loss(pred: torch.Tensor, target: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """L1 loss divided by the scale factor of each spectrum: mean over lines, then over batch.

    Without the division, spectra with a large scale factor (more counts, larger absolute
    errors) would dominate the loss.
    """
    per_spectrum = (pred - target).abs().mean(dim=1)
    return (per_spectrum / scale).mean()


def scaled_l2_loss(pred: torch.Tensor, target: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Squared error divided by the scale factor (not in the paper).

    Poisson noise makes the error variance grow like the counts, i.e. like the scale
    factor, so dividing by it keeps spectra of all scales at similar weight.
    """
    per_spectrum = (pred - target).square().mean(dim=1)
    return (per_spectrum / scale).mean()


LOSSES = {"l1": scaled_l1_loss, "l2": scaled_l2_loss}


@dataclass
class TrainConfig:
    data: list[str] = field(default_factory=list)
    out: str = "results/step3"
    phase_steps: tuple[int, int, int] = (50_000, 150_000, 50_000)
    batch_size: int = 512
    lr: float = 1e-4
    scale_dist: str = "loguniform"
    scale_range: tuple[float, float] = SCALE_RANGE
    loss: str = "l1"
    init: str | None = None  # start from the weights of this checkpoint (fine-tuning)
    jitter_offset_ev: float = 0.0  # detector variation: offset uniform in ± this
    jitter_gain: float = 0.0  # gain uniform in 1 ± this
    jitter_fwhm_ev: float = 0.0  # extra FWHM (at Fe Kα) uniform in [0, this]
    jitter_frac: float = 1.0  # share of the spectra that are distorted
    val_frac: float = 0.05
    val_max: int = 20_000  # validation spectra used during training (fixed noise)
    eval_every: int = 1000
    ckpt_every: int = 2000
    seed: int = 0
    extra_relu: bool = False
    device: str = "auto"
    stop_after_minutes: float | None = None  # save and exit (for session time limits)
    stop_at_step: int | None = None  # save and exit at this step (for tests)


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elif dev.type == "mps":
        torch.mps.synchronize()


def _save(obj: dict, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)  # never leave a half-written checkpoint


def _jitter_on(cfg: TrainConfig) -> bool:
    return bool(cfg.jitter_offset_ev or cfg.jitter_gain or cfg.jitter_fwhm_ev)


def _jitter(x: torch.Tensor, cfg: TrainConfig, g: torch.Generator) -> torch.Tensor:
    off, gain, fw = sample_distortion(len(x), cfg.jitter_offset_ev, cfg.jitter_gain,
                                      cfg.jitter_fwhm_ev, cfg.jitter_frac, generator=g,
                                      device=x.device)  # fmt: skip
    return distort(x, off, gain, fw)


def _fixed_validation(x, y, cfg: TrainConfig, dev: torch.device, jitter: bool = False):
    """Validation batch with fixed scale factors and fixed Poisson noise (and, with
    ``jitter``, fixed detector variation)."""
    n = min(len(x), cfg.val_max)
    idx = np.sort(np.random.default_rng(cfg.seed).permutation(len(x))[:n])
    xs = torch.from_numpy(x[idx]).to(dev)
    ys = torch.from_numpy(y[idx]).to(dev)
    g = torch.Generator(device=dev).manual_seed(cfg.seed + 1)
    s = sample_scale(n, *cfg.scale_range, dist=cfg.scale_dist, generator=g, device=dev)
    if jitter:
        xs = _jitter(xs, cfg, g)
    xn, yn = scale_and_noise(xs, ys[:, :-1], s, base=ys[:, -1], generator=g)
    return xn, yn, s


@torch.no_grad()
def _val_loss(model, val, batch: int = 4096) -> float:
    model.eval()
    xn, yn, s = val
    total = 0.0
    for a in range(0, len(xn), batch):
        p = model(xn[a : a + batch])
        total += scaled_l1_loss(p, yn[a : a + batch], s[a : a + batch]).item() * len(p)
    model.train()
    return total / max(len(xn), 1)


def train(cfg: TrainConfig, data: dict | None = None) -> Path:
    """Run (or resume) the three phases. ``data`` = ``load_split(...)`` output, or None to
    read ``cfg.data``. Returns the path of the last checkpoint written."""
    dev = pick_device(cfg.device)
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))

    t_load = time.time()
    if data is None:
        data = load_split(cfg.data, LABEL_COLUMNS, cfg.val_frac, cfg.seed)
    x_tr, y_tr = data["train"]
    print(f"data: {len(x_tr)} train, {len(data['val'][0])} val spectra "
          f"({time.time() - t_load:.0f} s); device {dev}", flush=True)  # fmt: skip
    val = _fixed_validation(*data["val"], cfg, dev)
    val_j = _fixed_validation(*data["val"], cfg, dev, jitter=True) if _jitter_on(cfg) else None
    x_tr = torch.from_numpy(x_tr).to(dev)
    y_tr = torch.from_numpy(y_tr).to(dev)

    torch.manual_seed(cfg.seed)
    model = SpectralCNN(n_out=y_tr.shape[1] - 1, n_channels=x_tr.shape[1],
                        extra_relu=cfg.extra_relu).to(dev)  # fmt: skip
    # One Adam over all weights: frozen FC1 has no gradient in phase 1, so Adam skips it.
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    step = 0
    last = out / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optim"])
        step = ck["step"]
        print(f"resumed from {last} at step {step}", flush=True)
    elif cfg.init:
        ck = torch.load(cfg.init, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        print(f"weights from {cfg.init} (step {ck.get('step')})", flush=True)
    loss_fn = LOSSES[cfg.loss]

    bounds = np.cumsum(cfg.phase_steps)
    total = int(bounds[-1])
    end = total if cfg.stop_at_step is None else min(total, cfg.stop_at_step)

    def phase_of(s: int) -> int:
        return 1 + int(np.searchsorted(bounds[:-1], s, side="right"))

    def checkpoint() -> None:
        _save({"model": model.state_dict(), "optim": opt.state_dict(), "step": step,
               "config": asdict(cfg), "output_lines": list(OUTPUT_LINES)}, last)  # fmt: skip

    log_path = out / "log.csv"
    new_log = not log_path.exists()
    log = open(log_path, "a", newline="")
    writer = csv.writer(log)
    if new_log:
        writer.writerow(["step", "phase", "train_loss", "val_loss", "spectra_per_s", "elapsed_s",
                         "val_loss_jitter"])  # fmt: skip

    # Batch sampling: seeded from the step, so a resumed run does not repeat batches.
    g = torch.Generator(device=dev).manual_seed(cfg.seed * 1_000_003 + step)
    phase = None
    run_loss, run_n = torch.zeros((), device=dev), 0
    t0 = t_mark = time.time()
    n_mark = step
    model.train()
    while step < end:
        if phase_of(step) != phase:
            phase = phase_of(step)
            set_phase(model, phase)
            print(f"phase {phase} from step {step}", flush=True)
        idx = torch.randint(0, len(x_tr), (cfg.batch_size,), device=dev, generator=g)
        s = sample_scale(cfg.batch_size, *cfg.scale_range, dist=cfg.scale_dist,
                         generator=g, device=dev)  # fmt: skip
        yb = y_tr[idx]
        xb = _jitter(x_tr[idx], cfg, g) if _jitter_on(cfg) else x_tr[idx]
        xb, tb = scale_and_noise(xb, yb[:, :-1], s, base=yb[:, -1], generator=g)
        loss = loss_fn(model(xb), tb, s)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        step += 1
        run_loss += loss.detach()  # stays on the device: no sync per step
        run_n += 1

        at_phase_end = step in bounds
        timed_out = (cfg.stop_after_minutes is not None
                     and time.time() - t0 > 60 * cfg.stop_after_minutes)  # fmt: skip
        if step % cfg.eval_every == 0 or at_phase_end or step == end or timed_out:
            _sync(dev)
            now = time.time()
            rate = (step - n_mark) * cfg.batch_size / max(now - t_mark, 1e-9)
            vl = _val_loss(model, val)
            vj = _val_loss(model, val_j) if val_j is not None else float("nan")
            tl = run_loss.item() / max(run_n, 1)
            writer.writerow([step, phase, f"{tl:.5g}", f"{vl:.5g}", f"{rate:.0f}",
                             f"{now - t0:.0f}", f"{vj:.5g}"])  # fmt: skip
            log.flush()
            print(f"step {step:7d}  phase {phase}  train {tl:9.4g}  val {vl:9.4g}  "
                  + (f"val(jitter) {vj:9.4g}  " if val_j is not None else "")
                  + f"{rate:8.0f} spectra/s", flush=True)  # fmt: skip
            run_loss, run_n, t_mark, n_mark = torch.zeros((), device=dev), 0, time.time(), step
        if step % cfg.ckpt_every == 0 or at_phase_end or step == end or timed_out:
            checkpoint()
            if at_phase_end:
                _save({"model": model.state_dict(), "step": step, "config": asdict(cfg),
                       "output_lines": list(OUTPUT_LINES)},
                      out / f"phase{phase}.pt")  # fmt: skip
        if timed_out:
            print(f"stopped after {cfg.stop_after_minutes} min at step {step}; "
                  "run again to resume", flush=True)  # fmt: skip
            break
    log.close()
    if step >= total:
        print(f"done: {out / 'phase3.pt'}", flush=True)
    return last


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Train the spectral CNN on synthetic spectra.")
    d = TrainConfig()
    p.add_argument("--data", nargs="+", required=True, help="synthetic HDF5 files")
    p.add_argument("--out", default=d.out)
    p.add_argument("--phase-steps", nargs=3, type=int, default=d.phase_steps)
    p.add_argument("--batch-size", type=int, default=d.batch_size)
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--scale-dist", choices=["loguniform", "uniform"], default=d.scale_dist)
    p.add_argument(
        "--scale-range", nargs=2, type=float, default=d.scale_range, metavar=("LOW", "HIGH")
    )
    p.add_argument("--loss", choices=sorted(LOSSES), default=d.loss)
    p.add_argument("--init", help="checkpoint to start from (fine-tuning)")
    p.add_argument("--jitter-offset-ev", type=float, default=d.jitter_offset_ev)
    p.add_argument("--jitter-gain", type=float, default=d.jitter_gain)
    p.add_argument("--jitter-fwhm-ev", type=float, default=d.jitter_fwhm_ev)
    p.add_argument("--jitter-frac", type=float, default=d.jitter_frac)
    p.add_argument("--val-frac", type=float, default=d.val_frac)
    p.add_argument("--val-max", type=int, default=d.val_max)
    p.add_argument("--eval-every", type=int, default=d.eval_every)
    p.add_argument("--ckpt-every", type=int, default=d.ckpt_every)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--extra-relu", action="store_true")
    p.add_argument("--device", default=d.device)
    p.add_argument("--stop-after-minutes", type=float)
    p.add_argument("--stop-at-step", type=int)
    a = p.parse_args(argv)
    tuples = ("phase_steps", "scale_range")
    cfg = TrainConfig(**{k: (tuple(v) if k in tuples else v) for k, v in vars(a).items()})
    train(cfg)


if __name__ == "__main__":
    main()
