"""Trained weights: the released files, download with a checksum, local cache.

Two models are released (GitHub Releases of this repository):

- ``base``: the model of the README (three training phases on the synthetic spectra of
  the Zenodo record, scale factor 0.05-100, i.e. about 1,300 to 2.6 million counts per
  spectrum).
- ``lowcount``: ``base`` fine-tuned on scale factors 0.01-1 (about 260-26,000 counts per
  spectrum): finds more weak lines in low-count scans, less accurate above ~26,000 counts.
- ``robust``: ``base`` fine-tuned on spectra with a shifted or stretched energy axis
  (offset ±25 eV, gain ±0.4%) and wider peaks (FWHM +0-40 eV): for detectors whose
  resolution differs a little from the training one; slightly less exact on clean data.

A release file holds the weights (float16 for the large layer, see ``export``), the output
line names and the count range; training checkpoints of ``train.py`` can be used as well.
The weights are trained on data under CC BY 4.0 (Preisler et al., Zenodo 12583799) and are
released under CC BY 4.0 with that attribution.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import torch

#: Counts per spectrum at scale factor 1 (mean of the synthetic training spectra).
COUNTS_AT_SCALE_1 = 26_000
FORMAT = "maxrf-spectral-cnn-weights/1"
RELEASE_URL = "https://github.com/t5kit/maxrf-spectral-cnn/releases/download/weights-v1"
ATTRIBUTION = (
    "Trained on synthetic spectra by Z. Preisler, R. Andolina, A. Busacca, C. Caliri, "
    "C. Miliani, F. P. Romano (Zenodo record 12583799, CC BY 4.0), for the unofficial "
    "implementation https://github.com/t5kit/maxrf-spectral-cnn of their Sci. Adv. 2024 "
    "paper (doi:10.1126/sciadv.adp6234). Not affiliated with the authors."
)


@dataclass(frozen=True)
class Release:
    name: str
    file: str
    sha256: str
    description: str

    @property
    def url(self) -> str:
        return f"{RELEASE_URL}/{self.file}"


RELEASES: dict[str, Release] = {
    "base": Release(
        "base",
        "maxrf-cnn-base-v1.pt",
        "e1d69149c58d8c5b0d9ec36af8149103238c11ee469de57538ecd34d883680da",
        "default model; about 1,300 to 2.6 million counts per spectrum",
    ),
    "lowcount": Release(
        "lowcount",
        "maxrf-cnn-lowcount-v1.pt",
        "7f2e8c515ee80e97f7a3044b4fa8377a0ffa08ed37f509e990a52b2ac8d38c09",
        "fine-tuned for low counts; about 260 to 26,000 counts per spectrum",
    ),
    "robust": Release(
        "robust",
        "maxrf-cnn-robust-v1.pt",
        "d039171ab463518e2c250111d45480e27c3d0a32f86a40f661a98662de341ae1",
        "fine-tuned for small calibration and resolution differences (peaks up to 40 eV wider)",
    ),
}


def cache_dir() -> Path:
    env = os.environ.get("MAXRF_CNN_CACHE")
    if env:
        return Path(env)
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "maxrf-spectral-cnn"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve(spec: str) -> Path:
    """A weights file: a path, or the name of a release (downloaded once, then cached)."""
    if spec not in RELEASES:
        path = Path(spec).expanduser()
        if not path.exists():
            raise FileNotFoundError(
                f"weights {spec!r}: not a file and not a release name ({', '.join(RELEASES)})"
            )
        return path
    rel = RELEASES[spec]
    path = cache_dir() / rel.file
    if path.exists() and (not rel.sha256 or sha256(path) == rel.sha256):
        return path
    try:
        download(rel.url, path, rel.sha256)
    except OSError as e:  # includes HTTP errors and no network
        raise OSError(
            f"could not download the weights {spec!r} from {rel.url} ({e}). Download the "
            f"file by hand and pass its path with --weights, or put it in {cache_dir()}"
        ) from e
    return path


def download(url: str, path: Path, expected_sha256: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {url}", file=sys.stderr, flush=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, suffix=".part") as tmp:
        try:
            with urllib.request.urlopen(url) as r:
                size = int(r.headers.get("Content-Length") or 0)
                done = 0
                while chunk := r.read(1 << 20):
                    tmp.write(chunk)
                    done += len(chunk)
                    if size:
                        print(f"\r  {done / size:6.1%} of {size / 1e6:.0f} MB", end="",
                              file=sys.stderr, flush=True)  # fmt: skip
            print(file=sys.stderr)
            tmp.close()
            got = sha256(Path(tmp.name))
            if expected_sha256 and got != expected_sha256:
                raise OSError(f"checksum mismatch for {url}: got {got}")
            shutil.move(tmp.name, path)
        finally:
            if os.path.exists(tmp.name):
                os.unlink(tmp.name)


def count_range(ck: dict) -> tuple[float, float]:
    """Counts per spectrum covered by training (release file or training checkpoint)."""
    if "count_range" in ck:
        lo, hi = ck["count_range"]
        return float(lo), float(hi)
    lo, hi = ck["config"].get("scale_range", (0.05, 100.0))
    return lo * COUNTS_AT_SCALE_1, hi * COUNTS_AT_SCALE_1


#: Detector-jitter settings of train.py, kept in the release file when used.
JITTER_KEYS = ("jitter_offset_ev", "jitter_gain", "jitter_fwhm_ev", "jitter_frac")


def export(ckpt: dict, name: str, half: bool = True) -> dict:
    """Release file from a training checkpoint: no optimizer, no paths, float16 FC 1.

    Only the large dense layer (FC 1, 98% of the weights) is stored in float16; it is
    turned back into float32 when loaded.
    """
    cfg = ckpt["config"]
    state = {k: v.detach().cpu().clone() for k, v in ckpt["model"].items()}
    if half:
        state["fc1.weight"] = state["fc1.weight"].half()
    return {
        "format": FORMAT,
        "name": name,
        "model": state,
        "output_lines": list(ckpt["output_lines"]),
        "extra_relu": bool(cfg["extra_relu"]),
        "softplus": bool(ckpt["step"] > sum(cfg["phase_steps"][:2])),
        "count_range": count_range(ckpt),
        "training": {
            "steps": int(ckpt["step"]),
            "phase_steps": list(cfg["phase_steps"]),
            "scale_range": list(cfg.get("scale_range", (0.05, 100.0))),
            "scale_dist": cfg.get("scale_dist", "loguniform"),
            "loss": cfg.get("loss", "l1"),
            "batch_size": cfg["batch_size"],
            "lr": cfg["lr"],
            "data": [Path(p).name for p in cfg["data"]],
            **{k: cfg[k] for k in JITTER_KEYS if cfg.get(k)},
        },
        "license": "CC BY 4.0",
        "attribution": ATTRIBUTION,
    }


def load_file(path: str | Path, device: torch.device | str = "cpu") -> dict:
    """A release file or a training checkpoint, as a dict with float32 weights."""
    path = Path(path)
    try:  # release files hold only tensors, numbers and strings
        ck = torch.load(path, map_location=device, weights_only=True)
    except Exception:
        if cache_dir() in path.resolve().parents:
            raise  # never unpickle arbitrary objects from a downloaded file
        ck = torch.load(path, map_location=device, weights_only=False)  # own checkpoint
    if ck.get("format") == FORMAT:
        ck["model"] = {k: v.float() for k, v in ck["model"].items()}
    return ck
