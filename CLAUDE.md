# maxrf-spectral-cnn

**Unofficial** implementation of "Deep learning for enhanced spectral analysis of MA-XRF
datasets of paintings" (Zdenek Preisler, Rosario Andolina, Andrea Busacca, Claudia Caliri,
Costanza Miliani, Francesco Paolo Romano / Science Advances 2024, doi:10.1126/sciadv.adp6234).
Not affiliated with the authors.

This file is part of the public GitHub repository. Do not add anything here (or in any
committed file) that should not be public:
- personal information: names, email addresses, local paths, machine details beyond what
  the README already states
- secrets: API keys, tokens, passwords
- private plans or correspondence (e.g. emails with the paper's authors)
- raw evaluation outputs and downloaded datasets (`results/`, `data/` are git-ignored)
- third-party content that cannot be redistributed

Put private notes in `notes/`, which is git-ignored. At the start of a session, read the
files in `notes/` if the directory exists.

## 1. Paper summary
- Task: MA-XRF scans a painting and records one XRF spectrum per pixel (a data cube with
  up to millions of spectra). The classical analysis fits each spectrum with a
  deconvolution model (PyMca) to get the net counts of each emission line, which gives
  the elemental maps. The paper replaces the fit by a 1D CNN that predicts the net
  counts directly.
- Training data: synthetic only. More than 500,000 spectra simulated with XMI-MSIM
  (Monte Carlo, open source) for the authors' setup (Rh anode, polycapillary). Five-layer
  painting model: gypsum support, lead-white preparation (60 μm, linseed oil binder),
  pictorial layer (pigments from a list of 57, count drawn from a Poisson distribution
  with mean 2, pigment/binder volume 1:1, thickness uniform 1–120 μm), varnish, air.
  A second set without the lead-white layer
- Input: spectrum from 0 to 30 keV, resampled from 2048 to 1024 bins
- Output: net counts for 58 XRF series/lines (38 series in table S2, 20 single lines in
  table S3, says the text; table S3 actually lists 21)
- Network (Materials and Methods, steps 1–10):
  1. Multiply the spectrum by a scale factor and add Poisson noise
  2. Conv1d 24, kernel 5, padding 2 → 24×1024; max-pool 2 + ReLU → 24×512
  3. Conv1d 48, padding 2 → 48×512; ReLU + max-pool 2 → 48×256
  4. Conv1d 96, padding 2 → 96×256; ReLU + max-pool 2 → 96×128
  5. Conv1d 192 → 192×128
  6. Conv1d 192, kernel 4, stride 4 (replaces pooling and ReLU) → 192×32
  7. Flatten → 6144; FC 6144 → 6144 (not trained in the first phase)
  8. FC 6144 → 58
  - No normalization, no batch norm, no dropout, **no biases in any layer** (counts must
    scale with the input)
- Training: L1 loss divided by the scale factor of each spectrum; Adam, lr 1e-4, batch
  512. The scale factor is drawn per spectrum in [0.05, 100]; Poisson noise is applied
  on the fly, so no spectrum is seen twice. Two phases (conv blocks first, then the dense
  block). Then a Softplus layer is appended and the network is trained again (removes
  negative counts)
- Evaluation: two panels by Raphael (God the Father, Virgin Mary), whole-panel scans at
  1 mm (1.1 M and 210 k pixels) and detail scans at 250 μm and 50 μm (1.2 M and 340 k
  pixels). Reference: PyMca deconvolution. The CNN matches PyMca on strong lines and
  avoids false positives on weak or overlapping lines (Au-L, Hg-L with Pb, Mn-Kβ/Fe-Kα,
  S-K/Pb-M). A synthetic lead white + vermilion set (Fig. 8) gives exact ground truth
- Data: Zenodo record 12583799 (CC BY 4.0, 35 GB, HDF5, 1024 bins). Files `Rh231_*` are
  synthetic (`data` = spectra, `labels` = XMI counts, line names in the metadata);
  `Eterno*` and `Vergine*` are the Raphael scans; `Schiele_1024.h5` is one more scan

## 2. Decisions
- PyTorch; read HDF5 with h5py in chunks (files are 0.1–5 GB, never load a whole cube)
- Gaps and inconsistencies in the paper (our choices, to revisit if the authors answer):
  - Kernel sizes of conv 2–4 are not given; padding 2 suggests kernel 5. Use 5
  - Step 5 says "stride 2" but the output is 192×128 from 96×128, and step 6 needs 128
    to reach 32. Use stride 1, kernel 5, padding 2
  - No activation is stated after conv 5 and conv 6, nor between the two FC layers.
    Follow the text (no activation) by default and keep an option to add ReLU
  - "Partially disabled" training of the dense layers in phase 1: freeze FC1 (6144 →
    6144) at its initial value and train the conv blocks and FC2; unfreeze everything in
    phase 2
  - Distribution of the scale factor in [0.05, 100] is not stated: use log-uniform
    (covers several orders of magnitude, as the text intends); keep uniform as an option
  - Labels are multiplied by the same scale factor as the spectrum
  - The text says 58 outputs (38 + 20) but table S3 lists 21 single lines. Use all 59
    (`lines.OUTPUT_LINES`); Kα / Kβ are the `KL` / `KM` columns of the files
- Validation: held-out synthetic spectra (exact labels) first; on the Raphael scans,
  compare with PyMca fits of a small crop (we run PyMca ourselves if the files do not
  contain reference maps)
- GPU work: batched, streamed inference over whole cubes on CPU / MPS / CUDA, with
  throughput (spectra per second) and time per map, against PyMca per-pixel fitting
- Generating new synthetic spectra with XMI-MSIM is optional (later); start with the
  synthetic files on Zenodo
- License: MIT for code. Do not copy text or figures of the paper (CC BY-NC)

## 3. Working rules
- Ask before committing
- Everything must run for free: CPU/MPS locally; CUDA runs only on free GPU services
- Ask before downloading more than a few GB; start with the smallest files
  (`Rh231_gypsum_sr_1024.h5`, 0.13 GB)
- Keep the paper's step numbers in code comments so the network can be checked against
  the text

## 4. Design
```
src/maxrf_spectral_cnn/
├── data.py       # HDF5 readers (synthetic: spectra + labels; scans: cube), chunked iteration
├── augment.py    # scale factor and on-the-fly Poisson noise
├── model.py      # the 1D CNN (steps 2–10), optional Softplus head
├── train.py      # phase 1 (FC1 frozen), phase 2, Softplus phase; L1 / scale loss
├── infer.py      # batched, streamed inference over a cube → elemental maps
└── bench.py      # throughput on CPU / MPS / CUDA; comparison with PyMca
```

## 5. Plan
| Step | Work | How to check |
|---|---|---|
| 1 | Read the Zenodo files: structure, line names, label scale; small download first | Shapes and names printed; plots of a few spectra |
| 2 | Model, augmentation and loss | Output 59 (see section 2); no biases; doubling the input doubles the output before Softplus |
| 3 | Training (two phases + Softplus) on synthetic data | Held-out synthetic error per line |
| 4 | Streamed inference over a scan; elemental maps | Maps look like the paper's Fig. 3 |
| 5 | Comparison with PyMca on a crop | Per-pixel scatter like Fig. 7 |
| 6 | Speed on CPU / MPS / CUDA vs PyMca | Speed table |
| 7 | README with results | ― |

## 6. Commands
```
uv sync
uv run pytest -q
uv run ruff check .
```
