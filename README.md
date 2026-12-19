# maxrf-spectral-cnn

![maxrf-spectral-cnn: CNN elemental maps of a Raphael panel (red Hg-L, green Cu-K, blue Pb-L)](docs/images/banner.png)

Unofficial PyTorch implementation of

> Zdenek Preisler, Rosario Andolina, Andrea Busacca, Claudia Caliri, Costanza Miliani,
> Francesco Paolo Romano.
> *Deep learning for enhanced spectral analysis of MA-XRF datasets of paintings.*
> Science Advances 10(39), eadp6234, 2024. doi:10.1126/sciadv.adp6234.

This project is not affiliated with the authors. As far as we know, no official code has
been published; if it is, prefer it.

**Status: research code.** The whole pipeline runs (training, inference over a scan,
comparison with PyMca, speed). It has been evaluated on the authors' held-out synthetic
spectra and on all nine painting scans of the authors' data. The results below are
ours, not
the paper's, and the training was shorter than in the paper.

## What it does

- The paper's 1D CNN maps each XRF spectrum (1024 bins, 0–30 keV) to the net counts of
  59 emission lines and series (see [Choices](#our-choices-where-the-paper-is-unclear)).
  No biases and no normalization, so the output scales with the input.
- Training only on the authors' public synthetic spectra, with a random scale factor
  and Poisson noise drawn on the fly; three phases (first dense layer frozen, all
  layers, then a Softplus output).
- **Fast elemental maps on the GPU** (CUDA and Apple Silicon MPS): batched inference
  over a whole data cube, streamed from HDF5 while the device computes.
- Comparison with PyMca: with the reference maps stored in the scan files, and with our
  own PyMca fit of a crop.

Data: [Zenodo 12583799](https://zenodo.org/records/12583799) (CC BY 4.0, by the
paper's authors). `Rh231_*` files are synthetic spectra with exact labels; `Eterno*`,
`Vergine*` and `Schiele_1024.h5` are MA-XRF scans of paintings, with the authors'
reference maps.

## Install

```
uv sync
uv run pytest -q
```

The datasets are not included in this repository. Download them from Zenodo into
`data/raw/` (start with `Rh231_gypsum_sr_1024.h5`, 0.13 GB).

## Usage

| Step | Command |
|---|---|
| Inspect a synthetic file | `uv run python scripts/inspect_data.py data/raw/Rh231_gypsum_sr_1024.h5` |
| Train (all phases; resumes from `last.pt`) | `uv run python -m maxrf_spectral_cnn.train --data data/raw/Rh231_*.h5 --out results/step3 --phase-steps 20000 60000 20000` |
| Error per line on held-out synthetic spectra | `uv run python scripts/eval_synthetic.py --ckpt results/step3/phase3.pt --data data/raw/Rh231_*.h5 --out results/step3/eval` |
| Elemental maps of a scan | `uv run python -m maxrf_spectral_cnn.infer --ckpt results/step3/phase3.pt --scan data/raw/Vergine_1024.h5 --out results/step4/Vergine/maps.h5` |
| Compare with the file's reference maps | `uv run python scripts/compare_reference.py --maps results/step4/Vergine/maps.h5 --scan data/raw/Vergine_1024.h5 --out results/step4/Vergine` |
| Cross-talk in the reference maps | `uv run python scripts/crosstalk.py --maps results/step4/Vergine/maps.h5 --scan data/raw/Vergine_1024.h5 --out results/step5/Vergine` |
| Score PyMca configurations on synthetic spectra | `uv run python scripts/pymca_tune.py --all-peaks --data data/raw/Rh231_lead_white_1_1024.h5 --names-from data/raw/Vergine_1024.h5 --ckpt results/step3/phase3.pt --out results/step5/tune` |
| Our own PyMca fit of a crop | `uv run python scripts/pymca_crop.py --scan data/raw/Vergine_1024.h5 --maps results/step4/Vergine/maps.h5 --rows 110 210 --cols 200 300 --out results/step5/Vergine_crop` |
| README figures | `uv run python scripts/make_figures.py --maps results/step4/Vergine/maps.h5 --scan data/raw/Vergine_1024.h5 --bench results/step6/bench.csv --out docs/images` |
| Speed table | `uv run python -m maxrf_spectral_cnn.bench --ckpt results/step3/phase3.pt --scan data/raw/Vergine_1024.h5 --devices cpu cpu-conv1d mps --pymca-rows 110 210 --pymca-cols 200 300 --out results/step6` |

Each script explains its options and metrics with `-h`. Training and whole-scan
inference on a free Google Colab GPU: `notebooks/train_colab.ipynb` and
`notebooks/infer_colab.ipynb` (pack the code with `scripts/make_colab_zip.sh`);
`notebooks/evaluate_scans_colab.ipynb` downloads several scans one after the other and
runs the maps, the comparison and the cross-talk check on each;
`notebooks/finetune_colab.ipynb` runs the low-count fine-tuning of Section 5.

## Results

All numbers come from one model, trained on the five `Rh231_*` files for
20,000 + 60,000 + 20,000 steps of 512 spectra (about 2.7 h on a free Colab T4 GPU).
5% of the synthetic spectra are held out.

### 1. Held-out synthetic spectra (exact labels)

The synthetic spectra are normalized to one second of measurement; the scale factor
multiplies them before the Poisson noise. Median total counts per spectrum: about 1,000
at scale 0.04, 2,600 at 0.1, 26,000 at 1.

| Scale factor | 0.04 | 0.1 | 1 | 10 | 100 |
|---|---|---|---|---|---|
| Relative error, median over lines (lines with ≥ 10 true counts) | 8.1% | 6.6% | 3.7% | 2.5% | 2.1% |

Where a line is absent, the CNN predicts more than 1 count in less than 1% of the
spectra (median over lines).

**Detection limit at low counts.** At scale 0.04 (the counts of the `Vergine` scan),
fraction of spectra where the CNN gives at least half of the true counts:

| True counts | 10–20 | 20–40 | 40–80 | ≥ 80 |
|---|---|---|---|---|
| Hg-L | 9% | 31% | 81% | 99% |
| Au-L | 19% | 46% | 93% | 99% |
| Zn-K | 47% | 82% | 100% | 100% |
| Fe-K | 52% | 87% | 99% | 100% |
| Mn-K | 54% | 85% | 99% | 100% |

Below a few tens of counts the CNN tends to answer 0. This is what an L1 loss does
(it predicts the median, and most lines are absent in most training spectra): it
avoids false positives, and it also misses weak real signals. The limit depends on the
line's share of the whole spectrum, not only on its counts.

### 2. Painting scans against the files' reference maps

All nine scans of the Zenodo record. Sum of the CNN map / sum of the reference map, and
correlation r over all pixels; the last column is the share of pixels where the CNN
gives less than 1 count of Hg-L.

| Scan | Pixels | Pb-L | Cu-K | Fe-K | Ca-K | Zn-K | Hg-L | Hg-L < 1 |
|---|---|---|---|---|---|---|---|---|
| `Vergine` | 407 × 657 | 1.00 / 0.997 | 1.01 / 1.000 | 0.88 / 0.997 | 1.04 / 0.996 | 0.48 / 0.987 | 0.15 / 0.912 | 93% |
| `Vergine_Detail` | 660 × 560 | 0.93 / 0.982 | 0.89 / 1.000 | 0.92 / 0.996 | 0.96 / 0.996 | 0.68 / 0.964 | 0.00 / 0.147 | 99% |
| `EternoA` | 360 × 859 | 0.98 / 0.988 | 0.93 / 0.999 | 0.81 / 0.998 | 1.03 / 0.992 | 0.41 / 0.974 | 0.30 / 0.922 | 65% |
| `EternoB` | 360 × 738 | 0.95 / 0.989 | 0.96 / 1.000 | 0.85 / 0.991 | 0.95 / 0.988 | 0.31 / 0.937 | 0.24 / 0.936 | 82% |
| `EternoC` | 409 × 738 | 0.98 / 0.996 | 1.01 / 1.000 | 0.95 / 0.997 | 1.12 / 0.996 | 0.55 / 0.968 | 0.29 / 0.955 | 87% |
| `EternoD` | 440 × 814 | 0.98 / 0.994 | 1.04 / 1.000 | 0.75 / 0.997 | 1.12 / 0.992 | 0.29 / 0.953 | 0.38 / 0.933 | 70% |
| `EternoVoltoA` | 346 × 1740 | 1.03 / 0.996 | 0.82 / 0.999 | 1.02 / 0.998 | 0.99 / 0.997 | 0.72 / 0.992 | 0.72 / 0.995 | 60% |
| `EternoVoltoB` | 315 × 1740 | 1.03 / 0.991 | 0.96 / 1.000 | 0.96 / 0.996 | 0.98 / 0.996 | 0.57 / 0.982 | 0.52 / 0.985 | 62% |
| `Schiele` | 537 × 829 | 0.96 / 0.993 | 0.27 / 0.922 | 1.00 / 0.999 | 1.07 / 0.998 | 1.05 / 1.000 | 0.42 / 0.969 | 54% |

(`Schiele`: Ca-K is the Ca-Kα column, `Ca-KL`, of its reference.)

![CNN and reference maps of Vergine_1024.h5 for Pb-L, Cu-K, Hg-L and Au-L](docs/images/maps.png)

Strong lines (Pb-L, Cu-K) look the same. For Hg-L and Au-L the reference has a grainy
background over the whole panel, with the shape of the Pb-L map; the CNN map is zero
there and keeps only the vermilion and gilded areas.

- Strong lines agree in every scan (Pb-L within 7%, r ≥ 0.98).
- For weak lines the CNN gives 0 in most pixels, where the reference has a few to a few
  tens of counts. Where the CNN does find Hg-L (vermilion), its map follows the
  reference closely (r 0.91–0.995), except in `Vergine_Detail`, where it finds almost
  none.
- `Vergine_Detail` (about 3,850 counts per pixel, against about 1,200 for `Vergine`
  and 840 for `EternoA`): the CNN gives 7–11% less than the reference for Pb-L, Cu-K
  and Fe-K. This detail scan was measured at a finer step, and its setup may differ
  from the one the training spectra model.
- **Pb-M in the `Vergine_Detail` reference.** The reference Pb-M map is almost empty
  (0.8 counts per pixel on average), while its S-K (34) and Bi-M (57) maps have the
  shape of the CNN's Pb-M map (r 0.91 and 0.72). The fit gave the 2.3–2.4 keV
  intensity to S-K and Bi-M instead of Pb-M: the S-K / Pb-M confusion the paper
  describes.
- **Sn-K in the `Vergine_Detail` reference** is about 35,000 per pixel, ten times the
  total counts of the spectrum; it is not a net peak area, and we leave it out.
- **Cu-K in `Schiele`** (a zinc-rich painting, another reference configuration): the CNN
  gives a quarter of the reference and 0 in 75% of the pixels, where the reference shows
  about 20–27 counts of Cu. We summed the spectra of groups of pixels (enough counts to
  see a weak peak) and fitted the 7.2–9.3 keV region with a linear background and
  Gaussian peaks for Cu-K, Zn-Kα and Ni-Kα (a simple fit, not PyMca):

  | Pixels (by CNN Cu-K, counts) | CNN | Simple fit of the summed spectra | Reference |
  |---|---|---|---|
  | < 1 (3 groups by Zn) | 0 | 0.6 / 1.1 / 2.3 | 20 / 22 / 27 |
  | 5–20 | 12 | 26 | 51 |
  | 20–60 | 37 | 44 | 70 |
  | > 60 | 95 | 88 | 119 |

  The reference is about 20–25 counts higher than the spectra everywhere, so most of
  its weak Cu is not Cu. The CNN, on the other hand, gives about half of the fitted Cu
  at 10–30 counts: the low-count behaviour of Section 1. The 1–2 counts left in the
  "absent" pixels grow with Zn (trace Cu in the zinc white, or the tail of the Zn
  peak).

### 3. Where the weak reference values come from

- **The reference maps are PyMca fits.** Our own PyMca fast linear fit of a 100 × 100
  crop, with a simple configuration built from the file's energy axis, matches the
  reference maps: correlation r ≥ 0.99 for 18 of the 29 common lines, ≥ 0.95 for 26.
- **Much of the weak signal is leakage from strong lines.** In `Vergine`, in the
  pixels where the CNN finds Hg-L, Au-L or Bi-L absent, the reference value follows the
  Pb-L map (about 7 + 0.017 × Pb-L counts, r ≈ 0.7); the Pb-L term gives about 55% of
  it. In the crop, the reference and our PyMca maps of Hg-L and Bi-L show the shape of the Pb-L
  map, and Co-K shows the shape of the Fe-K map. The CNN maps do not.
  The same holds in all nine scans: on the pixels where the CNN finds Hg-L absent,
  the reference Hg-L follows Pb-L more than any other strong line (r 0.29–0.70; it is
  weakest in `Vergine_Detail`, where the weak reference values look more like noise).
- On synthetic spectra with exact labels at the same counts, the same simple PyMca
  configuration gives about twice the true Hg-L counts in a lead-white layer, while the
  CNN is within a few percent.

**Does a better PyMca configuration remove the leakage?** We added, one at a time, a
lead-white matrix, air and detector window, the Rh tube spectrum, pile-up and peak
tails (`pymca.Setup`, scored with `scripts/pymca_tune.py`; the tube voltage, air path
and detector values are our guesses: 50 kV, 1 cm, 12 µm Be, 0.5 mm Si), and also fitted every
element of the synthetic model (with only the reference's elements, As-K under Pb-Lα
is fitted as Pb-L). On held-out synthetic lead-white spectra at about 1,000 counts, mean
prediction where the line is absent (true < 1 count):

| | Hg-L | Au-L | Bi-L | Mn-K | Co-K |
|---|---|---|---|---|---|
| PyMca, simple configuration | 21.8 | 12.5 | 9.6 | 3.0 | 3.8 |
| PyMca, all elements, simple | 9.9 | 10.8 | 11.1 | 3.0 | 3.8 |
| PyMca, all elements, full configuration | 5.2 | 6.7 | 6.8 | 1.6 | 2.3 |
| CNN | 0.04 | 0.02 | 0.04 | 0.13 | 0.16 |

On the `Vergine` crop, the full configuration fits the sum spectrum much better
(χ² 1075 → 163) and halves the Hg-L counts where the CNN finds Hg absent (27 → 12 on
average); Au-L drops by a third (23 → 15) and Bi-L does not drop (21 → 22).

So a careful PyMca configuration reduces the leakage but does not remove it: at these
counts a linear fit still gives a few counts to absent lines, and (we think) the fixed
line ratios of a family cannot follow the varying stratigraphy of a painting. The CNN gives almost
none (Section 1 shows the price: weak real signals below a few tens of counts are lost
too). We do not know the authors' PyMca configuration; `scripts/pymca_crop.py --cfg`
scores any `.cfg` file.

### 4. Speed

`Vergine_1024.h5`, 267,399 spectra. The CNN timings include reading the HDF5 file;
the PyMca timings are on a 10,000-pixel crop and one process, without reading.

| Method | Device | Spectra / s | Whole scan | 1 M spectra |
|---|---|---|---|---|
| CNN | Apple Silicon GPU (MPS) | 30,310 | 9 s | 33 s |
| CNN | NVIDIA T4 (free Colab) | 21,501 | 12 s | 47 s |
| CNN, matrix products (`MatmulCNN`) | Apple Silicon CPU, 8 threads | 7,238 | 37 s | 2 min |
| CNN, PyTorch `Conv1d` | Apple Silicon CPU, 8 threads | 429 | 10 min | 39 min |
| PyMca fast linear fit | CPU, 1 process | 6,399 | 42 s | 3 min |
| PyMca full fit, one pixel at a time | CPU, 1 process | 2.5 | 29.2 h | 109 h |

![Spectra per second of the CNN and of PyMca, log scale](docs/images/speed.png)

On a GPU the CNN is about 10,000 times faster than a full per-pixel fit, and a few
times faster than PyMca's linear batch fit.

On the CPU, PyTorch's `Conv1d` is slow in the macOS build we use (no oneDNN). For
inference on the CPU, `infer.py` therefore computes the same network with matrix
products (`model.MatmulCNN`: each convolution becomes one product of the input patches
with the reshaped kernel, which runs in Apple's Accelerate library). Same weights, same
results (maps within 4 × 10⁻⁶ of the GPU maps), 17 times faster; `--conv1d` switches
back. On other CPUs (e.g. x86 with oneDNN) `Conv1d` may be the faster one; we have not
measured that.

On the T4, the other scans run at about 22,500 spectra per second; the largest,
`EternoVoltoA` (602,040 spectra), takes 27 s.

### 5. Fine-tuning at low counts (our experiment, not in the paper)

The painting scans have about 800–4,000 counts per spectrum, at the low end of the
training range. Starting from the model above, we trained phase 3 for 20,000 more steps
with the scale factor in [0.01, 1] (about 260 to 26,000 counts), once with the paper's
L1 loss (A) and once with a squared error divided by the scale factor (B, which predicts
the mean instead of the median). Options of `train.py`: `--init`, `--scale-range`,
`--loss`.

Held-out synthetic spectra at scale 0.04 (about 1,000 counts):

| | Start | A (L1) | B (squared error) |
|---|---|---|---|
| Hg-L found, 20–40 true counts | 49% | 68% | 69% |
| Co-K found, 20–40 true counts | 83% | 93% | 90% |
| Hg-L absent, prediction > 1 count | 0.7% | 0.3% | 2.2% |
| Co-K absent, prediction > 1 count | 4.0% | 2.8% | 13.0% |
| Relative error, median over lines | 8.0% | 6.7% | 7.5% |
| Same at scale 10 (about 260,000 counts) | 2.4% | 4.3% | – |

("Found": prediction at least half of the true counts. The start model's numbers differ
a little from Section 1: another draw of spectra and noise.)

- More low-count training (A) finds more weak lines **and** gives fewer false
  positives, at the cost of accuracy at high counts, which it no longer sees.
- The squared error (B) finds about as much as A, with several times more false
  positives. The L1 loss is the better choice.
- On the painting scans, A changes little: strong lines are the same, and the weak
  lines grow only a bit (Hg-L sum CNN / reference: 0.15 → 0.18 on `Vergine`,
  0.30 → 0.35 on `EternoA`). The CNN stays far below the reference for weak lines,
  which supports Section 3: most of the weak reference values are leakage, not
  signal the CNN misses.

### Limitations

- The training is shorter than the paper's.
- The reference maps were made with the authors' PyMca configuration, which is not
  published; ours is built from the file and from guessed setup values.
- The detection limit above is measured on synthetic spectra, whose pigment mixtures
  differ from real paintings.

## Our choices where the paper is unclear

- Kernel size 5 for convolutions 2–4 (only the padding, 2, is given).
- Step 5 says "stride 2", but the shapes need stride 1: kernel 5, stride 1, padding 2.
- No activation after convolutions 5 and 6 or between the two dense layers, as in the
  text (an option adds ReLU).
- Phase 1: the first dense layer (6144 → 6144) is frozen at its initial value; phase 2
  trains everything.
- Scale factor in [0.05, 100], log-uniform (the distribution is not stated); labels are
  scaled by the same factor.
- The text says 58 outputs (38 series + 20 single lines), but table S3 lists 21 single
  lines; we use all 59 (`lines.OUTPUT_LINES`). Kα / Kβ are the `KL` / `KM` columns of
  the files.

The code comments use the paper's step numbers (Materials and Methods, steps 1–10).

## Citation

If you use this code, please cite the original paper:

```bibtex
@article{preisler2024deep,
  title   = {Deep learning for enhanced spectral analysis of {MA-XRF} datasets of paintings},
  author  = {Preisler, Zdenek and Andolina, Rosario and Busacca, Andrea and Caliri, Claudia
             and Miliani, Costanza and Romano, Francesco Paolo},
  journal = {Science Advances},
  volume  = {10},
  number  = {39},
  pages   = {eadp6234},
  year    = {2024},
  doi     = {10.1126/sciadv.adp6234}
}
```

## License

Code: MIT. The datasets on Zenodo are CC BY 4.0 by their authors. The paper is CC BY-NC
4.0; this repository does not copy its text or figures.

The images in `docs/images/` are our own figures (MIT). The maps in them are computed
from the authors' scans (Preisler et al., Zenodo 12583799, CC BY 4.0).
