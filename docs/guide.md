# Guide for conservators and heritage scientists

This guide explains how to get elemental maps of an MA-XRF scan with `maxrf-maps`, how
to read them, and what not to conclude from them. It assumes you know MA-XRF, but not
Python or machine learning.

`maxrf-maps` is an **unofficial** implementation of the method of Preisler et al.
(Sci. Adv. 2024, doi:10.1126/sciadv.adp6234). It is research software, not affiliated
with the authors, and comes without any warranty.

## 1. What it does, in one paragraph

A classical analysis fits every spectrum of the scan with a model of all the peaks
(PyMca, for example) to get the net area of each emission line. `maxrf-maps` does the
same job with a neural network that was trained on simulated spectra: it reads each
spectrum and directly gives the net counts of 59 lines and line families (Pb-L, Cu-K,
Hg-L, ...). It needs no fit configuration, and it is fast (a few thousand spectra per
second on a laptop).

## 2. What it does **not** do

- **No concentrations.** A map gives the net counts of a line: how many photons of that
  line reached the detector. The same amount of pigment gives fewer counts under a
  thick upper layer, and a bright area can be a thin layer at the surface. Use the
  maps as distributions, as you would use the net-area maps of a fit.
- **No layers.** The maps do not say in which layer an element is.
- **No pigment names.** The maps give elements; identifying pigments is your
  interpretation (Hg → vermilion, Cu → azurite or malachite or verdigris, ...).
- **Not a replacement for a careful fit in important cases.** Before you publish a
  result or base a treatment decision on a weak line, check it with a deconvolution
  (PyMca) or with point measurements.

## 3. Which scans it works on

The network has only seen spectra of one kind of instrument. It works on scans that
look like them:

- **X-ray tube with a rhodium (Rh) anode**, spectra up to about 30 keV.
- **Raw counts**: not normalised, not background-subtracted, no negative values.
- **An energy calibration**: stored in the file, or given with `--calib`.
- **Detector resolution** close to the training detector: about 140–145 eV FWHM at
  Fe Kα. A silicon drift detector (SDD) of the usual kind is close to this.
- **Counts**: from about 650 to 2.6 million counts per spectrum. Below about 1,300,
  use `--weights lowcount`.

`maxrf-maps` checks all of this before it computes (Section 6). If your scan does not
fit, it stops and says why, instead of giving wrong maps.

**File formats**: HDF5 (`.h5`, `.hdf5`, `.nxs`), NumPy (`.npy`), Lispix (`.rpl` +
`.raw`, exported for example by Bruker software) and EDF (PyMca; a folder with one
file per row of the map, or one file). The data must be a cube: one spectrum per
pixel.

## 4. Running it

**Without installing anything**: open the
[Colab demo](https://colab.research.google.com/github/t5kit/maxrf-spectral-cnn/blob/main/notebooks/demo_colab.ipynb)
in a web browser (a free Google account is needed) and run the cells from top to
bottom. It first makes the maps of a small sample scan, then of a file you upload.
Files larger than a few hundred MB are easier to use from Google Drive (the notebook
explains how).

**On your own computer** (tested on macOS; Python tools of this kind also run on Windows
and Linux; install [uv](https://docs.astral.sh/uv/) first), in a terminal:

```
git clone https://github.com/t5kit/maxrf-spectral-cnn
cd maxrf-spectral-cnn
uv sync
uv run maxrf-maps PATH/TO/SCAN.h5
```

The maps are written in a folder `SCAN_maps` next to the scan. The first run downloads
the trained network (78 MB).

Useful options:

| Option | When |
|---|---|
| `--calib A B` | the file has no energy axis: E (keV) = A + B × channel, as in PyMca |
| `--check-only` | only check the scan, without computing the maps |
| `--weights lowcount` | fewer than about 1,300 counts per spectrum |
| `--weights robust` | the resolution check says the peaks are wider than the training detector's |
| `--lines Pb-L,Hg-L,Cu-K` | draw only these lines |
| `--rgb Hg-L,Cu-K,Pb-L` | choose the three lines of the colour picture |
| `--cmap viridis` | colour maps instead of grayscale |
| `--compare FOLDER` | put your PyMca maps (TIFF, EDF, CSV or HDF5) side by side with the CNN maps |

## 5. Reading the results

**`report.txt`**: read it first. It lists the checks, the calibration correction that
was applied, and the network used. If it says **RESULTS UNVERIFIED**, the maps were
computed with `--force` although a check failed: do not rely on them.

**`png/`**: one grayscale map per line that is clearly present. Bright = many counts.

- Each map is scaled on its own, from 0 to the value of its brightest 0.5% of pixels
  (those saturate to white). **Do not compare brightness between two maps**: a dim
  Pb-L map can have more counts than a bright Hg-L map. The colour bar gives the
  counts.
- The lines in `png/` are the ones that agreed with PyMca in our tests on real
  paintings: Pb-L, Cu-K, Fe-K, Ca-K, Zn-K, Ti-K, K-K and Hg-L.

**`png_check/`**: Mn-K, Sr-K, Pb-M, Au-L and Co-K. These maps are useful, but the
network tends to give weak values that are too low. Check them against another method
before drawing conclusions.

**`overview.png`** shows all the main maps on one page; **`rgb.png`** shows three lines
as red, green and blue (by default the three strongest lines of `png/`).

**`tiff/`** holds the numbers of all 59 lines (32-bit TIFF, one file per line), for
ImageJ/Fiji or other software; **`summary.csv`** gives per line the mean, median, high
percentiles and the share of pixels above 1 count.

### Things to keep in mind

- **Weak signals can be missed.** Where a line has less than a few tens of counts in a
  pixel, the network tends to answer 0. In exchange, it rarely shows elements that are
  not there. A **black** area means "below what the network can see in that pixel",
  not "certainly absent". Summing pixels (a longer dwell time, or a coarser scan)
  lowers this limit.
- **Fewer false lines than a fit.** A linear fit often gives a few counts of Hg-L,
  Au-L or Bi-L everywhere under strong lead white, with the shape of the Pb-L map. The
  network does not. So, compared with PyMca, the network's Hg-L or Au-L map can look
  much "cleaner"; this is expected (see the README, Section 3).
- **Overlapping lines** (Pb-M with S-K; Mn-Kβ with Fe-Kα; Hg-L and As-K with Pb-L) are
  handled better than by a simple fit, but weak lines under strong neighbours remain
  the hardest case.
- **Stripes and jumps between rows** usually come from the scan itself (a change of
  distance, a pause, a detector issue); they appear in the fit too.
- **Nothing replaces looking at spectra.** If a map surprises you, sum the spectra of
  the area and look at the peaks.

## 6. When it stops or warns

Each check gives `ok`, `WARN` (the maps are computed, read the note) or `STOP` (no
maps unless you use `--force`, which marks them as unverified).

| Check: message (short) | What it means | What to do |
|---|---|---|
| energy axis: the file has no energy axis | the file gives no keV per channel | give `--calib A B` (from your instrument software or PyMca) |
| raw counts: negative values | the spectra were processed (background removed, ...) | export the raw spectra |
| raw counts: the spectra look normalised | very few counts and non-whole values | export raw counts; the maps scale with the input |
| energy range: the spectra end at ... keV | the spectra stop below 30 keV | export the full 0–30 keV range (it stops below 21 keV) |
| calibration: none of the reference peaks found | the calibration is far off | check `--calib` with a known peak (Fe Kα 6.40 keV, Pb Lα 10.55 keV) |
| Rh tube: no Rh-K scatter peak | not a rhodium tube, or the calibration is far off | check the calibration; other anodes are not supported |
| calibration: peak positions ... do not match | off by more than the automatic correction can fix | check `--calib` as above |
| calibration: the gain is not checked | too few reference peaks to check the energy scale | usually fine; check a known peak if in doubt |
| resolution: peak widths ... against the training detector | your detector's resolution differs | peaks wider: try `--weights robust`; much wider or narrower: the network does not fit this detector |
| counts: ... counts per spectrum | below or above the training range | few: `--weights lowcount`, or sum pixels; many: results may be less accurate |
| error: format not supported | the file type is not read | export as HDF5, NumPy, Lispix or EDF |
| error: cannot tell which dataset | the HDF5 file has several 3D datasets | give `--dataset NAME` |

## 7. Crediting

If the maps are used in a report or publication, please cite the original method:
Z. Preisler, R. Andolina, A. Busacca, C. Caliri, C. Miliani, F. P. Romano, *Deep
learning for enhanced spectral analysis of MA-XRF datasets of paintings*, Science
Advances 10(39), eadp6234 (2024), doi:10.1126/sciadv.adp6234. Mention that the maps
were made with this unofficial implementation
(https://github.com/t5kit/maxrf-spectral-cnn), and that its network was trained on the
authors' simulated spectra (Zenodo record 12583799, CC BY 4.0).
