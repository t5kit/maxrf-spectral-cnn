# maxrf-spectral-cnn

Unofficial PyTorch implementation of

> Zdenek Preisler, Rosario Andolina, Andrea Busacca, Claudia Caliri, Costanza Miliani,
> Francesco Paolo Romano.
> *Deep learning for enhanced spectral analysis of MA-XRF datasets of paintings.*
> Science Advances 10(39), eadp6234, 2024. doi:10.1126/sciadv.adp6234.

This project is not affiliated with the authors. As far as we know, no official code has
been published; if it is, prefer it.

**Status: work in progress.** Nothing here is validated yet.

## Goal

- The paper's 1D CNN that maps each XRF spectrum (1024 bins, 0–30 keV) to the net counts
  of 58 emission lines, trained only on synthetic spectra with on-the-fly scaling and
  Poisson noise.
- Training on the authors' public synthetic dataset and evaluation on their public
  MA-XRF scans of paintings by Raphael
  ([Zenodo 12583799](https://zenodo.org/records/12583799), CC BY 4.0).
- **Fast elemental maps on the GPU** (CUDA and Apple Silicon MPS): batched inference over
  whole data cubes with millions of spectra, streamed from HDF5, with timings against
  classical per-pixel fitting.

## Install

```
uv sync
uv run pytest -q
```

The datasets are not included in this repository. Download them from Zenodo into
`data/`.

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
