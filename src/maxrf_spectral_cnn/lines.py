"""Output lines of the network, as label column names of the Zenodo files.

The paper (Supplementary Materials) lists the inferred lines in two tables:

- table S2: 38 XRF series (e.g. ``Pb-L`` = sum of Pb-L1, Pb-L2, Pb-L3)
- table S3: single lines. Kα and Kβ are the ``KL`` and ``KM`` columns of the files
  (XMI-MSIM names: K shell to L / M shell transitions).

The main text says "58 = 38 + 20", but table S3 lists 21 lines. We keep all 21 (59 outputs)
by default; see CLAUDE.md, section 2.
"""

from __future__ import annotations

#: Table S2, in the order of the table.
SERIES_S2: tuple[str, ...] = (
    "Pb-L", "Hg-L", "Pb-M", "S-K", "Mn-K", "Fe-K",
    "Co-K", "Cu-K", "Zn-K", "Sr-K", "Au-L", "Al-K",
    "Si-K", "P-K", "Ar-K", "Cl-K", "K-K", "Ca-K",
    "Ti-K", "V-K", "Cr-K", "As-K", "As-L", "Se-K",
    "Se-L", "Br-K", "Br-L", "Cd-K", "Cd-L", "Sn-K",
    "Sn-L", "Sb-K", "Sb-L", "Ba-L", "Au-M", "Hg-M",
    "Bi-L", "Bi-M",
)  # fmt: skip

#: Table S3, in the order of the table (Kα → KL, Kβ → KM).
LINES_S3: tuple[str, ...] = (
    "Pb-L1", "Pb-L2", "Pb-L3",
    "Hg-L1", "Hg-L2", "Hg-L3",
    "Sn-L1", "Sn-L2", "Sn-L3",
    "S-KL", "S-KM",
    "K-KL", "K-KM",
    "Ca-KL", "Ca-KM",
    "Mn-KL", "Mn-KM",
    "Fe-KL", "Fe-KM",
    "Cu-KL", "Cu-KM",
)  # fmt: skip

#: Default network outputs: table S2 then table S3.
OUTPUT_LINES: tuple[str, ...] = SERIES_S2 + LINES_S3


def display_name(column: str) -> str:
    """Name for plots: ``Fe-KL`` → ``Fe-Kα``, ``Fe-KM`` → ``Fe-Kβ``; others unchanged."""
    el, _, line = column.partition("-")
    greek = {"KL": "Kα", "KM": "Kβ"}
    return f"{el}-{greek.get(line, line)}"


#: Lines whose maps we have checked on the nine painting scans of the Zenodo record
#: (README, section 2): the distribution agrees with the deconvolution (r >= 0.9 where the
#: element is present). Totals can differ (Zn-K: 0.3-1.0 of the reference).
RELIABLE: tuple[str, ...] = ("Pb-L", "Cu-K", "Fe-K", "Ca-K", "Zn-K", "Ti-K", "K-K", "Hg-L")

#: Lines that agree less well (weak lines come out too low, overlaps): maps are written
#: but marked "check".
CHECK: tuple[str, ...] = ("Mn-K", "Sr-K", "Pb-M", "Au-L", "Co-K")


def tier(column: str) -> str:
    """Tier of a line: reliable, check, or unverified (numbers only, no map by default)."""
    if column in RELIABLE:
        return "reliable"
    if column in CHECK:
        return "check"
    return "unverified"
