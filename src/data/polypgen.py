"""PolypGen layout knowledge: which center each sequence comes from, and
which frames share a video/patient (for leakage-free splits).

The dataset itself does not record the center of a sequence, and neither the
paper (Ali et al., Sci. Data 2023) nor the authors' GitHub code lists it. The
mapping below was reconstructed from three kinds of
evidence, recorded per sequence:

- counts: the paper gives positive frames per center (C1 484, C2 1166, C3 457,
  C4 677, C5 458, C6 520). Minus the single frames in data_C1..C6 (256, 301,
  457, 227, 208, 88) that leaves sequence frames C1 228, C2 865, C3 0, C4 450,
  C5 250, C6 432, and the sequences below sum exactly to these;
- names: `<video>_endocv2021_positive_<frame>` is the C4 naming (same as the
  C4 single frames), `seqN_C6_*` and `EndoCV2021_C5_*` name their center;
- appearance: resolution and the burned-in on-screen display (French text for
  C1, the Paris center).

seq5, seq12 and seq13 (250 frames each) are ambiguous: the counts prove that
exactly one of them is C5 and the other two are C2, but nothing identifies
which. They are listed in AMBIGUOUS_C2_C5 and must be handled by an explicit
split rule (src/data/splits.py), never silently assigned.
"""

from __future__ import annotations

import re

# Positive sequences (sequenceData/positive/seqN) -> (center, evidence)
POSITIVE_SEQUENCE_CENTER: dict[str, tuple[str, str]] = {
    **{f"seq{n}": ("C4", "names: <video>_endocv2021_positive_*; 9 seqs sum to C4's 450")
       for n in (1, 2, 3, 4, 6, 7, 8, 9, 10)},
    "seq11": ("C1", "only seq of 228 frames (C1 needs 228); French on-screen text"),
    "seq14": ("C2", "1440x1064 (C2 single-frame size); counts"),
    "seq15": ("C2", "1704x1072 (C2 single-frame size); counts"),
    **{f"seq{n}": ("C6", "names seqK_C6_*; 8 seqs sum to C6's 432") for n in range(16, 24)},
}
AMBIGUOUS_C2_C5: tuple[str, ...] = ("seq5", "seq12", "seq13")

# Negative sequences (sequenceData/negativeOnly/seqN_neg): images only, no masks.
NEGATIVE_SEQUENCE_CENTER: dict[str, tuple[str, str]] = {
    **{f"seq{n}_neg": ("C4", "names contain <video>_endocv2021_*") for n in (1, 2, 3, 8, 9, 10)},
    **{f"seq{n}_neg": ("C1", "720x576, French on-screen text (like seq11)") for n in (4, 5, 6, 7)},
    **{f"seq{n}_neg": ("C5", "names EndoCV2021_C5_seq*") for n in (11, 12, 13)},
    **{f"seq{n}_neg": ("unknown", "no center clue in names; 1920x1080") for n in range(14, 24)},
}

# Expected totals from the paper, used as checks.
PAPER_POSITIVE_PER_CENTER = {"C1": 484, "C2": 1166, "C3": 457, "C4": 677, "C5": 458, "C6": 520}
PAPER_SINGLE_TOTAL = 1537
PAPER_SEQUENCE_POSITIVE_TOTAL = 2225
PAPER_NEGATIVE_TOTAL = 4275

_C4_VIDEO = re.compile(r"(?:^|_)(\d+)_endocv2021_(?:positive|negative)_\d+$")
_C1_PATIENT = re.compile(r"^(\d+)OLCV1_")


def video_group(center: str, stem: str, sequence: str | None) -> str:
    """Return the group ID that must stay on one side of every split.

    - Frames of a sequence share the sequence's group, except that C4 names
      carry a video ID, which is used instead: C4 video 2 appears in positive
      seq6, seq10 and negative seq3_neg, so all three must move together.
    - C4 single frames: their video ID (`10_endocv2021_positive_1006` -> C4_v10).
    - C1 single frames: the numeric prefix (`176OLCV1_100H0050` -> C1_p176),
      most likely a patient/procedure number.
    - Everything else: no grouping info, so each single frame is its own group.
    """
    if center == "C4":
        m = _C4_VIDEO.search(stem)
        if m:
            return f"C4_v{m.group(1)}"
    if sequence is not None:
        return f"{center}_{sequence}"
    if center == "C1":
        m = _C1_PATIENT.match(stem)
        if m:
            return f"C1_p{m.group(1)}"
    return f"{center}_single_{stem}"
