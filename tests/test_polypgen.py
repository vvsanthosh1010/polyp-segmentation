"""PolypGen sequence -> center table and video/patient grouping."""

from src.data.polypgen import (
    AMBIGUOUS_C2_C5,
    NEGATIVE_SEQUENCE_CENTER,
    POSITIVE_SEQUENCE_CENTER,
    video_group,
)


def test_every_sequence_is_mapped_once() -> None:
    positive = set(POSITIVE_SEQUENCE_CENTER) | set(AMBIGUOUS_C2_C5)
    assert positive == {f"seq{n}" for n in range(1, 24)}
    assert not set(POSITIVE_SEQUENCE_CENTER) & set(AMBIGUOUS_C2_C5)
    assert set(NEGATIVE_SEQUENCE_CENTER) == {f"seq{n}_neg" for n in range(1, 24)}


def test_c4_video_id_overrides_sequence() -> None:
    # C4 video 2 appears in positive seq6, seq10 and negative seq3_neg: one group.
    assert video_group("C4", "2_endocv2021_positive_1086", "seq6") == "C4_v2"
    assert video_group("C4", "2_endocv2021_positive_919", "seq10") == "C4_v2"
    assert video_group("C4", "EndoCV2021_seq3_neg_2_endocv2021_positive_28", "seq3_neg") == "C4_v2"
    assert video_group("C4", "10_endocv2021_positive_1006", None) == "C4_v10"
    assert video_group("C4", "EndoCV2021_seq1_neg_49_endocv2021_negative_9", "seq1_neg") == "C4_v49"


def test_c1_patient_prefix_and_fallbacks() -> None:
    assert video_group("C1", "176OLCV1_100H0050", None) == "C1_p176"
    assert video_group("C1", "100H0050", None) == "C1_single_100H0050"
    assert video_group("C1", "EndoCV2021_seq11_Image_2193961", "seq11") == "C1_seq11"
    assert video_group("C2", "EndoCV2021_001000", None) == "C2_single_EndoCV2021_001000"
    assert video_group("C6", "seq1_C6_0", "seq16") == "C6_seq16"
