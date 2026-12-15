from maxrf_spectral_cnn.lines import LINES_S3, OUTPUT_LINES, SERIES_S2, display_name


def test_counts_and_unique():
    assert len(SERIES_S2) == 38
    assert len(LINES_S3) == 21
    assert len(set(OUTPUT_LINES)) == len(OUTPUT_LINES) == 59


def test_display_name():
    assert display_name("Fe-KL") == "Fe-Kα"
    assert display_name("Fe-KM") == "Fe-Kβ"
    assert display_name("Pb-L3") == "Pb-L3"
