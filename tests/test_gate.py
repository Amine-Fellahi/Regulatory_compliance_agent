from generation.config import GenConfig
from generation.gate import check


def test_gate_passes_and_refuses():
    cfg = GenConfig()
    assert check(0.70, "EN", cfg).passed
    assert not check(0.30, "FR", cfg).passed
    assert not check(None, "EN", cfg).passed


def test_floor_is_flagged_uncalibrated():
    assert GenConfig().gate_floor_calibrated is False


def test_per_language_floor():
    cfg = GenConfig()
    cfg.gate_floor = {"EN": 0.5, "FR": 0.6}
    assert check(0.55, "EN", cfg).passed and not check(0.55, "FR", cfg).passed
