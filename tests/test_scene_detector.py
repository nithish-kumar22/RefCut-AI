"""Tests for scene detection."""
import pytest
import numpy as np
from unittest.mock import patch, MagicMock

from refcut.analyzer.scene_detector import compute_rhythm_metrics


def test_compute_rhythm_metrics_empty():
    result = compute_rhythm_metrics([])
    assert result["avg_cut_duration"] == 0.0
    assert result["bpm_equivalent"] == 0.0


def test_compute_rhythm_metrics_basic():
    scenes = [
        {"duration_seconds": 2.0},
        {"duration_seconds": 3.0},
        {"duration_seconds": 1.0},
    ]
    result = compute_rhythm_metrics(scenes)
    assert result["avg_cut_duration"] == pytest.approx(2.0)
    assert result["min_cut_duration"] == pytest.approx(1.0)
    assert result["max_cut_duration"] == pytest.approx(3.0)
    assert result["bpm_equivalent"] == pytest.approx(30.0)
    assert result["scene_count"] == 3


def test_compute_rhythm_metrics_single_scene():
    scenes = [{"duration_seconds": 5.0}]
    result = compute_rhythm_metrics(scenes)
    assert result["avg_cut_duration"] == pytest.approx(5.0)
    assert result["bpm_equivalent"] == pytest.approx(12.0)
