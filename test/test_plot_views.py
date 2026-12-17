import numpy as np
import pytest

from capture.tools.plot_views import Ring, elevation_deg


def test_elevation_of_a_ring_is_taken_per_view():
    a = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    el = np.radians(60.0)
    positions = 400 * np.c_[np.cos(el) * np.cos(a), np.cos(el) * np.sin(a), np.full_like(a, np.sin(el))]
    assert elevation_deg(Ring(positions, np.zeros_like(positions))) == pytest.approx(60.0)
