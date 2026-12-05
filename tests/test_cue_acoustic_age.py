import json

from cuas.geo import LocalFrame
from cuas.visual import make_cue, sensor_last_seen


def test_acoustic_counts_as_a_sensor():
    seen = sensor_last_seen({"acoustic": 99.0, "radar:radar-1": 70.0, "visual:post-1": 80.0})
    assert seen == {"radar": 70.0, "visual": 80.0, "acoustic": 99.0}


def test_cue_carries_acoustic_age():
    tr = {"id": 3, "e": 10.0, "n": 20.0, "alt_m": 14.0, "sigma_m": 8.0, "ve": 1.0, "vn": 0.0, "f0": 200.0,
          "confirmed": True, "sources": ["acoustic", "radar:radar-1"],
          "source_times": {"acoustic": 99.6, "radar:radar-1": 70.0}}
    cue = json.loads(make_cue(tr, LocalFrame(36.19, 44.0), t=100.0))
    assert abs(cue["acoustic_age_s"] - 0.4) < 1e-9 and abs(cue["radar_age_s"] - 30.0) < 1e-9
    assert cue["visual_age_s"] is None
