import numpy as np

from cuas.tracker import Tracker


def test_duplicate_tracks_are_merged():
    tk = Tracker()
    R = np.eye(2) * 25.0
    a = tk.update_position((0.0, 0.0), R, 0.0, source="radar:r1")
    tk.tracks[99] = b = type(a)(99, np.array([3.0, -2.0, 0, 0]), np.eye(4) * 100.0, 0.0, 20.0, last_update=0.0)
    b.sources["acoustic"] = 0.0
    tk.prune(0.5)
    assert list(tk.tracks) == [a.id]
    assert set(tk.tracks[a.id].sources) == {"radar:r1", "acoustic"}


def test_far_tracks_are_kept_apart():
    tk = Tracker()
    R = np.eye(2) * 4.0
    tk.update_position((0.0, 0.0), R, 0.0, source="radar:r1")
    tk.update_position((300.0, 0.0), R, 0.0, source="radar:r1")
    tk.prune(0.5)
    assert len(tk.tracks) == 2


def test_report_goes_to_the_likely_track_not_the_vague_one():
    tk = Tracker()
    sharp = tk.update_position((0.0, 0.0), np.eye(2) * 4.0, 0.0, source="radar:r1")
    vague = tk.update_position((60.0, 0.0), np.eye(2) * 4.0, 0.0, source="radar:r1")
    vague.P = np.eye(4) * 2500.0  # a ghost that has coasted: 50 m sigma
    got = tk.update_position((8.0, 0.0), np.eye(2) * 9.0, 0.2, source="acoustic")
    assert got is sharp


def test_stray_plot_far_from_a_coasting_track_starts_its_own():
    tk = Tracker()
    tr = tk.update_position((0.0, 0.0), np.eye(2) * 9.0, 0.0, source="radar:r1")
    tr.P = np.eye(4) * 150.0 ** 2  # coasted a long time: 150 m sigma, a chi-square gate of ~550 m
    got = tk.update_position((200.0, 0.0), np.eye(2) * 9.0, 1.0, source="radar:r1")
    assert got is not tr
