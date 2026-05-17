from temporal_pawn import ColorPawnStabilizer, CombinedPawnStabilizer


def _cls(color: str, row: int, col: int) -> str:
    if color == "green" and row == 1:
        return "START"
    return "PERIMETER"


def test_color_stabilizer_commits_cell():
    s = ColorPawnStabilizer(min_stable_frames=3, max_blip_frames=1)
    changed = False
    for _ in range(2):
        changed = s.update([(1, 3)]) or changed
    changed = s.update([(1, 3)]) or changed
    assert changed
    assert s.committed_cells()[0] == (1, 3)


def test_combined_snapshot():
    c = CombinedPawnStabilizer()
    for _ in range(10):
        c.update({"green": [(1, 3)], "red": [], "yellow": [], "blue": []})
    layout = c.snapshot_layout(_cls)
    assert any(x["color"] == "green" for x in layout)


if __name__ == "__main__":
    test_color_stabilizer_commits_cell()
    test_combined_snapshot()
    print("ok")
