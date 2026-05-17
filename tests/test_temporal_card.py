from temporal_card import CardStabilizer, card_class_to_value


def test_card_class_to_value():
    assert card_class_to_value("card_5") == 5
    assert card_class_to_value("card_sorry") == "sorry"
    assert card_class_to_value("card_deck") is None


def test_stabilizer_commits_after_min_frames():
    s = CardStabilizer(min_stable_frames=3, max_blip_frames=1)
    for _ in range(2):
        r = s.update(5)
        assert not r.stable_changed
    r = s.update(5)
    assert r.stable_changed
    assert r.stable_class_id == 5


if __name__ == "__main__":
    test_card_class_to_value()
    test_stabilizer_commits_after_min_frames()
    print("ok")
