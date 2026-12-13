from astro_discovery.mining.tesscut import normalize_tesscut_size


def test_normalize_tesscut_size_scalar_and_rectangular():
    assert normalize_tesscut_size(85) == 85
    assert normalize_tesscut_size((85, 155)) == (85, 155)
    assert normalize_tesscut_size([85.0, 155.0]) == (85, 155)


def test_normalize_tesscut_size_rejects_bad_shape():
    try:
        normalize_tesscut_size((1, 2, 3))
    except ValueError as exc:
        assert "height, width" in str(exc)
    else:
        raise AssertionError("invalid rectangular size was accepted")
