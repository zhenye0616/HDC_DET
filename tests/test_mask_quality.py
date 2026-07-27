import numpy as np
import pytest

from hdc_det.mask_quality import QualityConfig, analyze_mask, resolution_bin


def test_empty_mask_has_explicit_unqualified_report():
    report = analyze_mask(np.zeros((7, 11), dtype=np.uint8))

    assert report["image_width"] == 11
    assert report["image_height"] == 7
    assert report["native_bbox"] is None
    assert report["area"] == 0
    assert report["component_count"] == 0
    assert report["largest_component_boundary_pixel_count"] == 0
    assert report["largest_component_boundary_fraction"] == 0.0
    assert report["largest_component_boundary_complexity"] == 0.0
    assert report["largest_component_convex_hull_area"] == 0
    assert report["largest_component_solidity"] == 0.0
    assert report["resolution_bin"] == "empty"
    assert report["qualified"] is False
    assert report["qualification_reasons"] == ["empty"]


def test_native_bbox_components_fill_and_border_touches():
    mask = np.zeros((10, 12), dtype=bool)
    mask[0:4, 2:7] = True  # 20-pixel primary component, touches top.
    mask[8, 11] = True  # one-pixel island, touches right.

    report = analyze_mask(
        mask,
        QualityConfig(
            min_longest_side=5,
            min_largest_component_fraction=0.96,
        ),
    )

    assert report["native_bbox"] == [2, 0, 10, 9]
    assert report["bbox_w"] == 10
    assert report["bbox_h"] == 9
    assert report["area"] == 21
    assert report["component_count"] == 2
    assert report["largest_component_area"] == 20
    assert report["largest_component_fraction"] == pytest.approx(20 / 21)
    assert report["fill_ratio"] == pytest.approx(21 / 90)
    assert report["border_touches"] == {
        "top": True,
        "right": True,
        "bottom": False,
        "left": False,
    }
    assert report["border_touch_count"] == 2
    assert report["qualified"] is False
    assert report["qualification_reasons"] == ["fragmented"]


def test_diagonal_pixels_are_one_component_and_thresholds_are_configurable():
    mask = np.eye(16, dtype=bool)

    qualified = analyze_mask(
        mask,
        QualityConfig(
            min_longest_side=16,
            min_largest_component_fraction=1.0,
            max_component_count=1,
        ),
    )
    too_small = analyze_mask(mask, min_longest_side=17)

    assert qualified["component_count"] == 1
    assert qualified["qualified"] is True
    assert qualified["resolution_bin"] == "small_16_31"
    assert too_small["qualified"] is False
    assert "below_min_longest_side" in too_small["qualification_reasons"]


def test_shape_information_metrics_are_descriptive_and_do_not_change_gate():
    compact = np.zeros((16, 16), dtype=bool)
    compact[3:13, 3:13] = True

    concave = compact.copy()
    concave[3:8, 8:13] = False

    compact_report = analyze_mask(compact, min_longest_side=10)
    concave_report = analyze_mask(concave, min_longest_side=10)

    assert compact_report["largest_component_boundary_pixel_count"] == 36
    assert compact_report["largest_component_boundary_fraction"] == pytest.approx(
        0.36
    )
    assert compact_report["largest_component_boundary_complexity"] == pytest.approx(
        3.6
    )
    assert compact_report["largest_component_convex_hull_area"] == 100
    assert compact_report["largest_component_solidity"] == 1.0

    assert concave_report["largest_component_solidity"] < 1.0
    assert (
        concave_report["largest_component_boundary_complexity"]
        > compact_report["largest_component_boundary_complexity"]
    )
    # Shape diagnostics are not production qualification thresholds.
    assert compact_report["qualified"] is True
    assert concave_report["qualified"] is True


def test_shape_information_uses_largest_component_not_segmentation_island():
    primary = np.zeros((20, 20), dtype=bool)
    primary[4:14, 5:15] = True
    with_island = primary.copy()
    with_island[19, 19] = True

    primary_report = analyze_mask(primary)
    island_report = analyze_mask(with_island)

    for field in (
        "largest_component_boundary_pixel_count",
        "largest_component_boundary_fraction",
        "largest_component_boundary_complexity",
        "largest_component_convex_hull_area",
        "largest_component_solidity",
    ):
        assert island_report[field] == pytest.approx(primary_report[field])


@pytest.mark.parametrize(
    ("side", "expected"),
    [
        (0, "empty"),
        (1, "tiny_lt16"),
        (15, "tiny_lt16"),
        (16, "small_16_31"),
        (31, "small_16_31"),
        (32, "medium_32_63"),
        (63, "medium_32_63"),
        (64, "large_ge64"),
    ],
)
def test_resolution_bins(side, expected):
    assert resolution_bin(side) == expected


def test_quality_config_rejects_invalid_thresholds():
    with pytest.raises(ValueError):
        QualityConfig(min_longest_side=0)
    with pytest.raises(ValueError):
        QualityConfig(min_largest_component_fraction=1.1)
    with pytest.raises(ValueError):
        QualityConfig(max_component_count=0)
