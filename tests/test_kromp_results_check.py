from xml.etree import ElementTree

import numpy as np
import pytest

from nuclei.check_kromp_results import (check_transitions, direct_merge_counts, direct_reference_counts,
                                       recompute, verify_direct_ownership, verify_foreground_partition)


def test_direct_pixel_counting_checks_each_half_and_excludes_border_and_diagonal_neighbors():
    mask = np.zeros((8, 9), dtype=np.int32)
    mask[2:4, 2:4] = 7
    mask[2:4, 4:6] = 12
    mask[4, 6] = 31  # touches 12 diagonally
    mask[0:2, 2] = 5  # touches 7 and the frame
    pred = np.zeros_like(mask)
    pred[2, 2:6] = 91  # exactly half of 7 and 12
    assert direct_merge_counts(mask, pred) == (1, 1)
    pred[2, 5] = 0
    assert direct_merge_counts(mask, pred) == (1, 0)


def test_independent_reference_geometry_counts_neighbors_of_an_excluded_border_object():
    mask = np.zeros((8, 8), dtype=np.int32)
    mask[0:2, 3] = 4
    mask[2:4, 3] = 9  # Only touches the border object so it contributes to neither pair nor isolated.
    mask[4, 4] = 17  # Diagonal contact with 9.
    assert direct_reference_counts(mask) == {"pairs": 0, "n_true": 3, "visible": 2, "isolated": 1}


def test_decoded_instances_can_refine_one_source_label_without_merging_others_or_changing_support():
    native = np.array([[0, 7, 7, 3, 3]], dtype=np.uint16)
    decoded = np.array([[0, 7, 9, 3, 3]], dtype=np.int32)
    source_objects = {(7, 7): 1, (7, 9): 1, (3, 3): 2}
    assert verify_foreground_partition(native, decoded, "field", source_objects) == (2, 3)
    with pytest.raises(ValueError, match="Source-object assignments"):
        verify_foreground_partition(native, native, "field", source_objects)
    decoded[0, 2] = 3
    with pytest.raises(ValueError, match="spans multiple"):
        verify_foreground_partition(native, decoded, "field")
    decoded[0, 2] = 0
    with pytest.raises(ValueError, match="foreground changed"):
        verify_foreground_partition(native, decoded, "field")


def test_transition_marginals_can_detect_swapped_recovery_states(tmp_path):
    panel = {
        ("C", 1, "x"): dict(pairs=1, merged=1, separated=0, one_matched=1, neither_matched=0),
        ("M", 1, "x"): dict(pairs=1, merged=0, separated=1, one_matched=0, neither_matched=0),
    }
    table = tmp_path / "transitions.csv"
    header = "C_merged,M_merged,C_matches,M_matches,observations\n"
    table.write_text(header + "True,False,1,2,1\n")
    assert check_transitions(table, panel) == 1
    table.write_text(header + "True,False,2,1,1\n")
    with pytest.raises(ValueError, match="reference matches"):
        check_transitions(table, panel)


def test_direct_svg_replay_handles_overpainting_and_rejects_swapped_pixel_identities():
    layer = ElementTree.fromstring('<g><polygon points="0,0 3,0 3,1 0,1"/>'
                                   '<polygon points="2,0 4,0 4,1 2,1"/></g>')
    native = np.full((2, 5), 7, dtype=np.uint16)
    decoded = np.array([[7, 7, 8, 8, 8], [7, 7, 8, 8, 8]], dtype=np.uint16)
    rows = [dict(source_element=n, native_id=7, decoded_id=k, status="matched") for n, k in [(1, 7), (2, 8)]]
    assert verify_direct_ownership(native, decoded, layer, rows, "test") == 10
    decoded[0, 0], decoded[0, 4] = 8, 7  # Preserve both object sizes while corrupting their pixel assignments.
    with pytest.raises(ValueError, match="Directly owned pixels"):
        verify_direct_ownership(native, decoded, layer, rows, "test")


def test_group_field_and_pair_weighting_have_distinct_denominators():
    panel = {}
    for rep in (1, 2, 3):
        for field, (group, pairs, merged) in enumerate([("g1", 10, 1), ("g1", 1, 1), ("g2", 5, 0), ("g3", 0, 0)]):
            panel["M", rep, field] = dict(group=group, pairs=pairs, merged=merged)
    groups, fieldwise, pooled = recompute(panel, "merge_rate", "M")
    assert groups == {"g1": 0.55, "g2": 0.0}
    assert fieldwise == pytest.approx(1.1 / 3)
    assert pooled == pytest.approx(2 / 16)
