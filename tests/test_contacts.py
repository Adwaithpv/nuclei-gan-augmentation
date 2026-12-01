import numpy as np

from nuclei.contacts import merge_pair, pick_contact, summarize_contact
from nuclei.transforms import condition


def field_with_touching_objects():
    mask = np.zeros((128, 144), dtype=np.uint64)
    mask[38:58, 35:51] = 8_000_000_000
    mask[38:58, 51:69] = 2
    mask[72:78, 70:79] = 99
    return mask


def test_clean_contact_support_and_intensity_direction():
    m = field_with_touching_objects()
    c = pick_contact(m, "field", crop_size=80)
    assert c.length == 18  # endpoint next to background is excluded on both ends
    assert c.n_eligible == 1
    cropped = m[c.crop]
    assert {c.a, c.b} == {2, 8_000_000_000}
    assert np.all(cropped[c.seam_a | c.flank_a] == c.a)
    assert np.all(cropped[c.seam_b | c.flank_b] == c.b)
    assert not np.any(c.seam & c.flank)
    assert c.remote.any() and np.all(cropped[c.remote] == 99)
    for label in (c.a, c.b):
        assert (cropped == label).sum() == (m == label).sum()
    image = np.zeros(cropped.shape)
    image[c.seam_a] = 0.2
    image[c.seam_b] = 0.4
    image[c.flank_a] = 0.8
    image[c.flank_b] = 1.0
    stats = summarize_contact(image, c)
    np.testing.assert_allclose([stats["seam"], stats["flank"], stats["gap"], stats["remote"]],
                               [0.3, 0.9, 0.6, 0])


def test_merge_preserves_ids_binary_condition_and_outer_boundary():
    mask = field_with_touching_objects()
    c = pick_contact(mask, "field", crop_size=80)
    original = mask[c.crop]
    merged = merge_pair(original, c)
    assert merged.dtype == original.dtype
    assert np.all((merged != original) == (original == c.b))
    np.testing.assert_array_equal(merged, merge_pair(merged, c))
    np.testing.assert_array_equal(condition(original, "binary"), condition(merged, "binary"))
    rich_original, rich_merged = condition(original), condition(merged)
    assert np.all(rich_original[1, c.seam] == 1)
    assert np.all(rich_merged[1, c.seam] == 0)
    np.testing.assert_array_equal(rich_original[:, original == 99], rich_merged[:, original == 99])


def test_diagonal_border_and_single_sided_contacts_ineligible():
    m = np.zeros((96, 96), dtype=np.int32)
    assert pick_contact(m, "empty", 64) is None
    m[16:32, 16:32] = 1
    m[32:50, 32:50] = 2
    assert pick_contact(m, "diagonal", 64) is None
    m[16:32, 32] = 3
    assert pick_contact(m, "thin", 64) is None
    m[:25, 5:20] = 4
    m[:25, 20:35] = 5
    assert pick_contact(m, "border", 64) is None
    m.fill(0)
    m[24:56, 16:45] = 1
    m[24:56, 45:80] = 2
    assert pick_contact(m, "no-context-margin", 64) is None


def test_one_pair_per_field_deterministic_and_no_seed_order_bias():
    m = field_with_touching_objects()
    m[82:100, 64:82] = 333
    m[82:100, 82:100] = 444
    choices = set()
    for seed in range(12):
        c = pick_contact(m, "fieldsample", 80, seed=seed)
        same = pick_contact(np.asfortranarray(m), "fieldsample", 80, seed=seed)
        assert c.n_eligible == 2
        assert (c.a, c.b, c.crop) == (same.a, same.b, same.crop)
        choices.add((c.a, c.b))
    assert len(choices) == 2
