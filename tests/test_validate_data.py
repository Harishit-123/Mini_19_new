import pytest

from data_pipeline.validate_data import is_valid_label


@pytest.mark.parametrize("label", [0, 1, 2])
def test_accepts_all_stage2_policy_labels(label):
    assert is_valid_label(label)


@pytest.mark.parametrize("label", [-1, 3, 1.0, "2", True, None])
def test_rejects_invalid_stage2_policy_labels(label):
    assert not is_valid_label(label)
