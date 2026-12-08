import pytest
from credit_coordination.final_evaluation import evaluate


def test_official_heldout_access_requires_explicit_freeze_confirmation(tmp_path):
    with pytest.raises(ValueError, match="requires --confirm-final"):
        evaluate(
            tmp_path / "missing.pt",
            tmp_path / "data",
            tmp_path / "result.json",
            confirm_final=False,
        )
