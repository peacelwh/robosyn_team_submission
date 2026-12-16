import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compare_models import mcnemar_exact  # noqa: E402


def test_mcnemar_exact_matches_binomial_tails():
    assert mcnemar_exact(0, 6) == 2 / 64
    assert mcnemar_exact(5, 0) == 2 / 32
    assert mcnemar_exact(3, 3) == 1.0
    assert mcnemar_exact(0, 0) == 1.0
    assert abs(mcnemar_exact(1, 9) - 2 * 11 / 1024) < 1e-12
