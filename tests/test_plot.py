import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_train import data_dir, train_args  # noqa: F401
from train import main


def test_training_curves_are_drawn(data_dir, tmp_path):
    run = tmp_path / "run"
    main(train_args(data_dir, run, "--max-steps", "6"))
    assert (run / "curves.png").stat().st_size > 0
