"""SpillCheck: comparing models after decontamination.

Deleting the test items that a model saw in training leaves the spillover of that training on the
items that remain. A gap between two models after deletion therefore equals their clean gap plus the
difference of their spillovers. SpillCheck reports how much of such a bias a conclusion can bear
(Tier 1) and declares a winner only against a margin calibrated in the domain, where the retained
items are known to be unexposed to both models (Tier 2).
"""
from .calibration import Calibration, TaskMargins, calibration_from_csv, load_calibration, margins_from_spillovers
from .compare import Report, compare
from .rules import TIE, Knowledge, MarginChoice, choose_margin, declaration, retained_established, ties, tolerance
from .stats import percentile_interval, resample_means, resample_sums

__version__ = "0.1.0"

__all__ = [
    "Calibration", "TaskMargins", "calibration_from_csv", "load_calibration", "margins_from_spillovers",
    "Report", "compare", "TIE", "Knowledge", "MarginChoice", "choose_margin", "declaration",
    "retained_established", "ties", "tolerance",
    "percentile_interval", "resample_means", "resample_sums", "__version__",
]
