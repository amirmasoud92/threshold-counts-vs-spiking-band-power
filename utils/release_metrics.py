"""Loader for the metric utilities released with the BrainGate data.

The `array_paper` package (Hahn et al., MIT licence) provides the session-specific far-distance rule,
the trial masks and the array channel map. It is not redistributed here; pass the path of its
`array_paper` folder.
"""
import importlib.util
import os

import pandas as pd


def load_release_utils(array_paper_dir):
    """Return the `array_paper.metrics.utils` module of the data release."""
    path = os.path.join(array_paper_dir, "metrics", "utils.py")
    spec = importlib.util.spec_from_file_location("array_paper_metrics_utils", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def reaction_time_steps(decoding_summary_csv):
    """Participant median of the session reaction times (10-ms steps) selected for SBP in the release."""
    s = pd.read_csv(decoding_summary_csv)
    s = s[s.feature_name == "sbp"]
    return s.groupby("participant_id").selected_reaction_time_steps_median.median().round().astype(int).to_dict()
