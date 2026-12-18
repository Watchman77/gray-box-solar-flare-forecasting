# Multi-horizon calibration and fallback sensitivity

Tables 5 and 6, December 2026. Run with Python 3, pandas and NumPy.

    python replay.py /path/to/gray-box-solar-flare-forecasting /path/to/school/outputs /path/to/new_reports

The checkout needs the private SHARP notebook predictions and recovered VM master predictions at the locations specified in the script. The school outputs directory must contain matched_v2 and trust_v1 including case files. These inputs remain private. The script checks the two historical forecast hashes against the archived policy contract, reconstructs 72 h model-validation alarms and checks the reference decisions before reporting alternatives. Calibration scores are transcribed from the earlier selection records. They are not new fits.

Each row represents one horizon, period and joint diagnostic percentile. Records are matched nominal windows. The simulation varies all three diagnostic limits together, with fixed class thresholds, calibrated probabilities and branch alarms. It does not simulate additional outages. The historical 90th percentile remains primary. The later performance of alternative policies is descriptive. Overlapping positive windows do not count independent events. The 72 h upstream checkpoint history is incomplete and short-horizon labels are provisional.
