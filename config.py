import os

ROOT      = r"D:\Duy\Docs\School\CS114 - Máy học\Project"
DATA_DIR  = os.path.join(ROOT, "data")
SRC_DIR   = os.path.join(ROOT, "src")
ARTIFACTS = os.path.join(ROOT, "artifacts")
RESULTS   = os.path.join(ROOT, "results")
PLOTS     = os.path.join(ROOT, "results", "plots")
NOTEBOOKS = os.path.join(ROOT, "notebooks")
LOGS      = os.path.join(ROOT, "logs")

RANDOM_SEED  = 42
TRAIN_RATIO  = 0.60
CALIB_RATIO  = 0.20
TEST_RATIO   = 0.20
ALPHAS       = [0.10, 0.05]
TARGET_COL   = "spend"
TREATMENT_COL = "segment"

CAMPAIGNS = {
    "mens":   {"treated_label": "Mens E-Mail",   "control_label": "No E-Mail"},
    "womens": {"treated_label": "Womens E-Mail",  "control_label": "No E-Mail"},
}

LGB_PARAMS = {
    "n_estimators":      500,
    "learning_rate":     0.03,
    "max_depth":         5,
    "num_leaves":        20,
    "min_child_samples": 40,
    "subsample":         0.8,
    "colsample_bytree":  0.8,
    "reg_lambda":        1.0,
    "random_state":      RANDOM_SEED,
    "verbose":           -1,
}

# ── Minimum quality thresholds (auto-verified in STEP 7) ───────────────
THRESHOLDS = {
    "coverage_90_min":   0.88,   # empirical coverage at α=0.10 must be ≥ 88%
    "coverage_95_min":   0.93,   # empirical coverage at α=0.05 must be ≥ 93%
    "auuc_tlearner_min": 0.0,    # AUUC must be positive (better than random)
    "auuc_t_gt_s":       True,   # T-learner AUUC must beat S-learner
    "max_width_90":      200.0,  # mean interval width at 90% must be < $200
    "min_test_samples":  500,    # test set must have at least 500 samples
}
