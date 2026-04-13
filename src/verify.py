"""
verify.py — Automated quality check against minimum thresholds.
Prints PASS/FAIL for each check. Exits with code 1 if any FAIL remains.
"""
import sys, os, json
sys.path.insert(0, r"D:\Duy\Docs\School\CS114 - Máy học\Project")
import config

metrics_path = os.path.join(config.RESULTS, "metrics.json")
with open(metrics_path) as f:
    m = json.load(f)

T = config.THRESHOLDS
failures = []
log = []

print("\n" + "="*60)
print("VERIFICATION REPORT")
print("="*60)

for camp in ["mens", "womens"]:
    c = m[camp]
    print(f"\n-- {camp.upper()} CAMPAIGN --")

    # 1. Minimum test samples
    chk = c["n_test"] >= T["min_test_samples"]
    status = "PASS" if chk else "FAIL"
    print(f"  [{status}] Test samples: {c['n_test']} (min {T['min_test_samples']})")
    if not chk: failures.append(f"{camp}: test set too small ({c['n_test']})")

    # 2. Coverage at 90%
    chk = c["coverage_90"] >= T["coverage_90_min"]
    status = "PASS" if chk else "FAIL"
    print(f"  [{status}] Coverage @90%: {c['coverage_90']:.4f} (min {T['coverage_90_min']})")
    if not chk:
        failures.append(f"{camp}: coverage_90={c['coverage_90']:.4f} < {T['coverage_90_min']}")
        log.append(f"FIX NEEDED -- {camp} coverage_90 too low: increase CALIB_RATIO to 0.25 or check for data leakage in split")

    # 3. Coverage at 95%
    chk = c["coverage_95"] >= T["coverage_95_min"]
    status = "PASS" if chk else "FAIL"
    print(f"  [{status}] Coverage @95%: {c['coverage_95']:.4f} (min {T['coverage_95_min']})")
    if not chk:
        failures.append(f"{camp}: coverage_95={c['coverage_95']:.4f} < {T['coverage_95_min']}")
        log.append(f"FIX NEEDED -- {camp} coverage_95 too low: verify pseudo_ite formula and quantile computation")

    # 4. AUUC T-learner positive
    chk = c["auuc_tlearner"] > T["auuc_tlearner_min"]
    status = "PASS" if chk else "FAIL"
    print(f"  [{status}] T-learner AUUC: {c['auuc_tlearner']:.6f} (must be > {T['auuc_tlearner_min']})")
    if not chk:
        failures.append(f"{camp}: T-learner AUUC not positive")
        log.append(f"FIX NEEDED -- {camp} AUUC <= 0: try increasing n_estimators to 500 or reducing learning_rate to 0.03")

    # 5. T-learner beats S-learner
    if T["auuc_t_gt_s"]:
        chk = c["auuc_tlearner"] > c["auuc_slearner"]
        status = "PASS" if chk else "WARN"
        print(f"  [{status}] T > S AUUC: T={c['auuc_tlearner']:.6f} S={c['auuc_slearner']:.6f}")
        if not chk:
            log.append(f"WARN -- {camp}: S-learner beats T-learner. Document this as a finding.")

    # 6. Interval width reasonable
    chk = c["mean_width_90"] < T["max_width_90"]
    status = "PASS" if chk else "FAIL"
    print(f"  [{status}] Mean width @90%: ${c['mean_width_90']:.2f} (max ${T['max_width_90']})")
    if not chk:
        failures.append(f"{camp}: interval too wide (${c['mean_width_90']:.2f})")
        log.append(f"FIX NEEDED -- {camp} width too large: check spend distribution, consider log-transform of target")

print("\n" + "="*60)
if failures:
    print(f"FAILED: {len(failures)} check(s):")
    for f in failures: print(f"  x {f}")
    print("\nDIAGNOSTICS:")
    for l in log: print(f"  --> {l}")
    print("="*60)
    sys.exit(1)
else:
    print("ALL CHECKS PASSED")
    print("="*60)
    sys.exit(0)
