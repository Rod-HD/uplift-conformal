import sys, os
sys.path.insert(0, r"D:\Duy\Docs\School\CS114 - Máy học\Project")
import config, json, numpy as np, pandas as pd, joblib
from lightgbm import LGBMRegressor
from src.data      import load_hillstrom, preprocess_and_split
from src.model     import TLearner, SLearner
from src.conformal import ConformalUplift
from src.evaluate  import (auuc_score, empirical_coverage, mean_interval_width,
                            targeting_decision, plot_interval, plot_uplift_curve,
                            plot_coverage_bar, plot_decision_pie)

for d in [config.ARTIFACTS, config.RESULTS, config.PLOTS, config.LOGS]:
    os.makedirs(d, exist_ok=True)

print("Loading Hillstrom dataset...")
df = load_hillstrom()
print(f"Total rows: {len(df):,} | Segment dist:\n{df['segment'].value_counts()}\n")

all_metrics = {}

for campaign in ["mens", "womens"]:
    print(f"\n{'='*60}\nCAMPAIGN: {campaign.upper()}\n{'='*60}")
    s = preprocess_and_split(df, campaign)
    X_train,X_calib,X_test = s["X_train"],s["X_calib"],s["X_test"]
    y_train,y_calib,y_test = s["y_train"],s["y_calib"],s["y_test"]
    t_train,t_calib,t_test = s["t_train"],s["t_calib"],s["t_test"]
    print(f"Train:{len(X_train):,} Calib:{len(X_calib):,} Test:{len(X_test):,}")

    joblib.dump(s["encoder"], os.path.join(config.ARTIFACTS, f"encoder_{campaign}.joblib"))

    base = LGBMRegressor(**config.LGB_PARAMS)

    print("Training T-learner...")
    tl = TLearner(base); tl.fit(X_train,y_train,t_train)
    ite_t = tl.predict_ite(X_test)
    ite_c = tl.predict_ite(X_calib)
    tl.save(os.path.join(config.ARTIFACTS, f"tlearner_{campaign}.joblib"))

    print("Training S-learner...")
    sl = SLearner(base); sl.fit(X_train,y_train,t_train)
    ite_s = sl.predict_ite(X_test)
    sl.save(os.path.join(config.ARTIFACTS, f"slearner_{campaign}.joblib"))

    np.save(os.path.join(config.ARTIFACTS, f"ite_calib_{campaign}.npy"), ite_c)
    np.save(os.path.join(config.ARTIFACTS, f"ite_test_t_{campaign}.npy"), ite_t)
    np.save(os.path.join(config.ARTIFACTS, f"ite_test_s_{campaign}.npy"), ite_s)

    cov_dict = {}; width_dict = {}; idata = {}
    for alpha in config.ALPHAS:
        conf = ConformalUplift(tl, alpha=alpha)
        conf.fit(X_calib,y_calib,t_calib)
        lo,hi = conf.predict_interval(X_test)
        cov   = empirical_coverage(y_test,t_test,lo,hi)
        w     = mean_interval_width(lo,hi)
        print(f"  alpha={alpha}: q_hat={conf.q_hat:.4f} | coverage={cov:.4f} | width={w:.2f}")
        conf.save(os.path.join(config.ARTIFACTS, f"conformal_{campaign}_alpha{int(alpha*100)}.joblib"))
        cov_dict[alpha]=cov; width_dict[alpha]=w; idata[alpha]=(lo,hi)

    auuc_t = auuc_score(y_test,t_test,ite_t)
    auuc_s = auuc_score(y_test,t_test,ite_s)
    print(f"  AUUC T-learner:{auuc_t:.6f} | S-learner:{auuc_s:.6f}")

    lo90,hi90 = idata[0.10]; lo95,hi95 = idata[0.05]
    dec = targeting_decision(lo90,hi90)

    res = pd.DataFrame(X_test, columns=s["feature_cols"])
    res["y_actual"]         = y_test
    res["treatment_actual"] = t_test
    res["ite_pred_t"]       = ite_t
    res["ite_pred_s"]       = ite_s
    res["lower_90"]         = lo90; res["upper_90"] = hi90
    res["lower_95"]         = lo95; res["upper_95"] = hi95
    res["in_interval_90"]   = ((res["lower_90"]<=res["y_actual"])&(res["y_actual"]<=res["upper_90"])).astype(int)
    res["in_interval_95"]   = ((res["lower_95"]<=res["y_actual"])&(res["y_actual"]<=res["upper_95"])).astype(int)
    res["decision"]         = dec
    res.to_csv(os.path.join(config.RESULTS, f"test_results_{campaign}.csv"), index=False)

    for alpha in config.ALPHAS:
        plot_interval(ite_t,*idata[alpha],y_test,t_test,alpha,campaign,config.PLOTS)
    plot_uplift_curve(y_test,t_test,ite_t,ite_s,campaign,config.PLOTS)
    plot_coverage_bar(cov_dict,campaign,config.PLOTS)
    plot_decision_pie(dec,campaign,config.PLOTS)

    all_metrics[campaign] = {
        "n_train":int(len(X_train)), "n_calib":int(len(X_calib)), "n_test":int(len(X_test)),
        "auuc_tlearner":float(auuc_t), "auuc_slearner":float(auuc_s),
        "coverage_90":float(cov_dict[0.10]), "coverage_95":float(cov_dict[0.05]),
        "mean_width_90":float(width_dict[0.10]), "mean_width_95":float(width_dict[0.05]),
        "decisions":pd.Series(dec).value_counts().to_dict(),
    }

with open(os.path.join(config.RESULTS,"metrics.json"),"w",encoding="utf-8") as f:
    json.dump(all_metrics,f,indent=2,ensure_ascii=False)
print("\nPIPELINE COMPLETE. metrics.json saved.")
