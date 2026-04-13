import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config

import numpy as np
import pandas as pd
import joblib
from sklift.datasets import fetch_hillstrom
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder


def load_hillstrom():
    X, y, treatment = fetch_hillstrom(target_col="spend", return_X_y_t=True)
    df = X.copy()
    df["spend"]   = y.values
    df["segment"] = treatment.values
    return df


def preprocess_and_split(df, campaign_name):
    cfg  = config.CAMPAIGNS[campaign_name]
    mask = df["segment"].isin([cfg["treated_label"], cfg["control_label"]])
    sub  = df[mask].copy()
    sub["treatment_bin"] = (sub["segment"] == cfg["treated_label"]).astype(int)

    cat_cols     = ["history_segment", "zip_code", "channel"]
    num_cols     = ["recency", "history", "mens", "womens", "newbie"]
    feature_cols = num_cols + cat_cols

    X = sub[feature_cols].copy()
    y = sub["spend"].values
    t = sub["treatment_bin"].values

    X_temp, X_test, y_temp, y_test, t_temp, t_test = train_test_split(
        X, y, t,
        test_size=config.TEST_RATIO,
        stratify=t,
        random_state=config.RANDOM_SEED,
    )
    calib_frac = config.CALIB_RATIO / (config.TRAIN_RATIO + config.CALIB_RATIO)
    X_train, X_calib, y_train, y_calib, t_train, t_calib = train_test_split(
        X_temp, y_temp, t_temp,
        test_size=calib_frac,
        stratify=t_temp,
        random_state=config.RANDOM_SEED,
    )

    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    X_train[cat_cols] = enc.fit_transform(X_train[cat_cols])
    X_calib[cat_cols] = enc.transform(X_calib[cat_cols])
    X_test[cat_cols]  = enc.transform(X_test[cat_cols])

    X_train = X_train.values.astype(float)
    X_calib = X_calib.values.astype(float)
    X_test  = X_test.values.astype(float)

    os.makedirs(config.RESULTS, exist_ok=True)
    test_df = pd.DataFrame(X_test, columns=feature_cols)
    test_df["y_actual"] = y_test
    test_df["t_actual"] = t_test
    test_df.to_parquet(
        os.path.join(config.RESULTS, f"test_set_{campaign_name}.parquet"),
        index=False,
    )

    return dict(
        X_train=X_train, X_calib=X_calib, X_test=X_test,
        y_train=y_train, y_calib=y_calib, y_test=y_test,
        t_train=t_train, t_calib=t_calib, t_test=t_test,
        encoder=enc, feature_cols=feature_cols,
    )
