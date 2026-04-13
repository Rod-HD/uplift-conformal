"""
Uplift Modeling Playground
Inspired by TensorFlow Playground — https://playground.tensorflow.org/
Run: streamlit run playground.py
"""

import streamlit as st
import sys, os, warnings
warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder
from lightgbm import LGBMRegressor

from src.model     import TLearner, SLearner
from src.conformal import ConformalUplift, pseudo_ite

# ─────────────────────────────────────────────────────────────────────────────
#  Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Uplift Playground",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────────────────────────────────────
#  CSS  —  TF Playground inspired
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Reset spacing ── */
.main .block-container { padding: 0.6rem 1.4rem 1rem; max-width: 1440px; }
[data-testid="collapsedControl"] { display:none; }
[data-testid="stSidebar"] { display:none; }

/* ── Panel label (like TF Playground section headers) ── */
.pg-label {
    font-size: 9px; font-weight: 800;
    text-transform: uppercase; letter-spacing: 2px;
    color: #9e9e9e; padding-bottom: 5px;
    border-bottom: 1px solid #eeeeee; margin-bottom: 10px;
}

/* ── Metric mini-card ── */
.pg-metric {
    background: #f0f4ff; border-radius: 8px;
    padding: 10px 6px; text-align: center; margin: 3px 0;
}
.pg-metric-val { font-size: 1.5em; font-weight: 800; color: #1a237e; line-height:1.1; }
.pg-metric-sub { font-size: 9px; text-transform: uppercase;
                 letter-spacing: 1px; color: #9e9e9e; margin-top:2px; }

/* ── Decision badge ── */
.dec-target    { display:inline-block; background:#1D9E75; color:#fff;
                 border-radius:12px; padding:2px 10px; font-size:11px; font-weight:700; }
.dec-skip      { display:inline-block; background:#E24B4A; color:#fff;
                 border-radius:12px; padding:2px 10px; font-size:11px; font-weight:700; }
.dec-uncertain { display:inline-block; background:#EF9F27; color:#fff;
                 border-radius:12px; padding:2px 10px; font-size:11px; font-weight:700; }

/* ── Feature row hover ── */
div[data-testid="stCheckbox"] > label {
    font-size: 12.5px !important;
}

/* ── Panel divider ── */
.pg-divider { border-right: 1px solid #e8e8e8; }

/* ── Run button (override) ── */
div[data-testid="stButton"] > button[kind="primary"] {
    background: #1a237e; color: white;
    font-size: 16px; font-weight: 800;
    letter-spacing: 2px; border-radius: 6px;
    padding: 10px 0; border: none;
    transition: background 0.2s;
}
div[data-testid="stButton"] > button[kind="primary"]:hover {
    background: #283593;
}

/* ── Compare table ── */
.compare-good { color: #1D9E75; font-weight: bold; }
.compare-bad  { color: #E24B4A; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
#  Core utilities
# ─────────────────────────────────────────────────────────────────────────────
def auuc_and_curve(y, t, ite):
    """Vectorized AUUC — O(n log n)."""
    idx = np.argsort(ite)[::-1]
    y_s, t_s = y[idx], t[idx]
    ct  = np.cumsum(t_s);       cc  = np.cumsum(1 - t_s)
    st_ = np.cumsum(y_s * t_s); sc_ = np.cumsum(y_s * (1 - t_s))
    with np.errstate(divide="ignore", invalid="ignore"):
        mt = np.where(ct > 0, st_ / ct, 0.0)
        mc = np.where(cc > 0, sc_ / cc, 0.0)
    curve = mt - mc
    ate   = ((y[t==1].mean() if (t==1).any() else 0.0) -
             (y[t==0].mean() if (t==0).any() else 0.0))
    return float(np.mean(curve) - ate / 2), curve


def auto_preprocess(df, feat_cols, trt_col, out_col):
    X = df[feat_cols].copy()
    y = pd.to_numeric(df[out_col], errors="coerce").fillna(0).values.astype(float)

    # Map treatment to 0/1
    t_raw = df[trt_col].values
    uniq  = sorted(pd.Series(t_raw).dropna().unique(), key=str)
    t     = (t_raw == uniq[-1]).astype(int)

    # Detect categorical
    cat_cols = [c for c in feat_cols
                if X[c].dtype == object or
                (X[c].dtype != float and X[c].nunique() <= 12)]
    num_cols = [c for c in feat_cols if c not in cat_cols]

    for c in num_cols:
        X[c] = pd.to_numeric(X[c], errors="coerce")
        X[c] = X[c].fillna(X[c].median())
    for c in cat_cols:
        X[c] = X[c].astype(str).replace("nan", "__missing__")

    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    if cat_cols:
        X[cat_cols] = enc.fit_transform(X[cat_cols])

    return X.astype(float).values, y, t


def validate(df, feats, trt_col, out_col, methods):
    errs = []
    if len(feats) == 0:
        errs.append("Select at least 1 feature.")
    if len(methods) == 0:
        errs.append("Select at least 1 method.")
    if df[trt_col].nunique() < 2:
        errs.append(f"Treatment column '{trt_col}' has only 1 unique value.")
    if len(df) < 80:
        errs.append(f"Dataset too small ({len(df)} rows). Need ≥ 80 rows.")
    t_raw   = df[trt_col].values
    uniq    = sorted(pd.Series(t_raw).dropna().unique(), key=str)
    t_bin   = (t_raw == uniq[-1]).astype(int)
    min_grp = min((t_bin == 0).sum(), (t_bin == 1).sum())
    if min_grp < 20:
        errs.append(f"Smallest treatment group has only {min_grp} rows. Need ≥ 20.")
    return errs


def run_one(method, X_tr, y_tr, t_tr, X_ca, y_ca, t_ca,
            X_te, y_te, t_te, lgb_p, use_cp, alpha):
    base = LGBMRegressor(**lgb_p, verbose=-1)
    mdl  = TLearner(base) if method == "T-Learner" else SLearner(base)
    mdl.fit(X_tr, y_tr, t_tr)
    ite       = mdl.predict_ite(X_te)
    auuc, crv = auuc_and_curve(y_te, t_te, ite)

    cp = None
    if use_cp:
        conf = ConformalUplift(mdl, alpha=alpha)
        conf.fit(X_ca, y_ca, t_ca)
        lo, hi = conf.predict_interval(X_te)
        ps  = pseudo_ite(y_te, t_te)
        cov = float(((ps >= lo) & (ps <= hi)).mean())
        wid = float(np.mean(hi - lo))
        dec = np.where(lo > 0, "target", np.where(hi < 0, "skip", "uncertain"))
        cp  = dict(q_hat=conf.q_hat, coverage=cov, width=wid,
                   lo=lo, hi=hi,
                   decisions=pd.Series(dec).value_counts().to_dict())
    return dict(auuc=auuc, curve=crv, ite=ite,
                y_te=y_te, t_te=t_te, conformal=cp,
                n_tr=len(X_tr), n_ca=len(X_ca), n_te=len(X_te))

# ─────────────────────────────────────────────────────────────────────────────
#  Plot helpers
# ─────────────────────────────────────────────────────────────────────────────
PALETTE = {"T-Learner": "#1565c0", "S-Learner": "#c62828"}

def _ax_clean(ax):
    for s in ["top", "right"]: ax.spines[s].set_visible(False)
    ax.set_facecolor("#fafafa")

def plot_auuc(results):
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    fig.patch.set_facecolor("white"); _ax_clean(ax)
    for mth, r in results.items():
        x = np.linspace(0, 1, len(r["curve"]))
        ax.plot(x, r["curve"], lw=2.2, color=PALETTE.get(mth, "#444"),
                label=f"{mth}  AUUC={r['auuc']:.4f}")
    ax.axhline(0, color="#bbb", lw=1, ls="--")
    ax.set_xlabel("Fraction targeted", fontsize=9)
    ax.set_ylabel("Cumulative uplift", fontsize=9)
    ax.set_title("Uplift Curve (AUUC)", fontsize=10, fontweight="bold", pad=6)
    ax.legend(fontsize=8); plt.tight_layout(); return fig

def plot_ite_hist(results):
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    fig.patch.set_facecolor("white"); _ax_clean(ax)
    for mth, r in results.items():
        ax.hist(r["ite"], bins=50, alpha=0.55, edgecolor="none",
                color=PALETTE.get(mth, "#444"), label=mth)
    ax.axvline(0, color="#333", lw=1.5, ls="--", label="ITE=0")
    ax.set_xlabel("Predicted ITE", fontsize=9)
    ax.set_ylabel("Count", fontsize=9)
    ax.set_title("ITE Distribution", fontsize=10, fontweight="bold", pad=6)
    ax.legend(fontsize=8); plt.tight_layout(); return fig

def plot_coverage(results, alpha):
    mths = [m for m, r in results.items() if r["conformal"]]
    if not mths: return None
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    fig.patch.set_facecolor("white"); _ax_clean(ax)
    x = np.arange(len(mths)); w = 0.32
    ax.bar(x - w/2, [(1-alpha)*100]*len(mths), w,
           color="#e0e0e0", edgecolor="#bbb", label=f"Target {int((1-alpha)*100)}%")
    ax.bar(x + w/2, [results[m]["conformal"]["coverage"]*100 for m in mths], w,
           color=[PALETTE.get(m, "#555") for m in mths], alpha=0.85, label="Empirical")
    ax.set_xticks(x); ax.set_xticklabels(mths, fontsize=9)
    ax.set_ylabel("Coverage (%)"); ax.set_ylim(50, 105)
    ax.set_title("Conformal Coverage", fontsize=10, fontweight="bold", pad=6)
    ax.legend(fontsize=8); plt.tight_layout(); return fig

def plot_decisions(results):
    # Show decision pies side-by-side for each method
    mths = [m for m, r in results.items() if r["conformal"]]
    if not mths: return None
    fig, axes = plt.subplots(1, len(mths),
                              figsize=(4.2 * len(mths), 3.2))
    if len(mths) == 1: axes = [axes]
    fig.patch.set_facecolor("white")
    c_map = {"target": "#1D9E75", "uncertain": "#EF9F27", "skip": "#E24B4A"}
    for ax, mth in zip(axes, mths):
        dec  = results[mth]["conformal"]["decisions"]
        vals = pd.Series(dec)
        ax.pie(vals.values, labels=vals.index,
               colors=[c_map.get(k, "#aaa") for k in vals.index],
               autopct="%1.0f%%", startangle=90,
               textprops={"fontsize": 9},
               wedgeprops={"linewidth": 1, "edgecolor": "white"})
        ax.set_title(mth, fontsize=9, fontweight="bold")
    fig.suptitle("Targeting Decisions", fontsize=10, fontweight="bold", y=1.02)
    plt.tight_layout(); return fig

def plot_compare_auuc(history):
    fig, ax = plt.subplots(figsize=(9, 4))
    fig.patch.set_facecolor("white"); _ax_clean(ax)
    base_colors = ["#1565c0","#c62828","#2e7d32","#f57c00","#6a1b9a","#00838f"]
    ls_map = {"T-Learner": "-", "S-Learner": "--"}
    for i, run in enumerate(history):
        clr = base_colors[i % len(base_colors)]
        for mth, r in run["results"].items():
            x = np.linspace(0, 1, len(r["curve"]))
            ax.plot(x, r["curve"], lw=2, color=clr,
                    ls=ls_map.get(mth, "-"),
                    label=f"{run['name']} · {mth}  (AUUC={r['auuc']:.4f})")
    ax.axhline(0, color="#ccc", lw=1, ls=":")
    ax.set_xlabel("Fraction targeted", fontsize=9)
    ax.set_ylabel("Cumulative uplift", fontsize=9)
    ax.set_title("AUUC — All Runs Comparison", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8, ncol=2); plt.tight_layout(); return fig

# ─────────────────────────────────────────────────────────────────────────────
#  Session state
# ─────────────────────────────────────────────────────────────────────────────
for k, v in [("df", None), ("run_history", []), ("cur_results", None),
             ("cur_alpha", 0.10), ("run_count", 0)]:
    if k not in st.session_state:
        st.session_state[k] = v

selected_feats = []   # populated in FEATURES panel, used in MODEL + OUTPUT

# ─────────────────────────────────────────────────────────────────────────────
#  HEADER
# ─────────────────────────────────────────────────────────────────────────────
h1, h2, h3 = st.columns([3, 5, 2])
with h1:
    st.markdown("## 🔬 Uplift Playground")
    st.caption("Upload data · select features · pick method · click **▶ RUN**")
with h3:
    n_runs = len(st.session_state.run_history)
    if n_runs:
        st.metric("Runs", n_runs)
        if st.button("🗑 Clear history", use_container_width=True):
            st.session_state.run_history = []
            st.session_state.cur_results = None
            st.rerun()

st.divider()

# ─────────────────────────────────────────────────────────────────────────────
#  MAIN LAYOUT  — 4 panels like TF Playground
# ─────────────────────────────────────────────────────────────────────────────
col_d, col_f, col_m, col_o = st.columns([1.5, 1.7, 1.9, 3.8], gap="medium")

# ══════════════════════════════════════════════════════════════════════════════
#  PANEL 1 — DATA
# ══════════════════════════════════════════════════════════════════════════════
with col_d:
    st.markdown('<p class="pg-label">📁 Data</p>', unsafe_allow_html=True)

    sample_choice = st.selectbox(
        "Sample dataset",
        ["— upload your own —",
         "Hillstrom · Men's Email",
         "Hillstrom · Women's Email",
         "Synthetic (generated)"],
        label_visibility="collapsed", key="sample_sel"
    )

    if sample_choice != "— upload your own —":
        if st.button("Load ↓", use_container_width=True):
            with st.spinner("Fetching…"):
                try:
                    if "Hillstrom" in sample_choice:
                        from sklift.datasets import fetch_hillstrom
                        X, y, t = fetch_hillstrom(target_col="spend",
                                                   return_X_y_t=True)
                        df_new = X.copy()
                        df_new["spend"]     = y.values
                        df_new["segment"]   = t.values
                        label = ("Mens E-Mail" if "Men" in sample_choice
                                 else "Womens E-Mail")
                        df_new = df_new[df_new["segment"].isin(
                                         [label, "No E-Mail"])].copy()
                        df_new["treatment"] = (df_new["segment"] == label).astype(int)
                        df_new = df_new.drop(columns=["segment"])
                    else:
                        rng = np.random.default_rng(42)
                        n   = 6000
                        age     = rng.integers(18, 65, n)
                        history = rng.exponential(300, n)
                        treat   = rng.integers(0, 2, n)
                        channel = rng.choice(["Web", "Mobile", "Store"], n)
                        spend   = (treat * (age > 35) * rng.exponential(15, n)
                                   + rng.exponential(2, n))
                        df_new = pd.DataFrame(dict(
                            age=age, history=history,
                            channel=channel, treatment=treat, spend=spend
                        ))
                    df_new = df_new.sample(
                        min(len(df_new), 15_000), random_state=42
                    ).reset_index(drop=True)
                    st.session_state.df = df_new
                    # reset feature keys
                    for k in list(st.session_state.keys()):
                        if k.startswith("feat_"):
                            del st.session_state[k]
                    st.rerun()
                except Exception as e:
                    st.error(f"Load failed: {e}")

    st.caption("— or —")
    uploaded = st.file_uploader("Upload CSV", type=["csv"],
                                 label_visibility="collapsed")
    if uploaded:
        try:
            df_up = pd.read_csv(uploaded)
            if len(df_up) > 15_000:
                st.warning(f"Truncated to 15,000 rows (was {len(df_up):,})")
                df_up = df_up.sample(15_000, random_state=42).reset_index(drop=True)
            st.session_state.df = df_up
            for k in list(st.session_state.keys()):
                if k.startswith("feat_"):
                    del st.session_state[k]
            st.rerun()
        except Exception as e:
            st.error(f"Cannot read file: {e}")

    df = st.session_state.df

    if df is not None:
        st.markdown('<p class="pg-label" style="margin-top:14px">Column Mapping</p>',
                    unsafe_allow_html=True)
        cols_all = df.columns.tolist()

        # Auto-detect sensible defaults
        bin_cols = [c for c in cols_all if df[c].nunique() == 2]
        num_cols_all = [c for c in cols_all
                        if pd.api.types.is_numeric_dtype(df[c])]
        trt_def = bin_cols[0] if bin_cols else cols_all[0]
        out_def = num_cols_all[-1] if num_cols_all else cols_all[-1]

        treatment_col = st.selectbox("Treatment col", cols_all,
                                      index=cols_all.index(trt_def),
                                      key="trt_col")
        outcome_col   = st.selectbox("Outcome col",   cols_all,
                                      index=cols_all.index(out_def),
                                      key="out_col")

        st.markdown('<p class="pg-label" style="margin-top:12px">Stats</p>',
                    unsafe_allow_html=True)
        t_vc = df[treatment_col].value_counts()
        n    = len(df)
        for i, (val, cnt) in enumerate(t_vc.items()):
            label_str = "Treated" if i == 0 else "Control"
            st.caption(f"{label_str} **{val}**: {cnt:,} ({cnt/n*100:.0f}%)")
        out_mean = pd.to_numeric(df[outcome_col], errors="coerce").mean()
        st.caption(f"Outcome mean: **{out_mean:.3f}**")
        st.caption(f"{n:,} rows · {len(cols_all)} cols")
    else:
        st.info("↑ Load a sample or upload a CSV to start.")

# ══════════════════════════════════════════════════════════════════════════════
#  PANEL 2 — FEATURES
# ══════════════════════════════════════════════════════════════════════════════
with col_f:
    st.markdown('<p class="pg-label">⚡ Features</p>', unsafe_allow_html=True)

    if df is not None:
        excluded = {
            st.session_state.get("trt_col", ""),
            st.session_state.get("out_col",  ""),
        }
        avail = [c for c in df.columns if c not in excluded]

        # All / None shortcuts
        ba, bn = st.columns(2)
        if ba.button("All ✓", use_container_width=True, key="_all"):
            for c in avail:
                st.session_state[f"feat_{c}"] = True
            st.rerun()
        if bn.button("None ✗", use_container_width=True, key="_none"):
            for c in avail:
                st.session_state[f"feat_{c}"] = False
            st.rerun()

        st.write("")

        for col_name in avail:
            key = f"feat_{col_name}"
            if key not in st.session_state:
                st.session_state[key] = True

            s = df[col_name]
            nu = s.nunique()
            is_cat = s.dtype == object or nu <= 12
            icon   = "📝" if is_cat else "🔢"

            row_l, row_r = st.columns([5, 1])
            checked = row_l.checkbox(f"{icon} {col_name}", key=key)
            row_r.markdown(
                f'<div style="font-size:9px;color:#bbb;padding-top:7px">{nu}</div>',
                unsafe_allow_html=True,
            )
            if checked:
                selected_feats.append(col_name)

        st.markdown(
            f'<div style="font-size:11px;color:#888;margin-top:6px;">'
            f'<b>{len(selected_feats)}</b> / {len(avail)} selected</div>',
            unsafe_allow_html=True,
        )
    else:
        st.caption("← Load data first")

# ══════════════════════════════════════════════════════════════════════════════
#  PANEL 3 — MODEL CONFIG
# ══════════════════════════════════════════════════════════════════════════════
with col_m:
    st.markdown('<p class="pg-label">⚙️ Model</p>', unsafe_allow_html=True)

    methods = st.multiselect(
        "Uplift method", ["T-Learner", "S-Learner"],
        default=["T-Learner"], key="methods",
    )

    st.markdown('<p class="pg-label" style="margin-top:10px">LightGBM Params</p>',
                unsafe_allow_html=True)
    n_est = st.slider("n_estimators",  50, 800, 300, 50,  key="n_est")
    lr    = st.select_slider(
        "learning_rate",
        options=[0.01, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20],
        value=0.05, key="lr",
    )
    depth  = st.slider("max_depth",    2, 10,  5, 1, key="depth")
    leaves = st.slider("num_leaves",   4, 63, 20, 2, key="leaves")

    st.markdown('<p class="pg-label" style="margin-top:10px">Conformal Prediction</p>',
                unsafe_allow_html=True)
    use_cp = st.toggle("Enable prediction intervals", value=True, key="use_cp")
    if use_cp:
        alpha = st.select_slider(
            "Confidence",
            options=[0.20, 0.10, 0.05],
            value=0.10,
            format_func=lambda a: f"{int((1-a)*100)}%  (α={a})",
            key="alpha_sl",
        )
    else:
        alpha = 0.10

    st.markdown('<p class="pg-label" style="margin-top:10px">Split</p>',
                unsafe_allow_html=True)
    seed = st.number_input("Random seed", 0, 9999, 42, key="seed")

    st.write("")

    # Validate before enabling RUN
    can_run  = False
    err_msgs = []
    if df is not None and selected_feats and methods:
        err_msgs = validate(df, selected_feats,
                            st.session_state.get("trt_col", ""),
                            st.session_state.get("out_col",  ""),
                            methods)
        can_run = len(err_msgs) == 0

    for e in err_msgs:
        st.error(e, icon="⚠️")

    run_clicked = st.button(
        "▶  RUN",
        disabled=not can_run,
        use_container_width=True,
        type="primary",
        key="run_btn",
    )

# ══════════════════════════════════════════════════════════════════════════════
#  PANEL 4 — OUTPUT
# ══════════════════════════════════════════════════════════════════════════════
with col_o:
    st.markdown('<p class="pg-label">📊 Output</p>', unsafe_allow_html=True)

    # ── Training ──────────────────────────────────────────────────────────────
    if run_clicked and can_run:
        trt_col_v = st.session_state["trt_col"]
        out_col_v = st.session_state["out_col"]

        prog = st.progress(0, text="Preprocessing…")
        try:
            X_all, y_all, t_all = auto_preprocess(
                df, selected_feats, trt_col_v, out_col_v
            )
            lgb_p = dict(
                n_estimators    = n_est,
                learning_rate   = lr,
                max_depth       = depth,
                num_leaves      = leaves,
                min_child_samples = max(10, len(X_all) // 500),
                subsample       = 0.8,
                colsample_bytree= 0.8,
                random_state    = seed,
            )
            # Stratify-safe split
            strat = np.clip(t_all, 0, 1)
            X_tmp, X_te, y_tmp, y_te, t_tmp, t_te = train_test_split(
                X_all, y_all, t_all,
                test_size=0.20, random_state=seed, stratify=strat,
            )
            strat2 = np.clip(t_tmp, 0, 1)
            X_tr, X_ca, y_tr, y_ca, t_tr, t_ca = train_test_split(
                X_tmp, y_tmp, t_tmp,
                test_size=0.25, random_state=seed, stratify=strat2,
            )

            results = {}
            for i, mth in enumerate(methods):
                prog.progress(
                    int((i + 0.3) / len(methods) * 100),
                    text=f"Training {mth}…",
                )
                results[mth] = run_one(
                    mth, X_tr, y_tr, t_tr,
                    X_ca, y_ca, t_ca,
                    X_te,  y_te, t_te,
                    lgb_p, use_cp, alpha,
                )
                prog.progress(
                    int((i + 1) / len(methods) * 100),
                    text=f"{mth} done.",
                )

            prog.empty()

            run_name = f"Run #{len(st.session_state.run_history) + 1}"
            st.session_state.run_history.append(dict(
                name=run_name, methods=list(methods),
                features=list(selected_feats),
                n_est=n_est, lr=lr, depth=depth, alpha=alpha,
                results=results,
            ))
            st.session_state.cur_results = results
            st.session_state.cur_alpha   = alpha

        except Exception as exc:
            prog.empty()
            st.error(f"Training failed: {exc}")
            import traceback
            st.code(traceback.format_exc())

    # ── Results display ───────────────────────────────────────────────────────
    results  = st.session_state.cur_results
    c_alpha  = st.session_state.cur_alpha

    if results is None:
        st.markdown("""
        <div style="text-align:center;padding:70px 20px;color:#ccc;">
          <div style="font-size:3.5em">🔬</div>
          <div style="font-size:1.1em;margin-top:14px;line-height:1.8">
            <b style="color:#555">Configure your experiment</b><br>
            then click <b style="color:#1a237e">▶ RUN</b>
          </div>
          <div style="font-size:0.85em;margin-top:16px;color:#bbb">
            Upload any CSV with a binary treatment column<br>
            or load one of the built-in sample datasets
          </div>
        </div>""", unsafe_allow_html=True)

    else:
        # ── Metric cards ──────────────────────────────────────────────────────
        all_res = list(results.values())
        n_cols  = 2 + (2 if use_cp else 0) + 1
        mcols   = st.columns(n_cols)

        idx = 0
        for mth, r in results.items():
            color = PALETTE.get(mth, "#1a237e")
            mcols[idx].markdown(
                f'<div class="pg-metric">'
                f'<div class="pg-metric-val" style="color:{color}">{r["auuc"]:.4f}</div>'
                f'<div class="pg-metric-sub">AUUC<br>{mth}</div>'
                f'</div>', unsafe_allow_html=True,
            )
            idx += 1

        if use_cp:
            # Show conformal metrics for the first method that has them
            for mth, r in results.items():
                if r["conformal"]:
                    mcols[idx].markdown(
                        f'<div class="pg-metric">'
                        f'<div class="pg-metric-val">'
                        f'{r["conformal"]["coverage"]*100:.1f}%</div>'
                        f'<div class="pg-metric-sub">Coverage<br>'
                        f'(target {int((1-c_alpha)*100)}%)</div>'
                        f'</div>', unsafe_allow_html=True,
                    )
                    idx += 1
                    mcols[idx].markdown(
                        f'<div class="pg-metric">'
                        f'<div class="pg-metric-val">'
                        f'${r["conformal"]["width"]:.2f}</div>'
                        f'<div class="pg-metric-sub">Interval<br>Width</div>'
                        f'</div>', unsafe_allow_html=True,
                    )
                    idx += 1
                    break

        mcols[idx].markdown(
            f'<div class="pg-metric">'
            f'<div class="pg-metric-val">{all_res[0]["n_te"]:,}</div>'
            f'<div class="pg-metric-sub">Test<br>samples</div>'
            f'</div>', unsafe_allow_html=True,
        )

        st.write("")

        # ── 2 × 2 plot grid ───────────────────────────────────────────────────
        p1, p2 = st.columns(2)

        with p1:
            fig = plot_auuc(results)
            st.pyplot(fig, use_container_width=True); plt.close(fig)

        with p2:
            fig = plot_ite_hist(results)
            st.pyplot(fig, use_container_width=True); plt.close(fig)

        if use_cp:
            p3, p4 = st.columns(2)
            with p3:
                fig = plot_coverage(results, c_alpha)
                if fig:
                    st.pyplot(fig, use_container_width=True); plt.close(fig)
            with p4:
                fig = plot_decisions(results)
                if fig:
                    st.pyplot(fig, use_container_width=True); plt.close(fig)

# ─────────────────────────────────────────────────────────────────────────────
#  COMPARE SECTION  (shown when ≥2 runs)
# ─────────────────────────────────────────────────────────────────────────────
history = st.session_state.run_history
if len(history) >= 2:
    st.divider()
    with st.expander(f"📈 Compare all {len(history)} runs", expanded=True):

        # Overlaid AUUC curves
        fig_cmp = plot_compare_auuc(history)
        st.pyplot(fig_cmp, use_container_width=True); plt.close(fig_cmp)

        # Summary table
        rows = []
        for run in history:
            for mth, r in run["results"].items():
                row = {
                    "Run":        run["name"],
                    "Method":     mth,
                    "Features":   len(run["features"]),
                    "n_est":      run["n_est"],
                    "lr":         run["lr"],
                    "AUUC":       round(r["auuc"], 5),
                    "n_train":    r["n_tr"],
                    "n_test":     r["n_te"],
                }
                if r["conformal"]:
                    row["Coverage"] = f"{r['conformal']['coverage']*100:.1f}%"
                    row["Width"]    = f"${r['conformal']['width']:.2f}"
                    dec  = r["conformal"]["decisions"]
                    tot  = sum(dec.values())
                    row["Target%"] = f"{dec.get('target',0)/tot*100:.0f}%"
                rows.append(row)

        cmp_df = pd.DataFrame(rows)
        # Highlight best AUUC
        best_auuc = cmp_df["AUUC"].max()
        st.dataframe(
            cmp_df.style.highlight_max(subset=["AUUC"], color="#c8e6c9"),
            use_container_width=True, hide_index=True,
        )

# ─────────────────────────────────────────────────────────────────────────────
#  FOOTER
# ─────────────────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "🔬 **Uplift Playground** — CS114 Máy học  ·  "
    "T/S-Learner (LightGBM) + Split Conformal Prediction  ·  "
    "Upload any CSV with a binary treatment column  ·  "
    "Max 15,000 rows"
)
