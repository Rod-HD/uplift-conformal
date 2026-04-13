import streamlit as st
import sys, os, re
sys.path.insert(0, r"D:\Duy\Docs\School\CS114 - Máy học\Project")

import config
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.model     import TLearner
from src.conformal import ConformalUplift

# ─────────────────────────────────────────────────────────────────────────────
#  Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Uplift Predictor — CS114",
    page_icon="📧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
#  Cached loaders
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    out = {}
    for camp in ["mens", "womens"]:
        enc = joblib.load(os.path.join(config.ARTIFACTS, f"encoder_{camp}.joblib"))
        tl  = TLearner.load(os.path.join(config.ARTIFACTS, f"tlearner_{camp}.joblib"))
        confs = {}
        for alpha in [0.10, 0.05]:
            c = ConformalUplift(tl, alpha=alpha)
            q = joblib.load(
                os.path.join(config.ARTIFACTS,
                             f"conformal_{camp}_alpha{int(alpha*100)}.joblib")
            )
            c.q_hat = q["q_hat"]
            confs[alpha] = c
        out[camp] = {"enc": enc, "tl": tl, "confs": confs}
    return out

@st.cache_data
def load_results():
    m = pd.read_csv(os.path.join(config.RESULTS, "test_results_mens.csv"))
    w = pd.read_csv(os.path.join(config.RESULTS, "test_results_womens.csv"))
    return m, w

@st.cache_data
def load_raw():
    from sklift.datasets import fetch_hillstrom
    X, y, t = fetch_hillstrom(target_col="spend", return_X_y_t=True)
    df = X.copy(); df["spend"] = y.values; df["segment"] = t.values
    return df

MODELS               = load_models()
mens_res, womens_res = load_results()

# ─────────────────────────────────────────────────────────────────────────────
#  Category lists from the fitted encoder
# ─────────────────────────────────────────────────────────────────────────────
enc0 = MODELS["mens"]["enc"]

def _seg_key(s):
    nums = re.findall(r"\d+", s.replace(",", ""))
    return int(nums[0]) if nums else 0

HIST_SEG_CATS = sorted(enc0.categories_[0].tolist(), key=_seg_key)
ZIP_CATS      = enc0.categories_[1].tolist()
CHAN_CATS      = enc0.categories_[2].tolist()

# ─────────────────────────────────────────────────────────────────────────────
#  Prediction helper
# ─────────────────────────────────────────────────────────────────────────────
def predict(customer: dict, campaign: str, alpha: float):
    enc  = MODELS[campaign]["enc"]
    tl   = MODELS[campaign]["tl"]
    conf = MODELS[campaign]["confs"][alpha]

    cat_cols = ["history_segment", "zip_code", "channel"]
    num_cols = ["recency", "history", "mens", "womens", "newbie"]
    df = pd.DataFrame([customer])[num_cols + cat_cols]
    df[cat_cols] = enc.transform(df[cat_cols])
    X = df.values.astype(float)

    lo, hi = conf.predict_interval(X)
    ite    = tl.predict_ite(X)
    return float(ite[0]), float(lo[0]), float(hi[0])

# ─────────────────────────────────────────────────────────────────────────────
#  Session-state defaults
# ─────────────────────────────────────────────────────────────────────────────
DEFAULTS = dict(
    recency=3, history=200.0,
    mens_flag=True, womens_flag=False, newbie_flag=False,
    history_segment="2) $100 - $200",
    zip_code="Urban", channel="Web",
)
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ─────────────────────────────────────────────────────────────────────────────
#  Sidebar
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("📧 Customer Profile")
    st.caption("Điều chỉnh thông tin để xem dự đoán uplift theo thời gian thực.")

    # ── Quick-load buttons ────────────────────────────────────────────────────
    st.markdown("**Quick load**")
    c1, c2, c3 = st.columns(3)

    if c1.button("🎲 Ngẫu nhiên", use_container_width=True):
        row = load_raw().sample(1, random_state=None).iloc[0]
        hist_seg = str(row["history_segment"])
        zip_val  = str(row["zip_code"])
        chan_val  = str(row["channel"])
        # Fall back to default if value not in encoder
        hist_seg = hist_seg if hist_seg in HIST_SEG_CATS else HIST_SEG_CATS[1]
        zip_val  = zip_val  if zip_val  in ZIP_CATS      else ZIP_CATS[0]
        chan_val  = chan_val  if chan_val  in CHAN_CATS      else CHAN_CATS[0]
        st.session_state.update(dict(
            recency          = max(1, min(12, int(row["recency"]))),
            history          = min(9000.0, float(row["history"])),
            mens_flag        = bool(row["mens"]),
            womens_flag      = bool(row["womens"]),
            newbie_flag      = bool(row["newbie"]),
            history_segment  = hist_seg,
            zip_code         = zip_val,
            channel          = chan_val,
        ))
        st.rerun()

    if c2.button("⭐ Loyal", use_container_width=True):
        st.session_state.update(dict(
            recency=1, history=600.0,
            mens_flag=True, womens_flag=True, newbie_flag=False,
            history_segment="5) $500 - $750",
            zip_code="Urban", channel="Multichannel",
        ))
        st.rerun()

    if c3.button("🆕 New", use_container_width=True):
        st.session_state.update(dict(
            recency=1, history=45.0,
            mens_flag=False, womens_flag=False, newbie_flag=True,
            history_segment="1) $0 - $100",
            zip_code="Rural", channel="Web",
        ))
        st.rerun()

    st.divider()

    # ── Feature inputs ────────────────────────────────────────────────────────
    st.slider("Recency (months since last purchase)", 1, 12, key="recency")
    st.number_input("History (total $ spent historically)",
                    min_value=0.0, max_value=9000.0, step=10.0, key="history")

    fa, fb, fc = st.columns(3)
    fa.checkbox("Mens buyer",   key="mens_flag")
    fb.checkbox("Womens buyer", key="womens_flag")
    fc.checkbox("Newbie",       key="newbie_flag")

    st.selectbox("History Segment", HIST_SEG_CATS, key="history_segment")
    st.selectbox("ZIP Zone",        ZIP_CATS,       key="zip_code")
    st.selectbox("Channel",         CHAN_CATS,       key="channel")

    st.divider()
    alpha = st.radio(
        "Confidence level",
        [0.10, 0.05],
        format_func=lambda a: f"{int((1-a)*100)}%  (α={a})",
        key="alpha",
    )
    st.caption(f"q̂ mens = ${MODELS['mens']['confs'][alpha].q_hat:.2f}  "
               f"| q̂ womens = ${MODELS['womens']['confs'][alpha].q_hat:.2f}")

# ─────────────────────────────────────────────────────────────────────────────
#  Build customer dict from current state
# ─────────────────────────────────────────────────────────────────────────────
customer = dict(
    recency          = st.session_state["recency"],
    history          = st.session_state["history"],
    mens             = int(st.session_state["mens_flag"]),
    womens           = int(st.session_state["womens_flag"]),
    newbie           = int(st.session_state["newbie_flag"]),
    history_segment  = st.session_state["history_segment"],
    zip_code         = st.session_state["zip_code"],
    channel          = st.session_state["channel"],
)

# ─────────────────────────────────────────────────────────────────────────────
#  Header
# ─────────────────────────────────────────────────────────────────────────────
st.title("📧 Uplift Predictor")
st.caption("Individual Treatment Effect (ITE) + Conformal Prediction Interval — Hillstrom MineThatData")

with st.expander("👤 Thông tin khách hàng đang xem", expanded=False):
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Recency",  f"{customer['recency']} tháng")
    r2.metric("History",  f"${customer['history']:,.0f}")
    r3.metric("Segment",  customer["history_segment"])
    r4.metric("Channel",  customer["channel"])
    r5, r6, r7 = st.columns(3)
    r5.metric("ZIP Zone", customer["zip_code"])
    r6.metric("Mens buyer",   "Có" if customer["mens"]   else "Không")
    r7.metric("Womens buyer", "Có" if customer["womens"] else "Không")

st.markdown("---")

# ─────────────────────────────────────────────────────────────────────────────
#  Two-campaign result cards
# ─────────────────────────────────────────────────────────────────────────────
CAMP_LABEL  = {"mens": "Men's E-Mail 👔", "womens": "Women's E-Mail 👗"}
CAMP_EMOJI  = {"mens": "👔", "womens": "👗"}
TEST_RES    = {"mens": mens_res, "womens": womens_res}
DEC_COLOR   = {"TARGET": "#1D9E75", "SKIP": "#E24B4A", "UNCERTAIN": "#EF9F27"}
DEC_EMOJI   = {"TARGET": "✅", "SKIP": "🚫", "UNCERTAIN": "⚠️"}

col_m, col_w = st.columns(2, gap="large")
cols_map = {"mens": col_m, "womens": col_w}

results = {}
for camp in ["mens", "womens"]:
    ite, lo, hi = predict(customer, camp, alpha)
    decision = "TARGET" if lo > 0 else ("SKIP" if hi < 0 else "UNCERTAIN")
    test_ite  = TEST_RES[camp]["ite_pred_t"].values
    pct       = float(np.mean(test_ite <= ite) * 100)
    results[camp] = (ite, lo, hi, decision, pct)

for camp in ["mens", "womens"]:
    ite, lo, hi, decision, pct = results[camp]
    color = DEC_COLOR[decision]

    with cols_map[camp]:
        st.subheader(CAMP_LABEL[camp])

        # Decision badge
        st.markdown(
            f'<div style="background:{color};color:white;padding:12px 0;'
            f'border-radius:10px;font-size:1.5em;font-weight:700;text-align:center;">'
            f'{DEC_EMOJI[decision]}&nbsp; {decision}</div>',
            unsafe_allow_html=True,
        )
        st.write("")

        # Key metrics
        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted ITE", f"${ite:+.2f}")
        m2.metric("Lower bound",   f"${lo:+.2f}")
        m3.metric("Upper bound",   f"${hi:+.2f}")

        st.caption(
            f"Khách hàng này có uplift cao hơn **{pct:.0f}%** test set "
            f"({int((1-alpha)*100)}% interval = [{lo:+.2f}, {hi:+.2f}])"
        )

        # ── Interval bar chart ────────────────────────────────────────────────
        pad   = max(abs(hi - lo) * 0.3, 2.0)
        x_min = min(lo, -1.0) - pad
        x_max = max(hi,  1.0) + pad

        fig, ax = plt.subplots(figsize=(6, 1.6))
        fig.patch.set_facecolor("#f8f9fb")
        ax.set_facecolor("#f8f9fb")

        # Interval fill
        ax.barh(0, hi - lo, left=lo, height=0.55,
                color=color, alpha=0.20, zorder=2)
        # Interval edges
        for x in [lo, hi]:
            ax.plot([x, x], [-0.28, 0.28], color=color, lw=2.5, zorder=4)
        # Connecting line
        ax.plot([lo, hi], [0, 0], color=color, lw=1.5, alpha=0.5, zorder=3)
        # ITE diamond
        ax.scatter([ite], [0], color=color, s=160, zorder=5,
                   marker="D", edgecolors="white", linewidths=1.0)
        # Zero line
        ax.axvline(0, color="#555", lw=1.5, ls="--", alpha=0.7, zorder=1)

        # Labels
        ax.text(lo, -0.42, f"${lo:+.1f}", ha="center", va="top",
                fontsize=8, color=color, fontweight="bold")
        ax.text(hi, -0.42, f"${hi:+.1f}", ha="center", va="top",
                fontsize=8, color=color, fontweight="bold")
        ax.text(ite, 0.40, f"ITE ${ite:+.2f}", ha="center", va="bottom",
                fontsize=8.5, color=color, fontweight="bold")
        ax.text(0, -0.42, "$0", ha="center", va="top",
                fontsize=7.5, color="#555")

        ax.set_xlim(x_min, x_max)
        ax.set_ylim(-0.75, 0.75)
        ax.set_yticks([])
        ax.set_xticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

        plt.tight_layout(pad=0.3)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

# ─────────────────────────────────────────────────────────────────────────────
#  Population distribution
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.subheader("📊 Vị trí khách hàng trong tổng thể")

fig2, axes = plt.subplots(1, 2, figsize=(14, 3.8))
fig2.patch.set_facecolor("#f8f9fb")

for ax, camp in zip(axes, ["mens", "womens"]):
    ite, lo, hi, decision, pct = results[camp]
    dist   = TEST_RES[camp]["ite_pred_t"].values
    color  = DEC_COLOR[decision]

    ax.set_facecolor("#f8f9fb")
    ax.hist(dist, bins=80, color="steelblue", alpha=0.55, edgecolor="none", zorder=2)
    ax.axvline(ite, color=color, lw=2.5, zorder=5,
               label=f"Khách này: ${ite:+.2f}  ({pct:.0f}th pct)")
    ax.axvline(0,   color="#444", lw=1.2, ls="--", alpha=0.6, zorder=3,
               label="ITE = 0")

    # Shade interval on histogram
    ax.axvspan(lo, hi, alpha=0.12, color=color, zorder=1)

    ax.set_title(CAMP_LABEL[camp], fontsize=11, fontweight="bold")
    ax.set_xlabel("Predicted ITE ($)", fontsize=9)
    ax.set_ylabel("Số lượng khách", fontsize=9)
    ax.legend(fontsize=8.5)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

fig2.suptitle("Phân phối ITE trên test set (T-Learner)",
              fontsize=12, fontweight="bold", y=1.02)
plt.tight_layout()
st.pyplot(fig2, use_container_width=True)
plt.close(fig2)

# ─────────────────────────────────────────────────────────────────────────────
#  Targeting summary table
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.subheader("📋 Tổng kết toàn bộ test set")

import json
with open(os.path.join(config.RESULTS, "metrics.json")) as f:
    metrics = json.load(f)

rows = []
for camp in ["mens", "womens"]:
    m = metrics[camp]
    d = m["decisions"]
    total = m["n_test"]
    rows.append({
        "Campaign":       CAMP_LABEL[camp],
        "Test size":      f"{total:,}",
        "AUUC (T-learner)": f"{m['auuc_tlearner']:.4f}",
        "Coverage @90%":  f"{m['coverage_90']*100:.2f}%",
        "Coverage @95%":  f"{m['coverage_95']*100:.2f}%",
        "Width @90%":     f"${m['mean_width_90']:.2f}",
        "✅ Target":       f"{d.get('target',0):,}  ({d.get('target',0)/total*100:.1f}%)",
        "⚠️ Uncertain":   f"{d.get('uncertain',0):,}  ({d.get('uncertain',0)/total*100:.1f}%)",
        "🚫 Skip":         f"{d.get('skip',0):,}  ({d.get('skip',0)/total*100:.1f}%)",
    })

st.dataframe(pd.DataFrame(rows).set_index("Campaign"), use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
#  Footer
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption(
    "CS114 — Máy học  |  Conformal Prediction for Uplift Modeling  "
    "|  Hillstrom MineThatData Dataset  |  "
    "Model: LightGBM T-Learner + Split Conformal"
)
