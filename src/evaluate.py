import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def auuc_score(y, treatment, ite_pred):
    df = pd.DataFrame({"y": y, "t": treatment, "ite": ite_pred})
    df = df.sort_values("ite", ascending=False).reset_index(drop=True)
    n  = len(df)
    curve = []
    for i in range(1, n + 1):
        top = df.iloc[:i]
        t_m = top[top["t"]==1]["y"].mean() if len(top[top["t"]==1]) > 0 else 0
        c_m = top[top["t"]==0]["y"].mean() if len(top[top["t"]==0]) > 0 else 0
        curve.append(t_m - c_m)
    treated = df[df["t"]==1]; control = df[df["t"]==0]
    random_auuc = (treated["y"].mean() - control["y"].mean()) / 2
    return float(np.mean(curve) - random_auuc)


def empirical_coverage(y_actual, t_actual, lower, upper):
    from src.conformal import pseudo_ite
    pseudo = pseudo_ite(y_actual, t_actual)
    return float(((pseudo >= lower) & (pseudo <= upper)).mean())


def mean_interval_width(lower, upper):
    return float(np.mean(upper - lower))


def targeting_decision(lower, upper):
    return np.where(lower > 0, "target",
           np.where(upper < 0, "skip", "uncertain"))


def plot_interval(ite_pred, lower, upper, y_actual, t_actual, alpha, campaign, save_dir):
    from src.conformal import pseudo_ite
    pseudo = pseudo_ite(y_actual, t_actual)
    idx    = np.argsort(ite_pred)
    x      = np.arange(len(idx))
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.fill_between(x, lower[idx], upper[idx], alpha=0.3, color="steelblue",
                    label=f"{int((1-alpha)*100)}% interval")
    ax.plot(x, ite_pred[idx], color="steelblue", lw=1.2, label="Predicted ITE")
    ax.scatter(x, pseudo[idx], s=1, color="coral", alpha=0.4, label="Pseudo ITE")
    ax.axhline(0, color="black", lw=0.8, ls="--")
    ax.set_xlabel("Samples (sorted by predicted ITE)")
    ax.set_ylabel("ITE (spend USD)")
    ax.set_title(f"{campaign.capitalize()} — Prediction Interval (α={alpha})")
    ax.legend(fontsize=9)
    plt.tight_layout()
    path = os.path.join(save_dir, f"interval_{campaign}_alpha{int(alpha*100)}.png")
    plt.savefig(path, dpi=150); plt.close()
    return path


def plot_uplift_curve(y, treatment, ite_t, ite_s, campaign, save_dir):
    def curve(y, t, ite):
        df = pd.DataFrame({"y": y, "t": t, "ite": ite})
        df = df.sort_values("ite", ascending=False).reset_index(drop=True)
        out = []
        for i in range(1, len(df)+1):
            top = df.iloc[:i]
            out.append((top[top["t"]==1]["y"].mean() if len(top[top["t"]==1])>0 else 0) -
                       (top[top["t"]==0]["y"].mean() if len(top[top["t"]==0])>0 else 0))
        return np.array(out)
    x = np.linspace(0, 1, len(y))
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(x, curve(y, treatment, ite_t), label="T-learner", color="steelblue", lw=2)
    ax.plot(x, curve(y, treatment, ite_s), label="S-learner", color="coral",     lw=2)
    ax.plot(x, np.linspace(curve(y,treatment,ite_t)[0], 0, len(y)),
            label="Random", color="gray", lw=1, ls="--")
    ax.set_xlabel("Fraction targeted"); ax.set_ylabel("Cumulative uplift (USD)")
    ax.set_title(f"{campaign.capitalize()} — Uplift Curve"); ax.legend()
    plt.tight_layout()
    path = os.path.join(save_dir, f"uplift_curve_{campaign}.png")
    plt.savefig(path, dpi=150); plt.close()
    return path


def plot_coverage_bar(coverage_dict, campaign, save_dir):
    labels  = [f"α={a}\n(target {int((1-a)*100)}%)" for a in coverage_dict]
    actuals = [coverage_dict[a]*100 for a in coverage_dict]
    targets = [(1-a)*100 for a in coverage_dict]
    x, w = np.arange(len(labels)), 0.35
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(x-w/2, targets, w, label="Target",   color="lightgray", edgecolor="black")
    ax.bar(x+w/2, actuals, w, label="Empirical", color="steelblue", edgecolor="black")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("Coverage (%)"); ax.set_ylim(70, 105)
    ax.set_title(f"{campaign.capitalize()} — Empirical Coverage"); ax.legend()
    plt.tight_layout()
    path = os.path.join(save_dir, f"coverage_{campaign}.png")
    plt.savefig(path, dpi=150); plt.close()
    return path


def plot_decision_pie(decisions, campaign, save_dir):
    vals   = pd.Series(decisions).value_counts()
    colors = {"target": "#1D9E75", "uncertain": "#EF9F27", "skip": "#E24B4A"}
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.pie(vals.values, labels=vals.index,
           colors=[colors.get(k,"gray") for k in vals.index],
           autopct="%1.1f%%", startangle=90)
    ax.set_title(f"{campaign.capitalize()} — Targeting Decisions (90% interval)")
    plt.tight_layout()
    path = os.path.join(save_dir, f"decisions_{campaign}.png")
    plt.savefig(path, dpi=150); plt.close()
    return path
