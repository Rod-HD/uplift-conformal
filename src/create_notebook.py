import sys, os, json
sys.path.insert(0, r"D:\Duy\Docs\School\CS114 - Máy học\Project")
import config
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(text): return nbf.v4.new_markdown_cell(text)
def code(text): return nbf.v4.new_code_cell(text)

cells += [
    md("# Conformal Prediction for Uplift Modeling\n**Hillstrom MineThatData Dataset** — Men's & Women's Email Campaign\n\nNotebook này load artifacts đã train sẵn và tái tạo toàn bộ phân tích."),
    code("""import sys, os
sys.path.insert(0, r"D:\\Duy\\Docs\\School\\CS114 - Máy học\\Project")
import config, json, numpy as np, pandas as pd, joblib, matplotlib.pyplot as plt
%matplotlib inline
print("Setup OK")"""),

    md("## 1. Load kết quả đã tính sẵn"),
    code("""with open(os.path.join(config.RESULTS, "metrics.json")) as f:
    metrics = json.load(f)

mens_df   = pd.read_csv(os.path.join(config.RESULTS, "test_results_mens.csv"))
womens_df = pd.read_csv(os.path.join(config.RESULTS, "test_results_womens.csv"))

print("Men's campaign — test samples:", len(mens_df))
print("Women's campaign — test samples:", len(womens_df))
print("\\nMetrics summary:")
for camp, m in metrics.items():
    print(f"  {camp}: coverage_90={m['coverage_90']:.4f} | auuc_T={m['auuc_tlearner']:.6f}")
"""),

    md("## 2. Plots — Men's Campaign"),
    code("""from IPython.display import Image, display
import glob

for f in sorted(glob.glob(os.path.join(config.PLOTS, "*mens*.png"))):
    print(os.path.basename(f))
    display(Image(f))
"""),

    md("## 3. Plots — Women's Campaign"),
    code("""for f in sorted(glob.glob(os.path.join(config.PLOTS, "*womens*.png"))):
    print(os.path.basename(f))
    display(Image(f))
"""),

    md("## 4. Demo — Predict interval cho 3 khách hàng mẫu\n\nMinh hoạ cách dùng model đã deploy cho 'người dùng mới'."),
    code("""import numpy as np
from src.conformal import ConformalUplift
from src.model import TLearner
from sklearn.preprocessing import OrdinalEncoder

def predict_for_customer(customer_dict, campaign, alpha=0.10):
    \"\"\"Load deployed model and predict interval for a new customer.\"\"\"
    enc     = joblib.load(os.path.join(config.ARTIFACTS, f"encoder_{campaign}.joblib"))
    tl      = TLearner.load(os.path.join(config.ARTIFACTS, f"tlearner_{campaign}.joblib"))
    conf    = ConformalUplift(tl, alpha=alpha)
    q_data  = joblib.load(os.path.join(config.ARTIFACTS, f"conformal_{campaign}_alpha{int(alpha*100)}.joblib"))
    conf.q_hat = q_data["q_hat"]

    cat_cols = ["history_segment", "zip_code", "channel"]
    num_cols = ["recency", "history", "mens", "womens", "newbie"]
    df = pd.DataFrame([customer_dict])[num_cols + cat_cols]
    df[cat_cols] = enc.transform(df[cat_cols])
    X = df.values.astype(float)

    lo, hi = conf.predict_interval(X)
    ite    = tl.predict_ite(X)
    return float(ite[0]), float(lo[0]), float(hi[0])

customers = {
    "Khach A -- Trung thanh, chi nhieu": {
        "recency":1,"history":561.0,"mens":1,"womens":1,"newbie":0,
        "history_segment":"$500 - $750","zip_code":"Urban","channel":"Multichannel"
    },
    "Khach B -- Trung binh, ngoai o": {
        "recency":7,"history":138.0,"mens":0,"womens":1,"newbie":0,
        "history_segment":"$100 - $200","zip_code":"Suburban","channel":"Phone"
    },
    "Khach C -- Moi, nong thon": {
        "recency":1,"history":46.0,"mens":0,"womens":0,"newbie":1,
        "history_segment":"$0 - $100","zip_code":"Rural","channel":"Web"
    },
}

print("="*65)
print(f"{'Khach hang':<35} {'ITE':>8} {'Lower':>9} {'Upper':>9} {'Quyet dinh'}")
print("="*65)
for name, cust in customers.items():
    for camp in ["mens","womens"]:
        ite, lo, hi = predict_for_customer(cust, camp)
        if lo > 0: dec = "Target"
        elif hi < 0: dec = "Skip"
        else: dec = "Uncertain"
        print(f"  [{camp:6}] {name:<28} ${ite:>6.2f}  [{lo:>6.2f}, {hi:>6.2f}]  {dec}")
print("="*65)
"""),

    md("## 5. Coverage verification\n\nXác nhận empirical coverage đạt ngưỡng tối thiểu."),
    code("""print("Coverage Summary:")
print(f"{'Campaign':<10} {'Coverage @90%':>14} {'Target':>8} {'Coverage @95%':>14} {'Target':>8}")
print("-"*60)
for camp, m in metrics.items():
    c90 = m['coverage_90']
    c95 = m['coverage_95']
    ok90 = "OK" if c90 >= 0.88 else "FAIL"
    ok95 = "OK" if c95 >= 0.93 else "FAIL"
    print(f"{camp:<10} {c90:.4f} {ok90:>6}    >=0.88   {c95:.4f} {ok95:>6}    >=0.93")
"""),
]

nb.cells = cells
nb_path = os.path.join(config.NOTEBOOKS, "uplift_conformal_analysis.ipynb")
with open(nb_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
sys.stdout.buffer.write(b"Notebook saved --> uplift_conformal_analysis.ipynb\n")
