# %% [markdown]
# # Trustworthy Machine Learning for Handwritten Digit Recognition
# **Independent professional development project | Riny Nurhajati**
#
# Research question: Can a reproducible classifier recognize handwritten digits reliably, and what happens when inputs shift or become noisy?
# This proof of concept is independent of the TI236 telecommunications churn coursework. Code and documentation were AI-assisted; review and reproduce before claiming personal proficiency. No production use.
# %% [markdown]
# ## 1. Setup and data provenance
# Run all cells in order in Google Colab (CPU). No dataset upload or external API needed. We use the scikit-learn bundled subset of UCI Optical Recognition of Handwritten Digits (1,797 images, 8×8). The subset was originally the UCI test partition; this project creates a new internal train/holdout split, not an official UCI benchmark.
# %%
import os, sys, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, classification_report, ConfusionMatrixDisplay
from sklearn.base import clone
SEED = 42
OUT = Path("results")
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
def savefig(name):
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=160, bbox_inches="tight")
    plt.show()
    plt.close()
print("Python", sys.version.split()[0], "| sklearn", sklearn.__version__, "| numpy", np.__version__, "| pandas", pd.__version__)
digits = load_digits()
X, y = digits.data.copy(), digits.target.copy()
assert X.shape == (1797, 64) and np.isfinite(X).all()
assert (X >= 0).all() and (X <= 16).all() and set(y) == set(range(10))
hashes = np.array([hashlib.sha256(row.astype("<f8").tobytes()).hexdigest() for row in X])
duplicates = len(X) - len(set(hashes))
# Exact duplicates would require grouping or deduplication before split. Fail closed.
assert duplicates == 0, "Duplicate images detected: revise split by group."
fingerprint = hashlib.sha256(X.astype("<f8").tobytes() + y.astype("<i8").tobytes()).hexdigest()
print("Data shape:", X.shape, "| missing:", np.isnan(X).sum(), "| exact duplicate images:", duplicates)
print("Dataset SHA256:", fingerprint)
# %% [markdown]
# ## 2. Split and training-only exploratory analysis
# Stratified 80/20 split before preprocessing. No image pixels are removed merely for being bright/dark; 0–16 is a valid range. The target is separate from X. EDA, model comparison and review cutoff use training data only. Writer IDs are not available, so writer-level independence cannot be established.
# %%
tr, te = train_test_split(np.arange(len(y)), test_size=.2, stratify=y, random_state=SEED)
Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
assert not set(tr) & set(te)
assert not set(hashes[tr]) & set(hashes[te])
pd.DataFrame({"row_id": np.arange(len(y)), "partition": np.where(np.isin(np.arange(len(y)), tr), "train", "holdout")}).to_csv(OUT/"split_manifest.csv", index=False)
print("Train:", len(tr), "| holdout:", len(te))
print(pd.Series(ytr).value_counts().sort_index().to_string())
fig, ax = plt.subplots(2,5,figsize=(9,4))
for k,a in enumerate(ax.flat):
    a.imshow(Xtr[np.flatnonzero(ytr==k)[0]].reshape(8,8), cmap="gray_r", vmin=0, vmax=16)
    a.set_title(f"Digit {k}"); a.axis("off")
fig.suptitle("Training examples: 8×8 pixel images", fontsize=14)
savefig("01_training_examples.png")
plt.figure(figsize=(7,3)); plt.bar(range(10), np.bincount(ytr), color="#167f83")
plt.xticks(range(10)); plt.ylabel("Training images"); plt.xlabel("Digit")
plt.title("Training class distribution"); savefig("02_class_balance.png")
# %% [markdown]
# ## 3. Predefined evaluation design
# Compare fixed configurations using stratified 5-fold CV on training only; choose highest mean macro F1 (alphabetical tie-break). Macro F1 weights each digit equally. StandardScaler is inside pipelines and learns only fold training statistics. DummyClassifier is the majority baseline. No hyperparameter search.
# %%
models = {
    "Dummy": Pipeline([("model", DummyClassifier(strategy="most_frequent"))]),
    "Logistic regression": Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(max_iter=2000, random_state=SEED))]),
    "Random forest": Pipeline([("model", RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=1))]),
    "RBF SVM": Pipeline([("scale", StandardScaler()), ("model", SVC(C=5, probability=True, random_state=SEED))]),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
foldrows=[]
for name,model in models.items():
    scores = cross_validate(model, Xtr, ytr, cv=cv, scoring={"accuracy":"accuracy","macro_f1":"f1_macro"}, error_score="raise")
    for i,(acc,f1) in enumerate(zip(scores["test_accuracy"], scores["test_macro_f1"]),1):
        foldrows.append({"model":name,"fold":i,"accuracy":acc,"macro_f1":f1})
folds=pd.DataFrame(foldrows)
folds.to_csv(OUT/"cv_folds.csv",index=False)
summary=folds.groupby("model").agg(accuracy_mean=("accuracy","mean"),macro_f1_mean=("macro_f1","mean"),macro_f1_sd=("macro_f1","std")).reset_index().sort_values(["macro_f1_mean","model"],ascending=[False,True])
summary.to_csv(OUT/"cv_summary.csv",index=False)
print(summary.to_string(index=False,float_format=lambda x:f"{x:.4f}"))
winner=summary.iloc[0]["model"]
print("Selected:",winner)
plt.figure(figsize=(8,3.5))
plt.barh(summary.model[::-1],summary.macro_f1_mean[::-1],xerr=summary.macro_f1_sd[::-1],color="#167f83",capsize=3)
plt.xlim(0,1.05); plt.xlabel("Mean macro F1 (± sample SD)"); plt.title("Training-only stratified five-fold CV")
savefig("03_cv_comparison.png")
# %% [markdown]
# ## 4. Governance: define review cutoff using out-of-fold predictions
# For the selected model, use the probability of its predicted class as a confidence proxy (not a validated probability of correctness). Select cutoff from fixed grid 0.50–0.99 with at least 80% OOF coverage; maximize accepted accuracy, then coverage, then lower cutoff. A fallback cutoff 0 allows all predictions. Rejection routes to a human, not a silent failure. No holdout access in policy selection. OOF policy metrics are exploratory because model selection uses the same folds.
# %%
oof_pred=cross_val_predict(models[winner],Xtr,ytr,cv=cv,method="predict")
oof_proba=cross_val_predict(models[winner],Xtr,ytr,cv=cv,method="predict_proba")
oof_conf=oof_proba[np.arange(len(ytr)),oof_pred]
def selective(ytrue,pred,confidence,threshold):
    keep=confidence>=threshold
    return {"coverage":float(keep.mean()),"accepted_accuracy":float(accuracy_score(ytrue[keep],pred[keep])) if keep.any() else np.nan,
            "accepted":int(keep.sum()),"review":int((~keep).sum()),"accepted_errors":int((pred[keep]!=ytrue[keep]).sum())}
policy=pd.DataFrame([{"threshold":float(t),**selective(ytr,oof_pred,oof_conf,t)} for t in [0.,*np.linspace(.5,.99,50)]])
eligible=policy[policy.coverage>=.80].sort_values(["accepted_accuracy","coverage","threshold"],ascending=[False,False,True])
cutoff=float(eligible.iloc[0].threshold)
policy.to_csv(OUT/"oof_review_policy.csv",index=False)
print("Locked review cutoff:",round(cutoff,3), "| OOF:",selective(ytr,oof_pred,oof_conf,cutoff))
# %% [markdown]
# ## 5. Locked model: held-out evaluation
# Fit only on training. Do not revise model or cutoff after seeing these results. The holdout is an internal estimate, not independent writer validation.
# %%
final=clone(models[winner]).fit(Xtr,ytr)
def predict_with_confidence(data):
    pred=final.predict(data)
    proba=final.predict_proba(data)
    return pred,proba[np.arange(len(data)),pred]
pred,conf=predict_with_confidence(Xte)
metrics={"accuracy":float(accuracy_score(yte,pred)),"macro_f1":float(f1_score(yte,pred,average="macro")),**selective(yte,pred,conf,cutoff)}
print("Holdout:",metrics)
cr=pd.DataFrame(classification_report(yte,pred,output_dict=True,zero_division=0)).T
print(cr.to_string(float_format=lambda x:f"{x:.4f}"))
cr.to_csv(OUT/"classification_report.csv")
pd.DataFrame({"row_id":te,"actual":yte,"predicted":pred,"confidence":conf,"human_review":conf<cutoff}).to_csv(OUT/"holdout_predictions.csv",index=False)
fig,ax=plt.subplots(figsize=(7.2,6))
ConfusionMatrixDisplay.from_predictions(yte,pred,ax=ax,cmap="Blues",colorbar=False)
ax.set_title("Locked model | clean holdout")
savefig("04_confusion_matrix.png")
# %% [markdown]
# ## 6. Explainable AI: grouped permutation and local occlusion
# Jointly shuffle each non-overlapping 2×2 pixel region across holdout images, repeat 8 times and measure macro F1 loss. Regions preserve within-patch texture but destroy spatial consistency. Negative importance is possible; correlated regions can mask importance. This is model reliance, not causality. Use the first holdout example (not cherry-picked) and set each patch to black; observe change in confidence for the ORIGINAL predicted class. These diagnostics are post-lock, not tuning inputs.
# %%
regions=[(r,c,np.array([8*i+j for i in range(r,r+2) for j in range(c,c+2)])) for r in range(0,8,2) for c in range(0,8,2)]
rng=np.random.default_rng(SEED)
base=metrics["macro_f1"]
importance=[]
for r,c,idx in regions:
    losses=[]
    for rep in range(8):
        altered=Xte.copy()
        altered[:,idx]=Xte[rng.permutation(len(Xte))][:,idx]
        losses.append(base-f1_score(yte,final.predict(altered),average="macro"))
    importance.append({"row":r,"col":c,"mean_f1_drop":np.mean(losses),"sd":np.std(losses,ddof=1)})
imp=pd.DataFrame(importance); imp.to_csv(OUT/"grouped_permutation.csv",index=False)
print(imp.sort_values("mean_f1_drop",ascending=False).head().to_string(index=False))
image=Xte[0:1]; label=int(pred[0]); original=float(final.predict_proba(image)[0,label])
local=[]
for r,c,idx in regions:
    altered=image.copy(); altered[:,idx]=0
    local.append(original-float(final.predict_proba(altered)[0,label]))
local_df=imp[["row","col"]].copy(); local_df["confidence_drop"]=local
local_df.to_csv(OUT/"local_occlusion.csv",index=False)
fig,ax=plt.subplots(1,3,figsize=(11,3.5))
im=ax[0].imshow(imp.mean_f1_drop.to_numpy().reshape(4,4),cmap="coolwarm",vmin=-max(abs(imp.mean_f1_drop)),vmax=max(abs(imp.mean_f1_drop)))
ax[0].set_title("Global: macro F1 drop"); fig.colorbar(im,ax=ax[0],fraction=.046)
ax[1].imshow(image.reshape(8,8),cmap="gray_r",vmin=0,vmax=16)
ax[1].set_title(f"Actual {yte[0]} | predicted {label}")
v=max(max(abs(np.array(local))),1e-9)
im=ax[2].imshow(np.array(local).reshape(4,4),cmap="coolwarm",vmin=-v,vmax=v)
ax[2].set_title("Local: confidence drop");fig.colorbar(im,ax=ax[2],fraction=.046)
for a in ax: a.set_xticks([]);a.set_yticks([])
savefig("05_explainability.png")
# %% [markdown]
# ## 7. Robustness under simulated input shift
# Predefined stress cases: additive Gaussian noise (SD 3 pixel-intensity units, clipped to 0–16) and one-pixel right translation with zero padding. These are paired perturbations of the same holdout, not independent data or evidence of real-world scanner performance.
# %%
rng=np.random.default_rng(SEED)
noise=np.clip(Xte+rng.normal(0,3,Xte.shape),0,16)
shift=np.zeros_like(Xte.reshape(-1,8,8)); shift[:,:,1:]=Xte.reshape(-1,8,8)[:,:,:-1]; shift=shift.reshape(-1,64)
rows=[]
for name,data in {"Clean":Xte,"Gaussian noise (SD=3)":noise,"Right shift (1 pixel)":shift}.items():
    p,c=predict_with_confidence(data)
    rows.append({"scenario":name,"accuracy":accuracy_score(yte,p),"macro_f1":f1_score(yte,p,average="macro"),**selective(yte,p,c,cutoff)})
stress=pd.DataFrame(rows);stress.to_csv(OUT/"stress_test.csv",index=False)
print(stress.to_string(index=False,float_format=lambda x:f"{x:.4f}"))
fig,ax=plt.subplots(figsize=(8,4))
x=np.arange(len(stress)); w=.25
for i,(col,label,color) in enumerate([("macro_f1","Macro F1","#167f83"),("coverage","Coverage","#5078ad"),("accepted_accuracy","Accepted accuracy","#c28743")]):
    bars=ax.bar(x+(i-1)*w,stress[col],width=w,label=label,color=color)
    for j,(bar,val) in enumerate(zip(bars,stress[col])):
        note="N/A" if pd.isna(val) else f"{val:.0%}"
        if col=="accepted_accuracy" and pd.notna(val): note+=f"\n(n={stress.accepted.iloc[j]})"
        ax.text(bar.get_x()+bar.get_width()/2, max(0,float(val))+.025 if pd.notna(val) else .025,note,ha="center",va="bottom",fontsize=8)
ax.set_ylim(0,1.18); ax.set_xticks(x,stress.scenario); ax.legend(loc="upper center",bbox_to_anchor=(.5,-.13),ncol=3,frameon=False,fontsize=9); ax.set_title("Stress results | same locked model and cutoff")
savefig("06_robustness.png")
# %% [markdown]
# ## 8. Governance release decision and reproducibility
# Illustrative pilot gates fixed as: clean macro F1 ≥0.95, clean review coverage ≥0.80, accepted accuracy ≥0.99, worst stress macro F1 ≥0.85. Gates are demonstration criteria, not contractual standards. Even passing does not authorize deployment; external writer/device validation and calibrated confidence are required. Fail any gate: keep offline, investigate and revalidate on a new independent holdout.
# %%
gates={"clean_macro_f1_at_least_0.95":metrics["macro_f1"]>=.95,
       "clean_coverage_at_least_0.80":metrics["coverage"]>=.80,
       "clean_accepted_accuracy_at_least_0.99":metrics["accepted_accuracy"]>=.99,
       "worst_stress_macro_f1_at_least_0.85":float(stress.macro_f1.min())>=.85}
result={"seed":SEED,"dataset_sha256":fingerprint,"n_train":len(tr),"n_holdout":len(te),"exact_duplicates":duplicates,"selected_model":winner,"cutoff":cutoff,"holdout":metrics,"gates":{k:bool(v) for k,v in gates.items()},"release":"OFFLINE ONLY — external validation required","versions":{"python":sys.version.split()[0],"sklearn":sklearn.__version__,"numpy":np.__version__,"pandas":pd.__version__}}
(OUT/"run_manifest.json").write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
# %% [markdown]
# ## 9. Limitations and next steps
# No writer IDs, demographic attributes, scanner metadata, or representative deployment data. Random holdout may share handwriting styles with training. No fairness claim, calibration claim, production readiness claim, or causal interpretation. Review system is a simulation, not a measured workflow. Monitor coverage, accepted error rate, per-class recall, input quality, and drift against independently labeled samples; require review signoff before retraining/release.
#
# Sources: [scikit-learn load_digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html), [UCI dataset](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits), [leakage guidance](https://scikit-learn.org/stable/common_pitfalls.html), [permutation importance](https://scikit-learn.org/stable/modules/permutation_importance.html). 
