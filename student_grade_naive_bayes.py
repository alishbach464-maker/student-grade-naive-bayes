# %% [markdown]
# # Predicting Student Grade Bands with Naive Bayes
# **Author:** Alishba Shahid · Gaussian Naive Bayes on 1,000 students (`student_performance.xlsx`).
#
# **Goal:** predict a student's grade band from lifestyle and background features, and evaluate it honestly.
#
# **Important:** `Grade` is calculated from `Average_Score`, which is the mean of the four subject scores. Using any score column as a feature leaks the answer, so the main model uses lifestyle and background features only. A leaky model is shown at the end for comparison.

# %%
import pandas as pd, numpy as np, matplotlib

import matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import GaussianNB
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.inspection import permutation_importance
RS = 42
df = pd.read_excel("student_performance.xlsx")
print(df.shape); print(df.isna().sum().sum(), "missing values")

# %% [markdown]
# ## 1. Target: grade bands
# Only 4 students have an F, too few to learn from, so D and F are merged into one class, "D or below".

# %%
df["Grade_Band"] = df["Grade"].replace({"F": "D or below", "D": "D or below"})
order = ["A", "B", "C", "D or below"]
print(df["Grade_Band"].value_counts().reindex(order))

# %% [markdown]
# ## 2. Check for leakage
# Grade bands map directly onto Average_Score ranges, so score columns must not be features.

# %%
print(df.groupby("Grade")["Average_Score"].agg(["min", "max"]))
score_cols = ["Math_Score", "Science_Score", "Language_Score", "History_Score", "Average_Score"]
num = ["Age", "Study_Hours_Per_Day", "Sleep_Hours_Per_Day", "Attendance_Rate", "Stress_Level"]
cat = ["Gender", "Major", "Living_Area", "Parent_Education", "Scholarship_Status", "Part_Time_Job",
       "Extracurricular_Activities", "Internet_Access", "Exam_Proximity"]
X, y = df[num + cat], df["Grade_Band"]

# %% [markdown]
# ## 3. Model: Gaussian Naive Bayes in a pipeline
# Numeric features are scaled; categorical features are one-hot encoded. The split is 80/20, stratified, so the test set is 200 students.

# %%
def make(nf, cf, vs=1e-9):
    pre = ColumnTransformer([("n", StandardScaler(), nf), ("c", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cf)])
    return Pipeline([("pre", pre), ("nb", GaussianNB(var_smoothing=vs))])
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RS)
print("train", len(Xtr), "test", len(Xte))
# %% [markdown]
# **Tuning `var_smoothing`.** With one-hot columns, a small class can have a category that never appears, giving a variance near zero and extreme likelihoods. Some cross-validation folds collapsed to about 30% accuracy with the default setting. `var_smoothing` is tuned on the training set only (5x3 repeated CV), never on the test set.

# %%
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold
grid = GridSearchCV(make(num, cat), {"nb__var_smoothing": [1e-9, 1e-3, 1e-2, 1e-1, 0.3, 1.0]},
                    cv=RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=RS), scoring="accuracy").fit(Xtr, ytr)
best_vs = grid.best_params_["nb__var_smoothing"]
print("best var_smoothing:", best_vs, "| CV accuracy:", round(grid.best_score_, 3))
model = make(num, cat, best_vs).fit(Xtr, ytr)
pred = model.predict(Xte)
base = DummyClassifier(strategy="most_frequent").fit(Xtr, ytr)
res = {"accuracy": accuracy_score(yte, pred), "macro_f1": f1_score(yte, pred, average="macro"),
       "weighted_f1": f1_score(yte, pred, average="weighted"), "baseline_accuracy": accuracy_score(yte, base.predict(Xte))}
cv = cross_val_score(make(num, cat, best_vs), X, y, cv=RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=RS), scoring="accuracy")
res["cv_mean"], res["cv_std"] = cv.mean(), cv.std()
print({k: round(v, 3) for k, v in res.items()})
print(classification_report(yte, pred, labels=order, zero_division=0))

# %% [markdown]
# ## 4. Confusion matrix and feature importance

# %%
fig, ax = plt.subplots(figsize=(5.5, 4.5))
ConfusionMatrixDisplay(confusion_matrix(yte, pred, labels=order), display_labels=order).plot(ax=ax, cmap="Blues", colorbar=False)
ax.set_title("Confusion matrix (test set, 200 students)"); plt.tight_layout(); plt.savefig("confusion_matrix.png", dpi=150); plt.close()
pi = permutation_importance(model, Xte, yte, n_repeats=20, random_state=RS, scoring="accuracy")
imp = pd.Series(pi.importances_mean, index=num + cat).sort_values()
fig, ax = plt.subplots(figsize=(6.5, 5)); imp.plot.barh(ax=ax, color="#14284B")
ax.set_xlabel("Drop in accuracy when shuffled"); ax.set_title("Permutation importance"); plt.tight_layout(); plt.savefig("feature_importance.png", dpi=150); plt.close()
print(imp.sort_values(ascending=False).head(6).round(3))

# %% [markdown]
# ## 5. Leakage demonstration
# Adding the score columns shows how misleading a leaky model would be.

# %%
leak = make(num + score_cols, cat, best_vs).fit(Xtr.join(df[score_cols]), ytr)
leak_acc = accuracy_score(yte, leak.predict(Xte.join(df[score_cols])))
print("accuracy WITH score columns (leaky):", round(leak_acc, 3))

# %% [markdown]
# ## 6. Conclusions
# - On unseen students the model reaches about 71% accuracy (72% in repeated cross-validation), against 47% for always guessing the most common grade.
# - Study hours per day is by far the most useful feature. Sleep, parent education, attendance and stress add little.
# - The small classes are hard: the model finds only 41% of A students and 8% of "D or below" students. Overall accuracy hides this, so macro F1 (0.55) is the fairer summary.
# - Adding the score columns would push accuracy to about 97%, but that would be leakage, not skill.
# - Limitations: Gaussian Naive Bayes assumes independent, roughly normal features, and one-hot columns break the normal assumption. Next steps: try `CategoricalNB` for the categorical columns, class weights or resampling for the rare grades, and compare against logistic regression.
