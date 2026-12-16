# Predicting Student Grade Bands with Naive Bayes

Gaussian Naive Bayes in Python (scikit-learn) that predicts a student's grade band (A, B, C, or D or below) from lifestyle and background features. Dataset: 1,000 students, `data/student_performance.xlsx`.

## Why this project avoids leakage
`Grade` is calculated from `Average_Score`, which is the mean of four subject scores. Using any score column as a feature gives the model the answer. The main model uses only lifestyle and background features (study hours, sleep, attendance, stress, major, parent education and similar). The notebook also shows a leaky model (about 97% accuracy) to demonstrate why that number is meaningless.

## Method
- Merged D and F into "D or below" (only 4 students had an F).
- Stratified 80/20 split (800 train, 200 test), `random_state=42`.
- Pipeline: scale numeric columns, one-hot encode categorical columns, `GaussianNB`.
- Tuned `var_smoothing` on the training set only (repeated 5-fold CV). The default setting made some folds collapse to about 30% accuracy.

## Results (200 test students)
| Metric | Value |
|---|---|
| Accuracy | 71.5% |
| Macro F1 | 0.55 |
| Weighted F1 | 0.70 |
| Repeated 5-fold CV accuracy | 72.4% ± 2.5% |
| Baseline (always predict most common grade) | 47.0% |

- Study hours per day is the most important feature by far (permutation importance).
- The model is weak on rare grades: recall is 41% for A and 8% for "D or below". Accuracy alone hides this, so macro F1 is the fairer summary.

![Confusion matrix](figures/confusion_matrix.png)
![Feature importance](figures/feature_importance.png)

## Limitations and next steps
Gaussian Naive Bayes assumes independent, roughly normal features, and one-hot columns break the normal assumption. Next: try `CategoricalNB` for categorical columns, class weighting or resampling for rare grades, and compare with logistic regression.

## Run it
```
pip install -r requirements.txt
jupyter notebook student_grade_naive_bayes.ipynb
```
