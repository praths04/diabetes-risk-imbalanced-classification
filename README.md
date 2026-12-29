# Diabetes Risk Prediction: Imbalanced Classification Hackathon

Predicting whether a person has diabetes from health-indicator survey data, where only about 14% of records are positive. The task was scored on **F1**, so accuracy was not enough: the work is mostly about handling class imbalance and evaluating models honestly.

**Tools:** Python, scikit-learn, imbalanced-learn (SMOTE), XGBoost, LightGBM, CatBoost, pandas, matplotlib

## What I did

1. **Baseline.** Random Forest on a SMOTE-balanced training set. SMOTE was applied only to the training split, after the train/validation split, so the validation set stayed untouched and the F1 score is not inflated by leakage. Validation F1: **0.380**.
2. **Feature engineering.** Added interaction and risk features (for example BMI x age, a combined health-risk count). It did not help (F1 **0.361**), so I dropped it.
3. **Gradient boosting with threshold tuning.** XGBoost with SMOTE and a search over the decision threshold moved F1 to **0.417**.
4. **Imbalance tuning.** Searched SMOTE ratios, `scale_pos_weight` and thresholds together. Best validation F1: **0.436**.
5. **Model comparison.** Compared Random Forest, XGBoost and LightGBM, and several weighted ensembles, each with its own best threshold.
6. **Final model.** Ensemble of **CatBoost, XGBoost and LightGBM** using class weighting, averaging predicted probabilities.
7. **Evaluation.** Stratified 5-fold cross-validation and learning curves to check for over- and under-fitting.

## Results

| Model (stratified 5-fold CV, F1) | Mean | Std |
|---|---|---|
| CatBoost | 0.4378 | 0.0045 |
| XGBoost | 0.4402 | 0.0048 |
| LightGBM | 0.4385 | 0.0045 |
| **Ensemble (average)** | **0.4392** | 0.0047 |

Baseline Random Forest + SMOTE: 0.380 validation F1.

## Key takeaways

- With about 14% positives, F1 depends heavily on the decision threshold. Tuning it mattered as much as the choice of model.
- Doing SMOTE before the split would have given misleadingly high scores.
- More complex features did not beat simple class weighting and threshold tuning.
- The three boosting models performed almost identically, so the ensemble mostly added stability.

## Files

- `diabetes_risk_classification.ipynb`: full notebook with all experiments, from baseline to final model.
- Data (`Train.xlsx`, `Test.xlsx`) is not included because it was provided for the hackathon.

## Notes

- Hackathon: PML 4 (Practical Machine Learning), Johns Hopkins Carey. Solo submission.
