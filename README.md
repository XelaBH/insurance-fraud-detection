# Insurance Fraud Detection with Machine Learning

Predicting fraudulent motor insurance claims with supervised classification in Python (pandas, scikit-learn, imbalanced-learn).

**Result:** the best model (logistic regression) flagged **85% of fraudulent claims** in unseen test data. Because of the trade-off with precision, it works best as a **triage tool** that tells investigators which claims to review first. It isn't suited to automatic decisions.

## The business problem

A small share of motor insurance claims are fraudulent, but they drive up losses, premiums and investigation costs. Insurers want to spot suspicious claims early so investigators can focus on them and legitimate claims get paid faster.

## Data

- **15,420 claims** with **33 features**: policy type, vehicle details, policyholder demographics, claim timing, police report and witness information
- Target: `FraudFound` (Yes/No)
- **Severe class imbalance:** only about **6%** of claims are fraudulent

![Class distribution](images/class_distribution.png)

Source: automobile insurance claims dataset provided for teaching at Queen Mary University of London, loaded directly in the notebook from a public GitLab repository.

## Approach (CRISP-DM)

1. **Exploratory analysis:** checked structure, missing values and class balance, and visualised fraud rates by feature (e.g. claims without a police report or witness showed higher fraud rates)
2. **Data cleaning:** removed ID fields with no predictive value and rows with invalid placeholder values
3. **Feature engineering:**
   - one-hot encoding for 17 nominal features
   - ordinal encoding for 10 ranked features (e.g. vehicle price bands, policyholder age bands)
   - standard scaling for continuous and ordinal features
4. **Train/test split:** 67/33, stratified to preserve the fraud rate
5. **Class imbalance:** oversampled the fraud class with **ADASYN**, applied **only to the training set** so no synthetic data leaks into evaluation
6. **Modelling:** compared k-nearest neighbours (KNN), distance-weighted KNN and logistic regression
7. **Evaluation:** 5-fold cross-validation on training data, then final testing on the held-out test set using accuracy, recall, precision, F1 and confusion matrices

## Results (held-out test set, 5,089 claims)

| Model | Accuracy | Recall (fraud) | Precision (fraud) | F1 (fraud) |
|---|---|---|---|---|
| **Logistic regression** | **66.9%** | **84.9%** | **0.14** | **0.24** |
| KNN | 63.3% | 67.2% | 0.10 | 0.18 |
| Weighted KNN | 63.3% | 67.2% | 0.10 | 0.18 |

![Logistic regression confusion matrix](images/confusion_matrix_logreg.png)

Logistic regression caught **259 of 305** fraudulent claims and missed only 46. The cost was **1,638 false alarms**, which is why precision is low.

## Key takeaways

- **Accuracy is misleading on imbalanced data.** A model that predicts "not fraud" for every claim would score about 94% accuracy and catch nothing. Recall and F1 on the fraud class matter more.
- **Cross-validation scores on balanced data were overly optimistic.** KNN reached about 99% recall in cross-validation but only 67% on the real, imbalanced test set. The gap between training conditions and real-world data matters.
- **Feature handling made a big difference.** An earlier version treated every variable as categorical, which caused high dimensionality and convergence problems. Splitting features into nominal, ordinal and continuous types made the pipeline more stable.
- **The business framing:** in fraud detection, missing a fraudulent claim usually costs more than investigating a legitimate one, so high recall is worth some loss of precision. The model is most useful for prioritising which claims humans review.

## Next steps

- Tune the decision threshold to balance recall against investigator workload
- Cost-sensitive learning that reflects the real cost of missed fraud against false alarms
- Hyperparameter tuning and ensemble models (e.g. random forest, gradient boosting)
- Feature selection or dimensionality reduction

## Run it yourself

Open `insurance_fraud_detection.ipynb` in [Google Colab](https://colab.research.google.com/) or Jupyter. The dataset loads directly from a URL, so no download is needed.

```bash
pip install -r requirements.txt
jupyter notebook insurance_fraud_detection.ipynb
```

## Tools

Python · pandas · NumPy · scikit-learn · imbalanced-learn · seaborn · matplotlib · Google Colab
