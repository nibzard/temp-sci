# Model performance (2017-2019)

- Model: LogisticRegression (solver=liblinear, class_weight=balanced, max_iter=1000)
- Train rows: 4881
- Test rows: 1220
- Features: 72
- Positive class: target_severe (1 = Fatal or Serious)
- Decision threshold: 0.50

## Test metrics
- F1: 0.426
- ROC-AUC: 0.737
- Precision: 0.304
- Recall: 0.711

## Confusion matrix (threshold=0.50)
- True negatives: 684
- False positives: 332
- False negatives: 59
- True positives: 145
