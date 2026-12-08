# Logistic Regression: Breast Cancer Classification

## 1. Project Objective

Build a binary classification model using Logistic Regression to predict whether a breast tumour is:

- Benign (0)
- Malignant (1)

The purpose is to understand how Logistic Regression learns, produces probabilities, makes predictions, and performs on unseen data.

This is an educational machine-learning project, not a medical diagnostic system.

## 2. Dataset

**Name:** Wisconsin Breast Cancer Diagnostic Dataset

**Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)

Dataset information:

- 569 observations.
- 30 numerical predictive features.
- One target column: diagnosis.
- Two classes: benign and malignant.
- No missing values reported by the original dataset.

The dataset will be stored in the shared `data/` directory.

### Target definition

| Diagnosis | Encoded value |
|---|---:|
| Benign | 0 |
| Malignant | 1 |

Malignant is our positive class.

The original ID column is not a predictive feature and must be excluded.

## 3. Mathematical Requirements

Understand and apply the following:

1. Linear score:

   `z = Xw + b`

2. Sigmoid function:

   `p = 1 / (1 + e^(-z))`

3. Probability interpretation.

4. Decision threshold.

5. Binary cross-entropy (log loss).

6. Weight and bias optimization.

7. L2 regularization and its purpose.

8. Standardization of numerical features.

### Model parameters

- `X`: input feature matrix.
- `w`: weight vector, one weight for each feature.
- `b`: bias.
- `z`: linear score.
- `p`: estimated probability of malignancy.

We will investigate how the model learns its 30 weights and bias, how their values affect predictions, and how regularization changes the learning process.

## 4. Error Requirements

Our positive class is malignant.

We must understand:

- True Positive (TP): malignant tumour predicted malignant.
- True Negative (TN): benign tumour predicted benign.
- False Positive (FP): benign tumour predicted malignant.
- False Negative (FN): malignant tumour predicted benign.

A False Negative is particularly serious in this problem because the model misses a malignant case.

Recall for the malignant class deserves particular attention. Precision and the other error costs must also be considered.

## 5. Evaluation Requirements

Calculate and interpret:

- Confusion matrix.
- Accuracy.
- Precision.
- Recall.
- F1 score.
- ROC curve.
- ROC-AUC.
- False Positive Rate.
- False Negative Rate.

Do not use accuracy as the only measure of model quality.

## 6. Implementation Plan

Complete these steps in order.

### Step 1: Dataset acquisition
- Obtain the official dataset.
- Store the dataset in `data/`.
- Record its source.

### Step 2: Dataset inspection
- Load the dataset with Pandas.
- Inspect rows and columns.
- Understand all 30 features.
- Inspect target labels and class distribution.
- Check missing values and duplicates.
- Identify and exclude the ID column.

### Step 3: Data preparation
- Define X and y.
- Encode the target with malignant = 1 and benign = 0.
- Separate training and test data.
- Use stratified splitting.
- Preserve the same split for later model comparisons.

### Step 4: Feature preprocessing
- Standardize numerical features.
- Fit the scaler using training data only.
- Use a Pipeline to prevent data leakage.

### Step 5: Establish a baseline
- Establish a simple baseline prediction.
- Evaluate its performance.
- Record its limitations.

### Step 6: Understand and train Logistic Regression
- Review the linear score.
- Review sigmoid probability output.
- Understand log loss.
- Understand weight and bias optimization.
- Understand regularization.
- Train the Logistic Regression model.

### Step 7: Generate predictions
- Generate class predictions.
- Generate probability predictions.
- Understand the difference between `predict()` and `predict_proba()`.
- Inspect individual predictions.

### Step 8: Evaluate the model
- Calculate all required metrics.
- Generate the confusion matrix.
- Generate the ROC curve.
- Calculate ROC-AUC.
- Interpret the results.

### Step 9: Cross-validation
- Perform cross-validation using training data.
- Record individual fold scores.
- Calculate average performance.
- Examine score variation.

### Step 10: Decision threshold
- Examine predicted probabilities.
- Evaluate different thresholds using validation evidence.
- Compare precision and recall.
- Choose and justify a threshold.
- Do not tune against the final test set.

### Step 11: Error analysis
- Identify false positives.
- Identify false negatives.
- Inspect misclassified observations.
- Investigate recurring patterns.
- Document model limitations.

### Step 12: Final evaluation
- Evaluate the selected model on the untouched test set.
- Record the confusion matrix and metrics.
- Document the selected threshold.
- Explain the results honestly.

### Step 13: Model persistence and inference
- Save the fitted preprocessing and model pipeline.
- Load the saved pipeline.
- Make predictions on new observations.
- Verify that inference produces the expected output.

### Step 14: Testing and documentation
- Test input validation.
- Test prediction output.
- Test probability output.
- Test metric calculations.
- Verify the saved model can be loaded.
- Document the complete workflow and limitations.

## 7. Expected Project Structure

```text
project/
├── data/
│   └── breast-cancer-wisconsin.csv
│
├── logistic/
│   ├── README.md
│   ├── ...
│
├── knn/
│
└── svm/
```

We will decide the exact Python files as we implement each stage.

## 8. Completion Criteria

Logistic Regression is complete when:

- The dataset is understood and prepared.
- The mathematical mechanism is understood.
- The model trains successfully.
- Predictions and probabilities work.
- Evaluation metrics are calculated and explained.
- The threshold is justified.
- Cross-validation is completed.
- Misclassified observations are investigated.
- The fitted pipeline is saved and loaded successfully.
- Tests and documentation are complete.

**Important:** Report actual measured results. Do not invent performance scores or claim clinical reliability.