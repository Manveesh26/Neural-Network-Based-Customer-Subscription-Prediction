# Neural Network Based Customer Subscription Prediction

## Simple Summary

A deep neural network built with TensorFlow/Keras to predict whether a bank customer will subscribe to a term deposit, based on the UCI/Kaggle Bank Marketing dataset. The model takes in customer demographic and campaign-related data and outputs a probability of subscription, achieving a ROC-AUC of ~0.946 and a test loss of ~0.18.

## Description

This project tackles a binary classification problem: predicting customer subscription to a bank term deposit using data from a Portuguese banking institution's direct marketing campaigns (the `bank-additional-full.csv` dataset, sourced via `kagglehub`).

**Workflow:**

- **Exploratory Data Analysis (EDA):** Inspected data types, summary statistics, missing values, and duplicates; removed duplicate rows; visualized class distribution (`y`), job distribution, feature correlations, and histograms of numerical features.
- **Data Preprocessing:**
  - Engineered a `contacted_before` binary feature from the `pdays` column (999 = never contacted).
  - Clipped extreme values in the `campaign` column (capped at 20) to reduce the influence of outliers.
  - Encoded categorical features using `OneHotEncoder` and scaled numerical features using `StandardScaler`, combined via a `ColumnTransformer`.
  - Converted the target variable `y` (yes/no) into binary (1/0).
- **Train/Validation/Test Split:** Split the preprocessed data into training, validation, and test sets (80/20, with a further 80/20 split of the training set for validation).
- **Model Architecture:** A fully connected feedforward neural network with five hidden layers (128 → 256 → 512 → 256 → 128 units), each followed by Batch Normalization, ReLU activation, and Dropout (0.3), ending in a single sigmoid output neuron for binary classification.
- **Training:** Compiled with the Adam optimizer, binary cross-entropy loss, and AUC as the evaluation metric. Trained with early stopping (monitoring validation loss) to prevent overfitting and restore the best weights.
- **Evaluation:** Achieved a test loss of approximately 0.18 and a ROC-AUC of approximately 0.946, indicating strong discriminative performance between subscribers and non-subscribers.
- **Model Export:** The trained model is saved in Keras format (`bank_marketing_model.keras`) for reuse or deployment.
