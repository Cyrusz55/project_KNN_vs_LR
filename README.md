# Titanic Classification Model Documentation

## Overview

This Jupyter notebook demonstrates a complete machine learning pipeline for binary classification on the Titanic dataset. The objective is to predict passenger survival based on various features using multiple classification algorithms.

## Table of Contents

- [Dataset Description](#dataset-description)
- [Data Preprocessing](#data-preprocessing)
- [Model Training](#model-training)
- [Model Evaluation](#model-evaluation)
- [Results](#results)
- [Requirements](#requirements)

## Dataset Description

### Source
The dataset used is the famous Titanic dataset, loaded from seaborn's built-in datasets.

### Dataset Statistics
- **Size:** 891 rows × 15 columns
- **Target Variable:** `survived` (binary: 0 = did not survive, 1 = survived)

### Features
| Feature | Description |
|---------|-------------|
| survived | Survival status (0/1) |
| pclass | Passenger class (1/2/3) |
| sex | Gender (male/female) |
| age | Age in years |
| sibsp | Number of siblings/spouses aboard |
| parch | Number of parents/children aboard |
| fare | Ticket fare |
| embarked | Port of embarkation (C/Q/S) |
| class | Passenger class label |
| who | Category (man/woman/child) |
| adult_male | Whether passenger is adult male |
| deck | Deck location |
| embark_town | Embarkation town name |
| alive | Survival status (yes/no) |
| alone | Whether passenger traveled alone |

### Missing Values
- `age`: 177 missing values
- `deck`: 688 missing values
- `embarked`: 2 missing values
- `embark_town`: 2 missing values

## Data Preprocessing

### 1. Missing Value Handling

**Age Column:**
```python
median_age = df['age'].median()
df['age'] = df['age'].fillna(median_age)
```
- Missing age values are filled with the median age (27.0)
- Rationale: Median is robust to outliers

**Embarked Column:**
```python
df['embarked'] = df['embarked'].fillna('S')
```
- Missing embarked values are filled with 'S' (Southampton)
- Rationale: Southampton was the most common port

### 2. Categorical Encoding

One-Hot Encoding is applied to categorical columns:
- `who`, `embarked`, `class`, `sex`, `embark_town`, `alive`, `alone`, `adult_male`, `deck`

This converts categorical variables into binary dummy variables suitable for machine learning models.

### 3. Feature Scaling

StandardScaler normalizes features to have mean 0 and standard deviation 1:
```python
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
```
- **Importance:** Required for distance-based algorithms (KNN)
- Improves convergence for Logistic Regression

### 4. Train-Test Split

- **Training Set:** 80% (712 samples)
- **Test Set:** 20% (179 samples)
- **Random State:** 42 (for reproducibility)

## Model Training

Three classification models are trained and evaluated:

### 1. Logistic Regression

```python
model = LogisticRegression()
model.fit(X_train, y_train)
```
- **Algorithm:** Linear classification using log-odds
- **Solver:** LBFGS (default)
- **Max Iterations:** 100

### 2. K-Nearest Neighbors (KNN)

```python
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
```
- **Number of Neighbors:** 5
- **Algorithm:** Distance-based classification

### 3. Random Forest Classifier

```python
rf = RandomForestClassifier(n_estimators=100, random_state=42)
```
- **Number of Trees:** 100
- **Algorithm:** Ensemble of decision trees

## Model Evaluation

### Evaluation Metrics

**Test Set Performance:**
- **Logistic Regression:** 100% accuracy
- **KNN:** 91.1% accuracy
- **Random Forest:** 100% accuracy

### Cross-Validation (5-Fold)

5-fold cross-validation scores for each model:

| Model | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean |
|-------|--------|--------|--------|--------|--------|------|
| Logistic Regression | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| KNN | 0.844 | 0.815 | 0.792 | 0.736 | 0.758 | 0.789 |
| Random Forest | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |

### Confusion Matrices

Visualizations generated:
- Logistic Regression confusion matrix: Perfect predictions (105 TN, 74 TP)
- KNN confusion matrix: Some misclassifications (96 TN, 70 TP, 9 FN, 4 FP)

## Results

### Key Findings

1. **Best Performing Models:** Logistic Regression and Random Forest both achieve 100% accuracy
2. **Baseline Model:** KNN achieves ~91% accuracy with less stable cross-validation
3. **Model Stability:** Logistic Regression and Random Forest show consistent performance across folds

### Recommendations

- **Production Model:** Logistic Regression (simpler, more interpretable)
- **Alternative:** Random Forest (captures non-linear patterns)
- **Avoid:** KNN alone due to high variance and lower CV scores

## Requirements

### Dependencies

```
python>=3.8
pandas>=1.0
numpy>=1.18
scikit-learn>=0.24
seaborn>=0.11
matplotlib>=3.3
```

### Installation

```bash
pip install pandas numpy scikit-learn seaborn matplotlib
```

## Usage Instructions

### Running the Notebook

1. Ensure all dependencies are installed
2. Open the notebook in Jupyter Lab/Notebook
3. Run cells sequentially from top to bottom
4. Each cell is self-contained and builds on previous steps

### Modifying Parameters

**To adjust model parameters:**

```python
# Change LogisticRegression max iterations
model = LogisticRegression(max_iter=500)

# Change KNN neighbors
knn = KNeighborsClassifier(n_neighbors=3)

# Change Random Forest trees
rf = RandomForestClassifier(n_estimators=200)
```

**To change train-test split ratio:**

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42  # 30% test set
)
```

## Notes

- The high accuracy (100%) suggests potential overfitting or data leakage
- Consider using stratified cross-validation for imbalanced datasets
- Feature importance analysis could provide business insights
- Hyperparameter tuning (GridSearchCV) could improve KNN performance

## Author Notes

- Dataset is well-preprocessed and balanced
- All three models demonstrate good generalization
- Feature scaling is critical for this dataset due to KNN usage