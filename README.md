# Diabetes and Prediabetes Classification

**Statistical Learning and Data Analysis — Assignment 4**  
**Università degli Studi di Napoli Federico II**

## 1. Project Overview

This project investigates whether demographic and clinical health indicators can distinguish between three glycemic-status categories:

- Normal glucose regulation
- Prediabetes
- Diabetes

The analysis uses data from the **National Health and Nutrition Examination Survey (NHANES), August 2021–August 2023**, conducted by the US Centers for Disease Control and Prevention (CDC).

The project applies statistical learning and machine learning techniques to explore population characteristics, examine patterns in health indicators, identify underlying groups, and compare classification algorithms.

The main objective is to evaluate how effectively routinely available demographic and clinical variables can classify individuals into the three glycemic-status categories.

## 2. Research Objectives

The project addresses the following objectives:

1. Acquire and integrate relevant NHANES datasets.
2. Construct an analytical cohort of adult participants.
3. Define a three-class glycemic-status outcome using HbA1c measurements and self-reported diabetes information.
4. Perform exploratory data analysis (EDA) to investigate distributions, relationships, and differences between groups.
5. Develop a reproducible preprocessing pipeline for numerical and categorical variables.
6. Apply unsupervised learning techniques, including Principal Component Analysis (PCA) and K-Means clustering.
7. Train and compare supervised classification algorithms.
8. Tune selected models using stratified cross-validation.
9. Evaluate classification performance using accuracy, precision, recall, F1-score, and confusion matrices.
10. Interpret model results and discuss methodological limitations.

## 3. Dataset and Data Sources

**Primary source:** CDC National Health and Nutrition Examination Survey (NHANES).

**Survey cycle:** August 2021–August 2023.

The following NHANES data files are used:

| Dataset                | File   | Purpose                                                 |
| ---------------------- | ------ | ------------------------------------------------------- |
| Demographics           | DEMO_L | Age, gender, race/ethnicity, income-related information |
| Diabetes Questionnaire | DIQ_L  | Self-reported diabetes information                      |
| Glycohemoglobin        | GHB_L  | HbA1c measurements                                      |
| Body Measures          | BMX_L  | BMI and waist circumference                             |
| Blood Pressure         | BPXO_L | Systolic and diastolic blood pressure                   |

NHANES datasets are distributed in SAS Transport Format (XPT). Python's `pyreadstat` package is used to read the files.

**Official data source:**  
https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx?cycle=2021-2023

### Data integration

The datasets are merged using the NHANES participant identifier (`SEQN`).

Before integration, the individual datasets are checked for missing identifiers, duplicate records, and consistency of participant identifiers.

The participant identifier is retained for data auditing but excluded from the predictive feature set.

## 4. Study Population and Target Construction

The analytical population consists of adult NHANES participants aged 18 years or older with valid HbA1c measurements and sufficient information to assign a glycemic-status category.

### Cohort selection

| Selection stage                    | Participants |
| ---------------------------------- | -----------: |
| Initial demographic dataset        |       11,933 |
| Adult participants                 |        8,153 |
| Adults with valid HbA1c            |        6,002 |
| Final classified analytical cohort |        5,996 |

Six participants were excluded because their available information did not allow classification into one of the three target categories.

### Glycemic-status definition

The outcome variable, `Diabetes_Status`, is constructed using HbA1c measurements and self-reported diabetes questionnaire responses.

The classification follows this hierarchy:

**Diabetes**

- Self-reported diabetes diagnosis (`DIQ010 == 1`), OR
- HbA1c ≥ 6.5%.

**Prediabetes**

- Not classified as diabetes, AND
- Self-reported prediabetes (`DIQ010 == 3`), OR previous borderline diabetes information (`DIQ160 == 1`), OR HbA1c ≥ 5.7%.

**Normal**

- Self-reported absence of diabetes (`DIQ010 == 2`),
- Self-reported absence of prediabetes (`DIQ160 == 2`),
- HbA1c < 5.7%.

Cases that do not satisfy these classification conditions are treated as unclassified and excluded from the final analytical cohort.

**Important:** This is an operational research classification based on available survey responses and HbA1c measurements. It should not be interpreted as a clinical diagnosis.

### Final class distribution

| Glycemic status | Participants | Percentage |
| --------------- | -----------: | ---------: |
| Normal          |        3,277 |     54.65% |
| Prediabetes     |        1,747 |     29.14% |
| Diabetes        |          972 |     16.21% |
| **Total**       |    **5,996** |   **100%** |

The target is moderately imbalanced, with the Normal category representing the largest group.

## 5. Predictive Features

Eight predictors are used in the primary supervised classification analysis.

| Variable          | Description                       | Type        |
| ----------------- | --------------------------------- | ----------- |
| RIDAGEYR          | Age in years                      | Numerical   |
| RIAGENDR          | Gender                            | Categorical |
| RIDRETH3          | Race and Hispanic-origin category | Categorical |
| INDFMPIR          | Family income-to-poverty ratio    | Numerical   |
| BMXBMI            | Body Mass Index                   | Numerical   |
| BMXWAIST          | Waist circumference               | Numerical   |
| Mean_Systolic_BP  | Mean systolic blood pressure      | Numerical   |
| Mean_Diastolic_BP | Mean diastolic blood pressure     | Numerical   |

### Excluded variables and leakage prevention

Variables directly involved in target construction are excluded from the predictors:

- `LBXGH`
- `DIQ010`
- `DIQ160`

These variables would introduce target leakage because they directly determine the outcome classification.

Diabetes-treatment and conditional questionnaire variables are also excluded from the primary predictor set.

Fasting glucose is not included because it is available only for a restricted fasting subsample.

## 6. Exploratory Data Analysis

The EDA examines the distribution of demographic and clinical characteristics and investigates relationships between numerical and categorical variables.

Key analyses include:

- Descriptive statistics.
- Numerical variable distributions.
- Categorical frequency distributions.
- Glycemic-status comparisons.
- Correlation analysis.
- Missing-value assessment.
- Identification of potential outliers and unusual observations.

### Selected descriptive findings

| Variable                 |   Mean | Median |
| ------------------------ | -----: | -----: |
| Age                      |  52.62 |  56.00 |
| Income-to-poverty ratio  |   2.92 |   2.82 |
| BMI                      |  29.67 |  28.30 |
| Waist circumference      | 100.50 |  99.10 |
| Systolic blood pressure  | 122.34 | 120.00 |
| Diastolic blood pressure |  74.44 |  73.67 |

BMI and waist circumference show a strong positive Spearman correlation (approximately 0.90). Systolic and diastolic blood pressure also show a positive association (approximately 0.60).

These relationships inform the interpretation of the predictive models.

## 7. Missing Data and Preprocessing

The final analytical dataset contains 5,996 participants and eight predictors.

Missing observations are retained and handled through a preprocessing pipeline rather than removing all incomplete cases.

The preprocessing strategy includes:

**Numerical variables**

- Median imputation.
- Standardization using `StandardScaler`.

**Categorical variables**

- Most-frequent-value imputation.
- One-hot encoding using `OneHotEncoder(handle_unknown="ignore")`.

A `ColumnTransformer` combines the numerical and categorical transformations.

The dataset is divided using a stratified 80/20 train-test split with `random_state=42`:

- Training set: 4,796 participants.
- Test set: 1,200 participants.

Preprocessing transformations are fitted using training data only, preventing information from the test set from influencing model training.

The resulting encoded feature space contains 14 features.

## 8. Unsupervised Learning

Unsupervised learning is used to investigate underlying patterns in the demographic and clinical feature space without using the target variable during clustering.

### Principal Component Analysis (PCA)

PCA is applied to the preprocessed feature matrix to examine dimensionality reduction and variance structure.

Key findings:

- The first two principal components explain approximately 51.02% of the variance.
- The first five principal components explain approximately 86.74% of the variance.
- Two components provide a useful visualization, although they do not capture all the information in the feature space.

### K-Means Clustering

K-Means clustering is evaluated for values of k between 2 and 8.

The highest silhouette score is observed at k = 2:

**Silhouette score: approximately 0.1973.**

The low silhouette score indicates limited separation between clusters.

The two clusters show different glycemic-status compositions:

| Cluster   | Normal | Prediabetes | Diabetes |
| --------- | -----: | ----------: | -------: |
| Cluster 0 | 38.97% |      37.02% |   24.01% |
| Cluster 1 | 70.62% |      21.09% |    8.29% |

The clusters reveal differences in glycemic-status composition, but they do not represent clearly separated clinical groups.

## 9. Supervised Classification

The supervised learning stage compares several classification algorithms.

The evaluated models include:

- Dummy Classifier (baseline).
- Logistic Regression.
- Decision Tree.
- Random Forest.
- Support Vector Machine (RBF kernel).

The models are evaluated on the held-out test set using multiple classification metrics.

### Initial model comparison

| Model               | Accuracy | Macro F1-score |
| ------------------- | -------: | -------------: |
| Dummy Classifier    |   0.5467 |         0.2356 |
| Logistic Regression |   0.5958 |         0.4935 |
| Decision Tree       |   0.5242 |         0.4529 |
| Random Forest       |   0.5517 |         0.4892 |
| SVM (RBF)           |   0.5367 |         0.5032 |

The initial Logistic Regression model achieves the highest accuracy, while the initial SVM achieves the highest macro F1-score.

### Hyperparameter tuning

Logistic Regression and SVM are selected for further optimization.

Hyperparameter tuning uses stratified five-fold cross-validation with macro F1-score as the optimization metric.

**Tuned Logistic Regression**

- Best regularization parameter: C = 0.1.
- Class weighting: balanced.
- Cross-validation macro F1-score: 0.5108.
- Test accuracy: 0.5592.
- Test macro F1-score: 0.5112.
- Test macro recall: 0.5394.

**Tuned SVM**

- Best C: 10.
- Best gamma: 0.1.
- Class weighting: balanced.
- Cross-validation macro F1-score: 0.5118.
- Test accuracy: 0.5392.
- Test macro F1-score: 0.5026.
- Test macro recall: 0.5293.

### Final model comparison

The tuned Logistic Regression model achieves the highest test macro F1-score among the tuned models.

However, the original Logistic Regression model achieves higher overall accuracy.

The tuned model improves diabetes-class recognition, identifying 117 diabetes cases correctly compared with 56 for the original Logistic Regression model, while reducing the number of correctly classified Normal cases.

This illustrates the trade-off between overall accuracy and performance across individual classes.

## 10. Model Interpretation

Model interpretation examines which demographic and clinical indicators contribute to classification.

The Logistic Regression coefficients and Random Forest feature importances are used to investigate predictive relevance.

Among the numerical predictors, age, waist circumference, BMI, blood pressure, and income-to-poverty ratio contribute to the models.

For the Random Forest model, the leading numerical feature importances include:

| Feature                  | Importance |
| ------------------------ | ---------: |
| Age                      |     0.1898 |
| Waist circumference      |     0.1650 |
| BMI                      |     0.1545 |
| Systolic blood pressure  |     0.1456 |
| Diastolic blood pressure |     0.1396 |
| Income-to-poverty ratio  |     0.1192 |

These values represent model-specific predictive importance, not causal effects.

## 11. Limitations

Several limitations should be considered when interpreting the findings.

1. **Operational target definition:** Glycemic-status categories are constructed from survey responses and HbA1c measurements and should not be interpreted as clinical diagnoses.

2. **Complex survey design:** The primary analysis does not incorporate NHANES survey weights, strata, or primary sampling units. Therefore, the results should not be interpreted as nationally representative population estimates.

3. **Missing observations:** Imputation is required for several demographic and clinical predictors and may affect model performance.

4. **Class imbalance:** The three target categories have different sample sizes, which can affect classification performance.

5. **Limited cluster separation:** The low silhouette score indicates that the unsupervised clusters are not strongly separated.

6. **Model performance:** The classification models achieve moderate performance, indicating that the selected predictors do not fully distinguish the three glycemic-status categories.

7. **Evaluation design:** Model comparison and tuning are based on a single stratified train-test split. The test results have been examined during model selection, so an independent final evaluation would be needed for stronger evidence of generalization.

8. **Predictive interpretation:** Feature importance and regression coefficients describe model relationships and should not be interpreted as evidence of causation.

## 12. Project Structure

```text
DiabetesandPrediabetesClassification/
│
├── diabetes-classification-site/
│   ├── index.html
│   ├── report.html
│   └── notebooks/
│       ├── 01_data_acquisition.html
│       ├── 02_data_preparation.html
│       ├── 03_exploratory_data_analysis.html
│       ├── 04_preprocessing.html
│       ├── 05_unsupervised_analysis.html
│       └── 06_supervised_classification.html
│
├── notebooks/
│   ├── 00_environment_test.ipynb
│   ├── 01_data_acquisition.ipynb
│   ├── 02_data_preparation.ipynb
│   ├── 03_exploratory_data_analysis.ipynb
│   ├── 04_preprocessing.ipynb
│   ├── 05_unsupervised_analysis.ipynb
│   └── 06_supervised_classification.ipynb
│
├── outputs/
│
├── src/
│
├── README.md
├── requirements.txt
└── .gitignore
```

Raw and processed NHANES data files and the local Python virtual environment are excluded from version control.

## 13. Notebook Guide

The analysis is organized into seven notebooks.

| Notebook                           | Description                                                           |
| ---------------------------------- | --------------------------------------------------------------------- |
| 00_environment_test.ipynb          | Python environment and dependency verification                        |
| 01_data_acquisition.ipynb          | NHANES data acquisition and initial inspection                        |
| 02_data_preparation.ipynb          | Data integration, cohort selection, and target construction           |
| 03_exploratory_data_analysis.ipynb | Descriptive statistics, visualizations, and relationships             |
| 04_preprocessing.ipynb             | Missing-value handling, encoding, scaling, and train-test splitting   |
| 05_unsupervised_analysis.ipynb     | PCA and K-Means clustering                                            |
| 06_supervised_classification.ipynb | Classification, hyperparameter tuning, evaluation, and interpretation |

The corresponding HTML exports are available through the project website.

## 14. Installation and Reproducibility

### Requirements

- Python 3.13 or compatible Python environment.
- Jupyter Notebook.
- NumPy.
- Pandas.
- SciPy.
- Matplotlib.
- Seaborn.
- Scikit-learn.
- Statsmodels.
- Imbalanced-learn.
- Pyreadstat.
- Requests.
- Openpyxl.

### Environment setup

Clone the repository:

```bash
git clone https://github.com/SyedMohsinAliZaidi/DiabetesandPrediabetesClassification.git

cd DiabetesandPrediabetesClassification
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Start Jupyter:

```bash
jupyter notebook
```

Open the notebooks in numerical order, beginning with `00_environment_test.ipynb`.

### Data availability

The NHANES data files are not included in this repository. Download the required datasets from the official CDC NHANES website and place them in the appropriate local data directory before running the acquisition and preparation notebooks.

The `.gitignore` file excludes raw and processed data from Git version control.

## 15. Main Findings and Conclusion

The project demonstrates the application of a complete statistical learning workflow to a three-class glycemic-status classification problem.

The main findings are:

- Demographic and clinical variables provide useful information for distinguishing glycemic-status categories.
- PCA captures a substantial proportion of feature variance in a reduced number of components.
- K-Means identifies groups with different glycemic-status compositions, although cluster separation is limited.
- Logistic Regression and SVM provide competitive classification performance.
- Hyperparameter tuning and class weighting improve the balance of classification performance across classes.
- The tuned Logistic Regression model provides the strongest macro F1-score among the tuned models.
- Classification remains challenging, particularly when distinguishing Normal, Prediabetes, and Diabetes categories.

Overall, the results illustrate both the potential and limitations of statistical learning for glycemic-status classification using demographic and clinical indicators.

## 16. Author and Academic Context

**Author:** Syed Mohsin Ali Zaidi  
**University:** Università degli Studi di Napoli Federico II  
**Course:** Statistical Learning and Data Analysis  
**Assignment:** Fourth Assignment  
**Project:** Diabetes and Prediabetes Classification

## 17. References

1. Centers for Disease Control and Prevention (CDC). National Health and Nutrition Examination Survey (NHANES), August 2021–August 2023. https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx?cycle=2021-2023

2. CDC/National Center for Health Statistics. NHANES Survey Methods and Documentation. https://www.cdc.gov/nchs/nhanes/

3. American Diabetes Association. Standards of Care in Diabetes. https://diabetesjournals.org/care

4. Scikit-learn Documentation. Machine Learning in Python. https://scikit-learn.org/stable/

---

_This repository is an academic statistical learning project. Its results are intended for educational and research purposes and are not intended for clinical diagnosis or medical decision-making._
