# MediBuddy Health Insurance Data Analysis & ML Capstone

## Project Overview
An end-to-end actuarial data analysis and machine learning project for **MediBuddy** (Medi Assist) evaluating 1,338 policyholder records across demographic, lifestyle, and pre-policy medical checkup attributes to identify key insurance claim drivers and predict medical charges (`charges in INR`).

## Dataset Summary
* **Merged Records:** 1,338 unique policies (`Policy no.` inner join across Personal Details and Price datasets; 0 missing values).
* **Features:** `age`, `sex`, `bmi`, `children`, `smoker`, `region`
* **Target Variable:** `charges in INR` (Mean: **₹13,270.42** | Median: **₹9,382.03**)

## Key Analytical Findings (Questions 1 – 8)
1. **Gender Impact:** Gender is not a constraint for policy issuance. Median claims are nearly identical across Male (**₹9,369.62**) and Female (**₹9,412.96**) policyholders (Mann-Whitney $p = 0.7287$).
2. **Average Policy Spend:** Mean spend per policy is **₹13,270.42** (Total spend: **₹17,755,824.99** across 1,338 policies).
3. **Geographic Location:** Separate regional policies are unnecessary (Kruskal-Wallis $p = 0.1923$). Higher mean spend in the Southeast (**₹14,735.41**) stems from a higher smoker concentration (25.0%), not geography.
4. **Number of Dependents:** Dependent count (`children`) has negligible linear correlation with claim size ($r = 0.0680$).
5. **BMI & Obesity Risk:** BMI acts as a strong risk multiplier for smokers ($r = 0.8065$), with mean claims surging from **₹22,495.87** (Overweight smokers) to **₹41,557.99** (Obese smokers, $\text{BMI} \ge 30$).
6. **Smoking Status:** Smoking is the #1 cost driver—smokers average **₹32,050.23** vs. **₹8,434.27** for non-smokers (**3.8× higher**, $p = 8.27 \times 10^{-283}$).
7. **Age Progression:** Age is not a barrier to coverage, though claims increase linearly across age brackets ($r = 0.2990$; ₹9,182.49 for ages 18–29 up to ₹17,902.55 for ages 50–64).
8. **Wellness Discounts:** Non-smokers with a healthy BMI (`18.5–24.9`) average **₹7,685.66** (42% below portfolio average) and qualify for **10%–15% health checkup discounts**.

## Machine Learning Model & Hyperparameter Tuning
Evaluated Linear Regression, Ridge Regression, Random Forest, and Gradient Boosting using an 80/20 train-test split, `StandardScaler` + `OneHotEncoder` pipeline, and 5-Fold `GridSearchCV`:

| Model | 5-Fold CV $R^2$ | Test $R^2$ | Test MAE (INR) | Test RMSE (INR) |
| :--- | :---: | :---: | :---: | :---: |
| Linear Regression | 0.7331 | 0.7836 | ₹4,181.19 | ₹5,796.28 |
| Ridge Regression | 0.7332 | 0.7833 | ₹4,193.20 | ₹5,800.46 |
| Random Forest (Tuned) | 0.8476 | 0.8746 | ₹2,562.62 | ₹4,412.38 |
| **Gradient Boosting (Tuned)** | **0.8499** | **0.8806** | **₹2,441.96** | **₹4,305.06** |

* **Best Hyperparameters:** `learning_rate=0.1`, `max_depth=2`, `n_estimators=100`, `subsample=0.8`
* **Top Feature Importances:** `smoker` (69.4%), `bmi` (17.8%), `age` (11.6%)

## Tech Stack
* **Python:** Pandas, NumPy, SciPy, Matplotlib, Seaborn, Scikit-Learn
* **Environment:** Google Colab / Jupyter Notebook
