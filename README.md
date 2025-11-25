# Employee Attrition Analysis (EDA + Machine Learning)

This project analyzes a synthetic employee attrition dataset (10,000 records) to explore factors associated with employee turnover and to build machine learning models that attempt to predict whether an employee will leave the company.

Although the dataset is synthetic, the project demonstrates a full end-to-end data science workflow, including data cleaning, exploratory data analysis (EDA), preprocessing with pipelines, model training, evaluation, and interpretation.

# Project Objectives
* Understand the structure and quality of the dataset
* Explore patterns related to employee attrition
* Apply machine learning models to predict turnover
* Evaluate model performance on an imbalanced dataset
* Interpret key features contributing to predictions
* Practice professional ML workflow using scikit-learn Pipelines and ColumnTransformers


## 1. Data Understanding & Cleaning

Dataset contains 10,000 employees with demographic, work, performance, and compensation features.

* Target variable: Attrition (Yes/No).
* No missing values or duplicates.
* Removed unused identifier (Employee_ID).
* Handled numerical/categorical separation for preprocessing.


## 2. Exploratory Data Analysis (EDA)

**Key Findings:**

* Attrition is highly imbalanced: ~80% “No” vs ~20% “Yes”.
* Most categorical features (Gender, Department, Job Role, Marital Status) show very similar distributions between stayers and leavers — expected in a synthetic dataset.
* Numeric features like Monthly Income, Age, Years at Company, and Distance From Home show overlapping distributions for both groups, indicating weak separability between classes.
* No strong single predictor of attrition based on visual inspection.



## 3. Modeling Approach

Two models were trained using scikit-learn Pipelines:

**Models:**
* Logistic Regression (baseline)
* Random Forest Classifier

**Preprocessing:**
* OneHotEncoder for categorical features
* ColumnTransformer for clean, reproducible preprocessing

**Train/Test Split:**
* 80/20 split, with stratification on the target variable.


## 4. Model Performance

**Logistic Regression**
* Accuracy: 0.49
* ROC-AUC: 0.49
* Moderate recall for both classes but low precision for attrition cases.

*Interpretation:*
The model cannot separate employees who leave from those who stay.
Performance is close to random guessing.

**Random Forest**
* Accuracy: 0.80
* ROC-AUC: 0.50
* Predicts every sample as “No” (did not leave)
* Recall for “Yes” = 0.00

*Interpretation:*
Model collapses to predicting only the majority class due to imbalance.
High accuracy is misleading and not useful for identifying employees at risk.


## 5. Feature Importance (Random Forest)
Top numeric features ranked by importance:

1. Monthly_Income
2. Training_Hours_Last_Year
3. Hourly_Rate
4. Distance_From_Home
5. Age
6. Years_at_Company

*Note:*
Since the model fails to predict attrition, these importances should be interpreted cautiously — they show what the model relied on, not necessarily real predictors.

## 6. Limitations
* Dataset is synthetic, not real-world HR data.
* Strong class imbalance (~80/20).
* Categorical variables have evenly distributed levels, reducing predictive power.
* Models show very low utility for real attrition prediction.


## 7. Skills Demonstrated

* Data cleaning and preprocessing
* Exploratory data analysis (numeric + categorical)
* Handling imbalanced classification problems
* Feature engineering with OneHotEncoder
* ML workflow using Pipeline and ColumnTransformer
* Model evaluation using ROC-AUC, precision/recall, F1-score
* Feature importance interpretation
* Visualization using seaborn/matplotlib



## Author
Teresa Duong
BSc Computing Science, University of Alberta
Data Analytics & Machine Learning Enthusiast