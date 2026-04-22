# Employee Attrition Prediction

An end-to-end Machine Learning project to predict employee attrition using the IBM HR Employee Attrition dataset.

This project handles data preprocessing, modeling, hyperparameter tuning, and generation of visualizations entirely locally using a structured Python script (`main.py`).

## Project Deliverables

### 1. Python Code
The full pipeline is encapsulated in `main.py`. This script is cleanly documented with comments and structured into functions for data loading, EDA, preprocessing, model training, tuning, and SHAP explainability.

### 2. Graphs Directory Structure
The script creates a `graphs/` folder with the following subdirectories containing all visualizations:
- **`graphs/EDA/`**: Contains `attrition_count.png`, `attrition_by_job_role.png`, `attrition_by_overtime.png`, `attrition_by_monthly_income.png`, `age_distribution.png`, `job_satisfaction.png`, `distance_from_home.png`, and `correlation_heatmap.png`.
- **`graphs/Logistic_Regression/`**: Contains `confusion_matrix.png` and `metrics_bar_chart.png`.
- **`graphs/Random_Forest/`**: Contains `confusion_matrix.png`, `metrics_bar_chart.png`, and `feature_importance.png` (Top 10 features).
- **`graphs/XGBoost/`**: Contains `confusion_matrix.png`, `metrics_bar_chart.png`, and `shap_summary.png` explaining global feature impacts.
- **`graphs/` (Main)**: Contains `model_comparison.png`, a combined chart comparing all models side-by-side.

### 3. Model Evaluation and Best Model Summary
Three models were trained and evaluated on the test set. Class imbalance was handled effectively using SMOTE.

**Performance Summary Table:**

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** | 0.81 | 0.42 | 0.62 | 0.50 | 0.81 |
| **XGBoost (Tuned)** | 0.86 | 0.62 | 0.34 | 0.44 | 0.77 |
| **Random Forest** | 0.85 | 0.59 | 0.21 | 0.31 | 0.76 |

**Best Model Selection:** While XGBoost yielded the highest accuracy (86%), **Logistic Regression** proved to be the most balanced model for this specific HR use case because it achieved a significantly higher **Recall (62%)** and **F1 Score (0.50)**. In attrition prediction, identifying employees who will actually leave (Recall) is typically more valuable than raw accuracy, ensuring the HR team intervenes where necessary.

## 4. Feature Importance & Explainability

Based on Random Forest importances and SHAP values, the top factors driving employee attrition are:
1. **Monthly Income**: Lower income is one of the strongest predictors of an employee leaving.
2. **OverTime**: Employees frequently working overtime show significantly higher turnover rates.
3. **Age**: Younger employees are more likely to leave the organization.
4. **Distance From Home**: A longer commute strongly correlates with higher attrition probabilities.
5. **Job Role & Satisfaction**: Certain roles (like Sales Representatives) and low job satisfaction act as major catalysts for resignation.

## 5. Final Recommendation for HR Team

Based on the data-driven insights derived from the ML models, the following strategic actions are recommended to the HR team:

- **Overtime Management:** Implement strict monitoring on overtime hours. Introduce mandatory rest periods or offer compensatory time-off to prevent employee burnout.
- **Compensation Review:** Conduct a market salary adjustment specifically targeting roles with below-average Monthly Income that exhibit high turnover.
- **Commuter Benefits:** For employees with a high 'Distance From Home', consider offering remote/hybrid work flexibility or travel allowances.
- **Retention Programs for Juniors:** Since younger/newer employees are a flight risk, invest in mentorship programs and clear career progression tracks early in their tenure.
