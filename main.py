import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os
import shap
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.metrics import confusion_matrix, classification_report
import xgboost as xgb
from imblearn.over_sampling import SMOTE

# Set global plot style
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

def create_dirs():
    """Create directories for saving graphs."""
    dirs = ['graphs/EDA', 'graphs/Logistic_Regression', 'graphs/Random_Forest', 'graphs/XGBoost']
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    print("Created directories for saving graphs.")

def load_data():
    """Load the dataset and show basic information."""
    print("\\n--- 1. Data Understanding ---")
    df = pd.read_csv('WA_Fn-UseC_-HR-Employee-Attrition.csv')
    print(f"Dataset Shape: {df.shape}")
    print("\\nMissing Values:\\n", df.isnull().sum().sum())
    print("Duplicates:", df.duplicated().sum())
    return df

def perform_eda(df):
    """Generate and save EDA plots."""
    print("\\n--- 3. Exploratory Data Analysis ---")
    print("Generating EDA plots and saving to graphs/EDA/...")
    
    # 1. Attrition Count
    plt.figure()
    sns.countplot(x='Attrition', data=df, palette='viridis')
    plt.title('Attrition Count')
    plt.tight_layout()
    plt.savefig('graphs/EDA/attrition_count.png')
    plt.close()
    
    # 2. Attrition by Job Role
    plt.figure(figsize=(10, 8))
    sns.countplot(y='JobRole', hue='Attrition', data=df, palette='viridis')
    plt.title('Attrition by Job Role')
    plt.tight_layout()
    plt.savefig('graphs/EDA/attrition_by_job_role.png')
    plt.close()
    
    # 3. Attrition by Overtime
    plt.figure()
    sns.countplot(x='OverTime', hue='Attrition', data=df, palette='viridis')
    plt.title('Attrition by OverTime')
    plt.tight_layout()
    plt.savefig('graphs/EDA/attrition_by_overtime.png')
    plt.close()
    
    # 4. Attrition by Monthly Income
    plt.figure()
    sns.boxplot(x='Attrition', y='MonthlyIncome', data=df, palette='viridis')
    plt.title('Monthly Income vs Attrition')
    plt.tight_layout()
    plt.savefig('graphs/EDA/attrition_by_monthly_income.png')
    plt.close()
    
    # 5. Age Distribution
    plt.figure()
    sns.histplot(data=df, x='Age', hue='Attrition', kde=True, palette='viridis')
    plt.title('Age Distribution by Attrition')
    plt.tight_layout()
    plt.savefig('graphs/EDA/age_distribution.png')
    plt.close()
    
    # 6. Job Satisfaction vs Attrition
    plt.figure()
    sns.countplot(x='JobSatisfaction', hue='Attrition', data=df, palette='viridis')
    plt.title('Job Satisfaction vs Attrition')
    plt.tight_layout()
    plt.savefig('graphs/EDA/job_satisfaction.png')
    plt.close()
    
    # 7. Distance from Home vs Attrition
    plt.figure()
    sns.boxplot(x='Attrition', y='DistanceFromHome', data=df, palette='viridis')
    plt.title('Distance From Home vs Attrition')
    plt.tight_layout()
    plt.savefig('graphs/EDA/distance_from_home.png')
    plt.close()
    
    # 8. Correlation Heatmap
    plt.figure(figsize=(14, 10))
    num_cols = df.select_dtypes(include=['int64', 'float64']).columns
    # Remove irrelevant IDs
    num_cols = [c for c in num_cols if c not in ['EmployeeCount', 'StandardHours', 'EmployeeNumber']]
    corr_matrix = df[num_cols].corr()
    sns.heatmap(corr_matrix, annot=False, cmap='coolwarm', fmt='.2f', linewidths=0.5)
    plt.title('Correlation Heatmap')
    plt.tight_layout()
    plt.savefig('graphs/EDA/correlation_heatmap.png')
    plt.close()

def preprocess_data(df):
    """Preprocess data for modeling."""
    print("\\n--- 2. Data Preprocessing ---")
    # Drop irrelevant columns
    cols_to_drop = ['EmployeeCount', 'EmployeeNumber', 'Over18', 'StandardHours']
    df_clean = df.drop(columns=cols_to_drop)
    
    # Target encoding
    le = LabelEncoder()
    df_clean['Attrition'] = le.fit_transform(df_clean['Attrition']) # Yes: 1, No: 0
    
    # Split features and target
    X = df_clean.drop('Attrition', axis=1)
    y = df_clean['Attrition']
    
    # Dummy encoding
    X = pd.get_dummies(X, drop_first=True)
    
    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Handle Class Imbalance with SMOTE
    print("Applying SMOTE...")
    smote = SMOTE(random_state=42)
    X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
    
    # Scaling
    scaler = StandardScaler()
    X_train_smote = pd.DataFrame(scaler.fit_transform(X_train_smote), columns=X.columns)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X.columns, index=X_test.index)
    
    return X_train_smote, X_test_scaled, y_train_smote, y_test, X

def evaluate_and_save_model(model, X_test, y_test, model_name, folder_name):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else [0]*len(y_test)
    
    metrics = {
        'Model': model_name,
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1 Score': f1_score(y_test, y_pred),
        'ROC-AUC': roc_auc_score(y_test, y_prob) if hasattr(model, 'predict_proba') else None
    }
    
    print(f"\\n--- {model_name} Evaluation ---")
    print(classification_report(y_test, y_pred))
    
    # Confusion Matrix Plot
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'{model_name} Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig(f'graphs/{folder_name}/confusion_matrix.png')
    plt.close()
    
    # Individual Metrics Bar Chart
    plt.figure(figsize=(8, 5))
    metrics_to_plot = {k: v for k, v in metrics.items() if k != 'Model' and v is not None}
    sns.barplot(x=list(metrics_to_plot.keys()), y=list(metrics_to_plot.values()), palette='viridis')
    plt.title(f'{model_name} Performance Metrics')
    plt.ylim(0, 1)
    for index, value in enumerate(metrics_to_plot.values()):
        plt.text(index, value + 0.02, f'{value:.2f}', ha='center')
    plt.tight_layout()
    plt.savefig(f'graphs/{folder_name}/metrics_bar_chart.png')
    plt.close()
    
    return metrics

def train_models(X_train, y_train, X_test, y_test, features_df):
    print("\\n--- 4 & 5. Model Training and Evaluation ---")
    results = []
    
    # 1. Logistic Regression
    print("Training Logistic Regression...")
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train, y_train)
    results.append(evaluate_and_save_model(lr, X_test, y_test, 'Logistic Regression', 'Logistic_Regression'))
    
    # 2. Random Forest
    print("Training Random Forest...")
    rf = RandomForestClassifier(random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    results.append(evaluate_and_save_model(rf, X_test, y_test, 'Random Forest', 'Random_Forest'))
    
    # Random Forest Feature Importance
    importances = rf.feature_importances_
    indices = np.argsort(importances)[::-1][:10]
    features = features_df.columns
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x=importances[indices], y=[features[i] for i in indices], palette='viridis')
    plt.title('Top 10 Most Important Features (Random Forest)')
    plt.xlabel('Importance')
    plt.ylabel('Feature')
    plt.tight_layout()
    plt.savefig('graphs/Random_Forest/feature_importance.png')
    plt.close()
    
    # 3. XGBoost
    print("Training XGBoost...")
    xgb_model = xgb.XGBClassifier(random_state=42, eval_metric='logloss')
    xgb_model.fit(X_train, y_train)
    results.append(evaluate_and_save_model(xgb_model, X_test, y_test, 'XGBoost', 'XGBoost'))
    
    # Final Comparison Table
    results_df = pd.DataFrame(results).set_index('Model')
    print("\\n--- Final Model Comparison ---")
    print(results_df.sort_values(by='F1 Score', ascending=False))
    
    # Combined Metrics Plot
    plt.figure(figsize=(12, 6))
    results_df_melted = results_df.reset_index().melt(id_vars='Model', var_name='Metric', value_name='Score')
    sns.barplot(x='Metric', y='Score', hue='Model', data=results_df_melted, palette='viridis')
    plt.title('Model Performance Comparison')
    plt.ylim(0, 1.1)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig('graphs/model_comparison.png')
    plt.close()
    
    return rf, xgb_model

def perform_hyperparameter_tuning(X_train, y_train, X_test, y_test):
    print("\\n--- 7. Hyperparameter Tuning (XGBoost) ---")
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [3, 5],
        'learning_rate': [0.05, 0.1]
    }
    
    grid_search = GridSearchCV(estimator=xgb.XGBClassifier(random_state=42, eval_metric='logloss'),
                               param_grid=param_grid, 
                               scoring='f1', 
                               cv=3, 
                               n_jobs=-1)
    
    print("Running GridSearchCV for XGBoost...")
    grid_search.fit(X_train, y_train)
    
    best_xgb = grid_search.best_estimator_
    print(f"Best Parameters: {grid_search.best_params_}")
    
    evaluate_and_save_model(best_xgb, X_test, y_test, 'Tuned XGBoost', 'XGBoost')
    return best_xgb

def run_shap_analysis(best_model, X_test):
    print("\\n--- 6. Feature Explainability (SHAP) ---")
    explainer = shap.TreeExplainer(best_model)
    shap_values = explainer.shap_values(X_test)
    
    # We must plot it and save
    plt.figure()
    shap.summary_plot(shap_values, X_test, max_display=10, show=False)
    plt.tight_layout()
    plt.savefig('graphs/XGBoost/shap_summary.png', bbox_inches='tight')
    plt.close()
    print("Saved SHAP summary plot to graphs/XGBoost/shap_summary.png")

def make_final_predictions(best_model, X_test, y_test):
    print("\\n--- 8. Final Sample Predictions ---")
    sample = X_test.sample(5, random_state=42)
    sample_actual = y_test.loc[sample.index]
    
    predictions = best_model.predict(sample)
    probabilities = best_model.predict_proba(sample)[:, 1]
    
    pred_df = pd.DataFrame({
        'Actual (1=Yes, 0=No)': sample_actual.values,
        'Predicted': predictions,
        'Probability of Leaving (%)': np.round(probabilities * 100, 2)
    })
    print(pred_df)

def main():
    create_dirs()
    df = load_data()
    perform_eda(df)
    
    X_train, X_test, y_train, y_test, features_df = preprocess_data(df)
    rf_model, xgb_model = train_models(X_train, y_train, X_test, y_test, features_df)
    
    best_xgb = perform_hyperparameter_tuning(X_train, y_train, X_test, y_test)
    
    run_shap_analysis(best_xgb, X_test)
    make_final_predictions(best_xgb, X_test, y_test)
    
    print("\\n--- Pipeline Complete! All outputs and graphs have been generated. ---")

if __name__ == "__main__":
    main()
