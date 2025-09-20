import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score

class CreditScoringModel:
    def __init__(self):
        self.model = None
        self.feature_names = None
        self._load_and_train()

    def _load_and_train(self):
        # Load data from UCI URL (space-separated, no header)
        url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data'
        columns = [
            'checking_status', 'duration', 'credit_history', 'purpose', 'credit_amount',
            'savings', 'employment', 'installment_rate', 'personal_status', 'other_debtors',
            'residence_since', 'property', 'age', 'other_installment', 'housing',
            'existing_credits', 'job', 'num_dependents', 'telephone', 'foreign_worker', 'target'
        ]
        data = pd.read_csv(url, sep=' ', header=None, names=columns)

        # Preprocessing: Remap target (1=good -> 0, 2=bad -> 1)
        data['target'] = data['target'].map({1: 0, 2: 1})

        # Feature Engineering
        # 1. Approximate monthly payment: credit_amount / duration (handle division by zero)
        data['monthly_payment_approx'] = np.where(data['duration'] > 0, data['credit_amount'] / data['duration'], 0)
        
        # 2. Log transform credit_amount (add 1 to avoid log(0))
        data['credit_amount_log'] = np.log(data['credit_amount'] + 1)
        
        # 3. Bin age into groups (young: <30, middle: 30-50, senior: >50)
        data['age_group'] = pd.cut(data['age'], bins=[0, 30, 50, np.inf], labels=['young', 'middle', 'senior'])

        # Identify categorical columns (including new age_group)
        categoricals = data.select_dtypes(include=['object', 'category']).columns.tolist()

        # One-hot encode categoricals
        data = pd.get_dummies(data, columns=categoricals, drop_first=True)

        # Features and target
        self.feature_names = data.drop('target', axis=1).columns.tolist()
        X = data.drop('target', axis=1)
        y = data['target']

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

        # Train and evaluate models
        models = {
            'Logistic Regression': LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42),
            'Decision Tree': DecisionTreeClassifier(class_weight='balanced', random_state=42),
            'Random Forest': RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
        }

        best_auc = 0
        for name, model in models.items():
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:, 1]
            
            precision = precision_score(y_test, y_pred)
            recall = recall_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            auc = roc_auc_score(y_test, y_prob)
            
            print(f"{name} Metrics:")
            print(f"  Precision: {precision:.4f}")
            print(f"  Recall: {recall:.4f}")
            print(f"  F1-Score: {f1:.4f}")
            print(f"  ROC-AUC: {auc:.4f}\n")
            
            # Select best model based on ROC-AUC
            if auc > best_auc:
                best_auc = auc
                self.model = model

        print(f"Selected Best Model: Random Forest (or whichever has highest AUC)")

    def predict(self, patient_data):
        """
        Predict credit risk for new data.
        patient_data: dict with feature names as keys (must match self.feature_names after preprocessing)
        Returns: tuple (prediction, probability of bad credit)
        """
        # Convert input dict to DataFrame and apply same preprocessing
        input_df = pd.DataFrame([patient_data])
        
        # Apply feature engineering
        input_df['monthly_payment_approx'] = np.where(input_df['duration'] > 0, input_df['credit_amount'] / input_df['duration'], 0)
        input_df['credit_amount_log'] = np.log(input_df['credit_amount'] + 1)
        input_df['age_group'] = pd.cut(input_df['age'], bins=[0, 30, 50, np.inf], labels=['young', 'middle', 'senior'])
        
        # One-hot encode (align with training columns)
        input_df = pd.get_dummies(input_df)
        input_df = input_df.reindex(columns=self.feature_names, fill_value=0)
        
        prediction = self.model.predict(input_df)[0]
        probability = self.model.predict_proba(input_df)[0][1]
        return prediction, probability

if __name__ == "__main__":
    scorer = CreditScoringModel()
    
    # Example prediction (replace with actual values; use original categorical codes from UCI docs)
    # Example: A person with no checking account (A14), 24 months duration, critical credit history (A34), etc.
    example_data = {
        'checking_status': 'A14',  # no checking account
        'duration': 24,
        'credit_history': 'A34',  # critical/other existing credit
        'purpose': 'A40',  # car
        'credit_amount': 2500,
        'savings': 'A61',  # <100
        'employment': 'A73',  # 1-4 years
        'installment_rate': 4,
        'personal_status': 'A93',  # male single
        'other_debtors': 'A101',  # none
        'residence_since': 2,
        'property': 'A121',  # real estate
        'age': 35,
        'other_installment': 'A143',  # none
        'housing': 'A152',  # own
        'existing_credits': 1,
        'job': 'A173',  # skilled
        'num_dependents': 1,
        'telephone': 'A191',  # none
        'foreign_worker': 'A201'  # yes
    }
    pred, prob = scorer.predict(example_data)
    print(f"Predicted Credit Risk: {'Bad' if pred == 1 else 'Good'} (Probability of Bad: {prob:.4f})")