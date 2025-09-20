import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import numpy as np

class DiseasePredictor:
    def __init__(self):
        # Initialize dictionaries to store models and feature names
        self.models = {}
        self.feature_names = {}
        self._load_and_train_models()

    def _load_and_train_models(self):
        # 1. Heart Disease Dataset
        url_heart = 'https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data'
        heart_columns = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target']
        heart_data = pd.read_csv(url_heart, header=None, names=heart_columns)
        heart_data = heart_data.replace('?', np.nan).dropna().apply(pd.to_numeric)
        heart_data['target'] = heart_data['target'].apply(lambda x: 1 if x > 0 else 0)
        X_heart = heart_data.drop('target', axis=1)
        y_heart = heart_data['target']
        X_train_heart, X_test_heart, y_train_heart, y_test_heart = train_test_split(X_heart, y_heart, test_size=0.2, random_state=42)
        heart_model = RandomForestClassifier(n_estimators=100, random_state=42)
        heart_model.fit(X_train_heart, y_train_heart)
        self.models['heart'] = heart_model
        self.feature_names['heart'] = X_heart.columns.tolist()
        print(f"Heart Disease Test Accuracy: {accuracy_score(y_test_heart, heart_model.predict(X_test_heart)):.2f}")

        # 2. Diabetes Dataset
        url_diabetes = 'https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv'
        diabetes_columns = ['pregnancies', 'glucose', 'blood_pressure', 'skin_thickness', 'insulin', 'bmi', 'diabetes_pedigree', 'age', 'outcome']
        diabetes_data = pd.read_csv(url_diabetes, header=None, names=diabetes_columns)
        for col in ['glucose', 'blood_pressure', 'skin_thickness', 'insulin', 'bmi']:
            diabetes_data[col] = diabetes_data[col].replace(0, diabetes_data[col].mean())
        X_diabetes = diabetes_data.drop('outcome', axis=1)
        y_diabetes = diabetes_data['outcome']
        X_train_diabetes, X_test_diabetes, y_train_diabetes, y_test_diabetes = train_test_split(X_diabetes, y_diabetes, test_size=0.2, random_state=42)
        diabetes_model = RandomForestClassifier(n_estimators=100, random_state=42)
        diabetes_model.fit(X_train_diabetes, y_train_diabetes)
        self.models['diabetes'] = diabetes_model
        self.feature_names['diabetes'] = X_diabetes.columns.tolist()
        print(f"Diabetes Test Accuracy: {accuracy_score(y_test_diabetes, diabetes_model.predict(X_test_diabetes)):.2f}")

        # 3. Breast Cancer Dataset
        url_breast = 'https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/breast-cancer-wisconsin.data'
        breast_columns = ['id', 'clump_thickness', 'uniform_cell_size', 'uniform_cell_shape', 'marginal_adhesion', 
                          'single_epithelial_size', 'bare_nuclei', 'bland_chromatin', 'normal_nucleoli', 'mitoses', 'class']
        breast_data = pd.read_csv(url_breast, header=None, names=breast_columns)
        breast_data = breast_data.drop('id', axis=1).replace('?', np.nan).dropna().apply(pd.to_numeric)
        breast_data['class'] = breast_data['class'].apply(lambda x: 1 if x == 4 else 0)
        X_breast = breast_data.drop('class', axis=1)
        y_breast = breast_data['class']
        X_train_breast, X_test_breast, y_train_breast, y_test_breast = train_test_split(X_breast, y_breast, test_size=0.2, random_state=42)
        breast_model = RandomForestClassifier(n_estimators=100, random_state=42)
        breast_model.fit(X_train_breast, y_train_breast)
        self.models['breast_cancer'] = breast_model
        self.feature_names['breast_cancer'] = X_breast.columns.tolist()
        print(f"Breast Cancer Test Accuracy: {accuracy_score(y_test_breast, breast_model.predict(X_test_breast)):.2f}")

    def predict(self, disease, patient_data):
        """
        Predict disease probability for a patient.
        disease: str ('heart', 'diabetes', 'breast_cancer')
        patient_data: list of feature values in the order of feature_names[disease]
        Returns: tuple (prediction, probability of disease)
        """
        if disease not in self.models:
            raise ValueError("Disease must be 'heart', 'diabetes', or 'breast_cancer'")
        if len(patient_data) != len(self.feature_names[disease]):
            raise ValueError(f"Expected {len(self.feature_names[disease])} features for {disease}, got {len(patient_data)}")
        
        model = self.models[disease]
        patient_data = np.array(patient_data).reshape(1, -1)
        prediction = model.predict(patient_data)[0]
        probability = model.predict_proba(patient_data)[0][1]
        return prediction, probability

if __name__ == "__main__":
    predictor = DiseasePredictor()
    
    # Example predictions
    # Heart Disease: [age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]
    heart_patient = [55, 1, 0, 130, 250, 0, 1, 150, 0, 1.5, 1, 0, 2]
    pred, prob = predictor.predict('heart', heart_patient)
    print(f"Heart Disease: {'Yes' if pred == 1 else 'No'} (Probability: {prob:.2f})")
    
    # Diabetes: [pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, diabetes_pedigree, age]
    diabetes_patient = [6, 148, 72, 35, 0, 33.6, 0.627, 50]
    pred, prob = predictor.predict('diabetes', diabetes_patient)
    print(f"Diabetes: {'Yes' if pred == 1 else 'No'} (Probability: {prob:.2f})")
    
    # Breast Cancer: [clump_thickness, uniform_cell_size, uniform_cell_shape, marginal_adhesion, single_epithelial_size, bare_nuclei, bland_chromatin, normal_nucleoli, mitoses]
    breast_patient = [5, 1, 1, 1, 2, 1, 3, 1, 1]
    pred, prob = predictor.predict('breast_cancer', breast_patient)
    print(f"Breast Cancer: {'Malignant' if pred == 1 else 'Benign'} (Probability of Malignant: {prob:.2f})")