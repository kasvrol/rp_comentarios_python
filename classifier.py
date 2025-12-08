import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import joblib


class CommentClassifier:
    
    def __init__(self, model_type='svm'):
        self.model_type = model_type
        self.model = None
        self.model_name = model_type
        
        if model_type == 'svm':
            self.model = SVC(kernel='rbf', probability=True, random_state=42)
        elif model_type == 'random_forest':
            self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        elif model_type == 'logistic':
            self.model = LogisticRegression(max_iter=1000, random_state=42)
        elif model_type == 'naive_bayes':
            self.model = GaussianNB()
        else:
            raise ValueError(f"Tipo de modelo desconhecido: {model_type}")
    
    def train(self, X, y, test_size=0.2, random_state=42):
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"Treinando modelo {self.model_name}...")
        self.model.fit(X_train, y_train)
        
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1_score': f1_score(y_test, y_pred, zero_division=0),
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
            'train_size': len(X_train),
            'test_size': len(X_test)
        }
        
        return metrics
    
    def cross_validate(self, X, y, cv=5):
        scores = cross_val_score(self.model, X, y, cv=cv, scoring='accuracy')
        return scores.mean(), scores.std()
    
    def predict(self, X):
        return self.model.predict(X)
    
    def predict_proba(self, X):
        return self.model.predict_proba(X)
    
    def save_model(self, filepath):
        joblib.dump(self.model, filepath)
        print(f"Modelo salvo em {filepath}")
    
    def load_model(self, filepath):
        self.model = joblib.load(filepath)
        print(f"Modelo carregado de {filepath}")


def compare_models(X, y, test_size=0.2):
    models = ['svm', 'random_forest', 'logistic', 'naive_bayes']
    results = {}
    
    for model_type in models:
        print(f"\n{'='*50}")
        print(f"Avaliando modelo: {model_type}")
        print(f"{'='*50}")
        
        classifier = CommentClassifier(model_type=model_type)
        metrics = classifier.train(X, y, test_size=test_size)
        results[model_type] = {
            'metrics': metrics,
            'classifier': classifier
        }
        
        print(f"Acurácia: {metrics['accuracy']:.4f}")
        print(f"Precisão: {metrics['precision']:.4f}")
        print(f"Recall: {metrics['recall']:.4f}")
        print(f"F1-Score: {metrics['f1_score']:.4f}")
        print(f"Matriz de Confusão: {metrics['confusion_matrix']}")
    
    return results
