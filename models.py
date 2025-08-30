import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn.model_selection import cross_val_score, GridSearchCV
import joblib
import os
from typing import Dict, List, Tuple, Any
import logging

class IntrusionDetectionModel:
    """
    Base class for intrusion detection models with privacy-preserving capabilities
    """
    
    def __init__(self, model_name: str = "base_model"):
        self.model_name = model_name
        self.model = None
        self.is_trained = False
        self.feature_names = None
        self.class_names = ['Normal', 'Intrusion']
        
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray, **kwargs):
        """Train the model"""
        raise NotImplementedError("Subclasses must implement train method")
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions"""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Get prediction probabilities"""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        if hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(X)
        else:
            # For models without predict_proba, return binary predictions
            predictions = self.predict(X)
            proba = np.zeros((len(predictions), 2))
            proba[:, 0] = 1 - predictions  # Normal probability
            proba[:, 1] = predictions      # Intrusion probability
            return proba
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
        """Evaluate model performance"""
        if not self.is_trained:
            raise ValueError("Model must be trained before evaluation")
        
        y_pred = self.predict(X_test)
        y_proba = self.predict_proba(X_test)[:, 1]  # Probability of intrusion
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='weighted'),
            'recall': recall_score(y_test, y_pred, average='weighted'),
            'f1_score': f1_score(y_test, y_pred, average='weighted'),
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist()
        }
        
        return metrics
    
    def save_model(self, filepath: str):
        """Save the trained model"""
        if not self.is_trained:
            raise ValueError("Cannot save untrained model")
        
        model_data = {
            'model': self.model,
            'model_name': self.model_name,
            'feature_names': self.feature_names,
            'class_names': self.class_names,
            'is_trained': self.is_trained
        }
        
        joblib.dump(model_data, filepath)
        self.logger.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load a trained model"""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file {filepath} not found")
        
        model_data = joblib.load(filepath)
        self.model = model_data['model']
        self.model_name = model_data['model_name']
        self.feature_names = model_data['feature_names']
        self.class_names = model_data['class_names']
        self.is_trained = model_data['is_trained']
        
        self.logger.info(f"Model loaded from {filepath}")
    
    def get_feature_importance(self) -> Dict[str, float]:
        """Get feature importance if available"""
        if not self.is_trained or self.feature_names is None:
            return {}
        
        if hasattr(self.model, 'feature_importances_'):
            importance_dict = dict(zip(self.feature_names, self.model.feature_importances_))
            return dict(sorted(importance_dict.items(), key=lambda x: x[1], reverse=True))
        elif hasattr(self.model, 'coef_'):
            importance_dict = dict(zip(self.feature_names, np.abs(self.model.coef_[0])))
            return dict(sorted(importance_dict.items(), key=lambda x: x[1], reverse=True))
        else:
            return {}

class RandomForestIDS(IntrusionDetectionModel):
    """Random Forest-based Intrusion Detection System"""
    
    def __init__(self, **kwargs):
        super().__init__("RandomForest")
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=-1,
            **kwargs
        )
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray, **kwargs):
        """Train Random Forest model"""
        self.logger.info("Training Random Forest model...")
        self.model.fit(X_train, y_train)
        self.is_trained = True
        self.logger.info("Random Forest model training completed")

class GradientBoostingIDS(IntrusionDetectionModel):
    """Gradient Boosting-based Intrusion Detection System"""
    
    def __init__(self, **kwargs):
        super().__init__("GradientBoosting")
        self.model = GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=6,
            random_state=42,
            **kwargs
        )
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray, **kwargs):
        """Train Gradient Boosting model"""
        self.logger.info("Training Gradient Boosting model...")
        self.model.fit(X_train, y_train)
        self.is_trained = True
        self.logger.info("Gradient Boosting model training completed")

class SVMIDS(IntrusionDetectionModel):
    """Support Vector Machine-based Intrusion Detection System"""
    
    def __init__(self, **kwargs):
        super().__init__("SVM")
        self.model = SVC(
            kernel='rbf',
            C=1.0,
            gamma='scale',
            probability=True,
            random_state=42,
            **kwargs
        )
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray, **kwargs):
        """Train SVM model"""
        self.logger.info("Training SVM model...")
        self.model.fit(X_train, y_train)
        self.is_trained = True
        self.logger.info("SVM model training completed")

class NeuralNetworkIDS(IntrusionDetectionModel):
    """Neural Network-based Intrusion Detection System"""
    
    def __init__(self, **kwargs):
        super().__init__("NeuralNetwork")
        self.model = MLPClassifier(
            hidden_layer_sizes=(100, 50, 25),
            activation='relu',
            solver='adam',
            alpha=0.001,
            learning_rate='adaptive',
            max_iter=500,
            random_state=42,
            **kwargs
        )
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray, **kwargs):
        """Train Neural Network model"""
        self.logger.info("Training Neural Network model...")
        self.model.fit(X_train, y_train)
        self.is_trained = True
        self.logger.info("Neural Network model training completed")

class EnsembleIDS(IntrusionDetectionModel):
    """Ensemble-based Intrusion Detection System combining multiple models"""
    
    def __init__(self, models: List[IntrusionDetectionModel] = None):
        super().__init__("Ensemble")
        
        if models is None:
            # Default ensemble with multiple models
            self.base_models = [
                RandomForestClassifier(n_estimators=100, random_state=42),
                GradientBoostingClassifier(n_estimators=100, random_state=42),
                LogisticRegression(random_state=42),
                SVC(probability=True, random_state=42)
            ]
        else:
            self.base_models = [model.model for model in models]
        
        # Create voting classifier
        self.model = VotingClassifier(
            estimators=[(f'model_{i}', model) for i, model in enumerate(self.base_models)],
            voting='soft'
        )
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray, **kwargs):
        """Train ensemble model"""
        self.logger.info("Training Ensemble model...")
        self.model.fit(X_train, y_train)
        self.is_trained = True
        self.logger.info("Ensemble model training completed")

class ModelFactory:
    """Factory class for creating different types of intrusion detection models"""
    
    @staticmethod
    def create_model(model_type: str, **kwargs) -> IntrusionDetectionModel:
        """Create a model instance based on type"""
        model_types = {
            'random_forest': RandomForestIDS,
            'gradient_boosting': GradientBoostingIDS,
            'svm': SVMIDS,
            'neural_network': NeuralNetworkIDS,
            'ensemble': EnsembleIDS
        }
        
        if model_type not in model_types:
            raise ValueError(f"Unknown model type: {model_type}. Available types: {list(model_types.keys())}")
        
        return model_types[model_type](**kwargs)
    
    @staticmethod
    def create_ensemble_from_models(models: List[IntrusionDetectionModel]) -> EnsembleIDS:
        """Create ensemble from list of trained models"""
        return EnsembleIDS(models)

class ModelEvaluator:
    """Class for comprehensive model evaluation and comparison"""
    
    def __init__(self):
        self.results = {}
        self.logger = logging.getLogger(__name__)
    
    def evaluate_model(self, model: IntrusionDetectionModel, X_test: np.ndarray, 
                      y_test: np.ndarray, model_name: str = None) -> Dict[str, Any]:
        """Evaluate a single model"""
        if model_name is None:
            model_name = model.model_name
        
        self.logger.info(f"Evaluating {model_name}...")
        
        # Get predictions and probabilities
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        metrics = {
            'model_name': model_name,
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='weighted'),
            'recall': recall_score(y_test, y_pred, average='weighted'),
            'f1_score': f1_score(y_test, y_pred, average='weighted'),
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
            'classification_report': classification_report(y_test, y_pred, output_dict=True)
        }
        
        # Store results
        self.results[model_name] = metrics
        
        return metrics
    
    def compare_models(self, models: List[IntrusionDetectionModel], X_test: np.ndarray, 
                      y_test: np.ndarray) -> pd.DataFrame:
        """Compare multiple models and return comparison DataFrame"""
        results = []
        
        for model in models:
            metrics = self.evaluate_model(model, X_test, y_test)
            results.append({
                'Model': metrics['model_name'],
                'Accuracy': metrics['accuracy'],
                'Precision': metrics['precision'],
                'Recall': metrics['recall'],
                'F1-Score': metrics['f1_score']
            })
        
        comparison_df = pd.DataFrame(results)
        comparison_df = comparison_df.sort_values('F1-Score', ascending=False)
        
        return comparison_df
    
    def get_best_model(self, metric: str = 'f1_score') -> Tuple[str, float]:
        """Get the best performing model based on specified metric"""
        if not self.results:
            raise ValueError("No evaluation results available")
        
        best_model = None
        best_score = -1
        
        for model_name, metrics in self.results.items():
            score = metrics.get(metric, 0)
            if score > best_score:
                best_score = score
                best_model = model_name
        
        return best_model, best_score
    
    def print_comparison(self):
        """Print model comparison results"""
        if not self.results:
            print("No evaluation results available")
            return
        
        print("\n" + "="*80)
        print("MODEL COMPARISON RESULTS")
        print("="*80)
        
        for model_name, metrics in self.results.items():
            print(f"\n{model_name}:")
            print(f"  Accuracy:  {metrics['accuracy']:.4f}")
            print(f"  Precision: {metrics['precision']:.4f}")
            print(f"  Recall:    {metrics['recall']:.4f}")
            print(f"  F1-Score:  {metrics['f1_score']:.4f}")
        
        best_model, best_score = self.get_best_model()
        print(f"\nBest Model (F1-Score): {best_model} ({best_score:.4f})")
        print("="*80) 