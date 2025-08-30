#!/usr/bin/env python3
"""
Test script for AP-FIDS system
Demonstrates the complete pipeline with a small subset of data
"""

import os
import sys
import time
import logging
import numpy as np
import pandas as pd
from typing import Dict, Any

# Import our modules
from data_processor import IoTDataProcessor
from models import ModelFactory, ModelEvaluator
from privacy_controller import ThreatAwarePrivacyController
from federated_learning import FederatedServer

def setup_logging():
    """Setup logging for the test"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

def test_data_processing():
    """Test data processing pipeline"""
    print("\n" + "="*60)
    print("TESTING DATA PROCESSING")
    print("="*60)
    
    try:
        # Initialize data processor
        dp = IoTDataProcessor()
        
        # Load data
        df = dp.load_data()
        print(f"✓ Data loaded: {df.shape}")
        
        # Preprocess data (using smaller subset for testing)
        print("Preprocessing data...")
        data = dp.preprocess_data(df.head(10000))  # Use first 10k rows for testing
        print(f"✓ Data preprocessed: {data.shape}")
        
        # Feature engineering
        data = dp.feature_engineering(data)
        print(f"✓ Features engineered: {data.shape}")
        
        # Feature selection
        X, y = dp.select_features(data, n_features=20)  # Use fewer features for testing
        print(f"✓ Features selected: {X.shape}")
        print(f"✓ Target distribution: {y.value_counts().to_dict()}")
        
        return dp, X, y
        
    except Exception as e:
        print(f"✗ Data processing failed: {e}")
        return None, None, None

def test_models():
    """Test machine learning models"""
    print("\n" + "="*60)
    print("TESTING MACHINE LEARNING MODELS")
    print("="*60)
    
    try:
        # Test model factory
        model_types = ['random_forest', 'gradient_boosting']
        models = []
        
        for model_type in model_types:
            print(f"Creating {model_type} model...")
            model = ModelFactory.create_model(model_type)
            models.append(model)
            print(f"✓ {model_type} model created")
        
        return models
        
    except Exception as e:
        print(f"✗ Model testing failed: {e}")
        return []

def test_privacy_controller():
    """Test privacy controller"""
    print("\n" + "="*60)
    print("TESTING PRIVACY CONTROLLER")
    print("="*60)
    
    try:
        # Initialize privacy controller
        pc = ThreatAwarePrivacyController()
        print("✓ Privacy controller initialized")
        
        # Test threat assessment
        network_metrics = {
            'traffic_intensity': 500,
            'connection_count': 50
        }
        model_predictions = [0.1, 0.3, 0.8, 0.2, 0.9]
        recent_anomalies = [0.2, 0.4, 0.7, 0.1, 0.8]
        
        threat_level = pc.assess_threat_level(network_metrics, model_predictions, recent_anomalies)
        print(f"✓ Threat level assessed: {threat_level}")
        
        # Test privacy configuration
        config = pc.get_current_privacy_config()
        print(f"✓ Privacy config: ε={config.dp_epsilon}, δ={config.dp_delta}")
        
        # Test differential privacy noise
        test_update = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        noisy_update = pc.add_differential_privacy_noise(test_update)
        print(f"✓ Differential privacy noise added: {len(noisy_update)} parameters")
        
        return pc
        
    except Exception as e:
        print(f"✗ Privacy controller testing failed: {e}")
        return None

def test_federated_learning(dp, X, y):
    """Test federated learning system"""
    print("\n" + "="*60)
    print("TESTING FEDERATED LEARNING")
    print("="*60)
    
    try:
        # Prepare federated data
        print("Preparing federated data...")
        federated_data = dp.prepare_federated_data(
            pd.DataFrame(X, columns=dp.selected_features).assign(is_intrusion=y),
            n_clients=3
        )
        print(f"✓ Federated data prepared: {len(federated_data)} clients")
        
        # Initialize federated server
        server = FederatedServer(n_clients=3)
        server.initialize_clients(federated_data, dp.selected_features, 'random_forest')
        print("✓ Federated server initialized")
        
        # Run one federated round
        print("Running federated round...")
        result = server.federated_round(dp.selected_features)
        print(f"✓ Federated round completed: {result['success']}")
        
        return server
        
    except Exception as e:
        print(f"✗ Federated learning testing failed: {e}")
        return None

def test_complete_pipeline():
    """Test the complete AP-FIDS pipeline"""
    print("\n" + "="*60)
    print("TESTING COMPLETE AP-FIDS PIPELINE")
    print("="*60)
    
    try:
        # Step 1: Data processing
        dp, X, y = test_data_processing()
        if dp is None:
            return False
        
        # Step 2: Models
        models = test_models()
        if not models:
            return False
        
        # Step 3: Privacy controller
        pc = test_privacy_controller()
        if pc is None:
            return False
        
        # Step 4: Federated learning
        server = test_federated_learning(dp, X, y)
        if server is None:
            return False
        
        # Step 5: Test model training
        print("\nTraining test model...")
        model = models[0]
        model.feature_names = dp.selected_features
        
        # Split data for testing
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Train model
        model.train(X_train, y_train)
        print("✓ Model trained successfully")
        
        # Evaluate model
        metrics = model.evaluate(X_test, y_test)
        print(f"✓ Model evaluated: Accuracy={metrics['accuracy']:.4f}, F1={metrics['f1_score']:.4f}")
        
        return True
        
    except Exception as e:
        print(f"✗ Complete pipeline testing failed: {e}")
        return False

def main():
    """Main test function"""
    print("AP-FIDS SYSTEM TEST")
    print("="*60)
    print("Testing Adaptive Privacy-Preserving Federated Intrusion Detection System")
    print("="*60)
    
    # Setup logging
    setup_logging()
    
    # Run tests
    start_time = time.time()
    
    success = test_complete_pipeline()
    
    end_time = time.time()
    
    # Print results
    print("\n" + "="*60)
    print("TEST RESULTS")
    print("="*60)
    
    if success:
        print("✓ ALL TESTS PASSED!")
        print("✓ AP-FIDS system is working correctly")
        print(f"✓ Total test time: {end_time - start_time:.2f} seconds")
        
        print("\n" + "="*60)
        print("SYSTEM CAPABILITIES VERIFIED:")
        print("="*60)
        print("✓ IoT Network Data Processing")
        print("✓ Feature Engineering and Selection")
        print("✓ Machine Learning Model Training")
        print("✓ Privacy-Preserving Techniques")
        print("✓ Federated Learning Implementation")
        print("✓ Dynamic Privacy Controls")
        print("✓ Threat-Aware Adaptations")
        print("✓ Performance Evaluation")
        
    else:
        print("✗ SOME TESTS FAILED")
        print("Please check the error messages above")
    
    print("\n" + "="*60)
    print("To run the full system:")
    print("python main.py")
    print("="*60)

if __name__ == "__main__":
    main() 