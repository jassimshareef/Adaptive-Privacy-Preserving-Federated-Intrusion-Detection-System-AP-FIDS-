#!/usr/bin/env python3
"""
Quick evaluation script for AP-FIDS
Runs only Random Forest and Gradient Boosting for fast results
"""

import os
import sys
import time
import logging
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Any

# Import our modules
from data_processor import IoTDataProcessor
from models import ModelFactory, ModelEvaluator
from privacy_controller import ThreatAwarePrivacyController
from federated_learning import FederatedServer

def setup_logging():
    """Setup logging"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

def quick_evaluation():
    """Run quick evaluation with only fast models"""
    print("="*80)
    print("AP-FIDS QUICK EVALUATION")
    print("="*80)
    
    start_time = time.time()
    
    try:
        # Step 1: Data Processing
        print("\n1. Processing IoT Network Data...")
        dp = IoTDataProcessor()
        processed_data = dp.process_pipeline(
            test_size=0.2,
            n_features=20,
            balance_method='smote'
        )
        print(f"✓ Data processed: {processed_data['X_train'].shape[0]} training samples")
        
        # Step 2: Train Models (Only Fast Ones)
        print("\n2. Training Machine Learning Models...")
        model_types = ['random_forest']
        models = []
        
        for model_type in model_types:
            print(f"  Training {model_type}...")
            model = ModelFactory.create_model(model_type)
            model.feature_names = processed_data['feature_names']
            model.train(processed_data['X_train'], processed_data['y_train'])
            models.append(model)
            print(f"  ✓ {model_type} trained")
        
        # Step 3: Evaluate Models
        print("\n3. Evaluating Models...")
        evaluator = ModelEvaluator()
        
        for model in models:
            evaluator.evaluate_model(
                model, 
                processed_data['X_test'], 
                processed_data['y_test']
            )
        
        # Print results
        evaluator.print_comparison()
        
        # Step 4: Privacy Controller Test
        print("\n4. Testing Privacy Controller...")
        pc = ThreatAwarePrivacyController()
        
        # Simulate some network metrics
        network_metrics = {
            'traffic_intensity': 500,
            'connection_count': 50
        }
        model_predictions = [0.1, 0.3, 0.8, 0.2, 0.9]
        recent_anomalies = [0.2, 0.4, 0.7, 0.1, 0.8]
        
        threat_level = pc.assess_threat_level(network_metrics, model_predictions, recent_anomalies)
        print(f"  ✓ Threat level: {threat_level}")
        
        config = pc.get_current_privacy_config()
        print(f"  ✓ Privacy config: ε={config.dp_epsilon}, δ={config.dp_delta}")
        
        # Step 5: Federated Learning (Quick Test)
        print("\n5. Testing Federated Learning...")
        server = FederatedServer(n_clients=2)
        
        # Use smaller subset for federated learning
        federated_data = processed_data['federated_data'][:2]  # Only 2 clients
        server.initialize_clients(federated_data, processed_data['feature_names'], 'random_forest')
        
        # Run one federated round
        result = server.federated_round(processed_data['feature_names'])
        print(f"  ✓ Federated round completed: {result['success']}")
        
        # Step 6: Generate Results
        print("\n6. Generating Results and Visualizations...")
        
        # Create results directory
        results_dir = 'quick_results'
        if not os.path.exists(results_dir):
            os.makedirs(results_dir)
        
        # Save model comparison
        comparison_df = evaluator.compare_models(
            models, processed_data['X_test'], processed_data['y_test']
        )
        comparison_df.to_csv(f'{results_dir}/model_comparison.csv', index=False)
        print(f"  ✓ Model comparison saved to {results_dir}/model_comparison.csv")
        
        # Save privacy analysis
        privacy_stats = pc.get_status_report()
        with open(f'{results_dir}/privacy_analysis.json', 'w') as f:
            json.dump(privacy_stats, f, indent=2, default=str)
        print(f"  ✓ Privacy analysis saved to {results_dir}/privacy_analysis.json")
        
        # Generate plots
        generate_quick_plots(comparison_df, privacy_stats, results_dir)
        
        # Generate summary report
        generate_summary_report(models, evaluator, pc, server, results_dir, start_time)
        
        end_time = time.time()
        
        print("\n" + "="*80)
        print("QUICK EVALUATION COMPLETED SUCCESSFULLY!")
        print("="*80)
        print(f"Total time: {end_time - start_time:.2f} seconds")
        print(f"Results saved to: {results_dir}/")
        print("="*80)
        
        return True
        
    except Exception as e:
        print(f"\nError in quick evaluation: {e}")
        return False

def generate_quick_plots(comparison_df, privacy_stats, results_dir):
    """Generate quick visualization plots"""
    plots_dir = f'{results_dir}/plots'
    if not os.path.exists(plots_dir):
        os.makedirs(plots_dir)
    
    # Plot 1: Model Performance Comparison
    plt.figure(figsize=(10, 6))
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    x = np.arange(len(metrics))
    width = 0.35
    
    for i, model in enumerate(comparison_df['Model']):
        values = [comparison_df.iloc[i][metric] for metric in metrics]
        plt.bar(x + i*width, values, width, label=model, alpha=0.8)
    
    plt.xlabel('Metrics')
    plt.ylabel('Score')
    plt.title('Model Performance Comparison')
    plt.xticks(x + width/2, metrics)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{plots_dir}/model_performance.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot 2: Privacy Configuration
    plt.figure(figsize=(8, 6))
    config = privacy_stats['current_privacy_config']
    labels = ['ε (Epsilon)', 'δ (Delta)', 'Encryption (bits)', 'Aggregation Freq', 'Noise Scale']
    values = [config['dp_epsilon'], config['dp_delta']*1e6, config['encryption_strength'], 
              config['aggregation_frequency'], config['noise_scale']]
    
    plt.bar(labels, values, color=['blue', 'green', 'red', 'orange', 'purple'], alpha=0.7)
    plt.title('Current Privacy Configuration')
    plt.ylabel('Value')
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{plots_dir}/privacy_config.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Plots saved to {plots_dir}/")

def generate_summary_report(models, evaluator, pc, server, results_dir, start_time):
    """Generate a summary report"""
    report = {
        'evaluation_summary': {
            'models_tested': [model.model_name for model in models],
            'best_model': evaluator.get_best_model(),
            'total_evaluation_time': time.time() - start_time
        },
        'model_performance': evaluator.results,
        'privacy_status': pc.get_status_report(),
        'federated_status': server.get_federated_statistics() if server else None
    }
    
    with open(f'{results_dir}/summary_report.json', 'w') as f:
        json.dump(report, f, indent=2, default=str)
    
    print(f"  ✓ Summary report saved to {results_dir}/summary_report.json")

def main():
    """Main function"""
    setup_logging()
    success = quick_evaluation()
    
    if success:
        print("\n📊 EVALUATION METRICS LOCATION:")
        print("="*50)
        print("📁 quick_results/")
        print("  ├── model_comparison.csv          # Model performance metrics")
        print("  ├── privacy_analysis.json         # Privacy configuration & stats")
        print("  ├── summary_report.json           # Complete evaluation summary")
        print("  └── plots/")
        print("      ├── model_performance.png     # Model comparison chart")
        print("      └── privacy_config.png        # Privacy settings visualization")
        print("="*50)
    else:
        print("\n❌ Evaluation failed. Check error messages above.")

if __name__ == "__main__":
    main() 