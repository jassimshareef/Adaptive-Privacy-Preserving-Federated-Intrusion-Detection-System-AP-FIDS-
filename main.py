#!/usr/bin/env python3
"""
Adaptive Privacy-Preserving Federated Intrusion Detection System (AP-FIDS)
Main application for IoT network security with dynamic privacy controls
"""

import os
import sys
import time
import logging
import argparse
import json
from typing import Dict, List, Any
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Import our modules
from data_processor import IoTDataProcessor
from models import ModelFactory, ModelEvaluator
from privacy_controller import ThreatAwarePrivacyController
from federated_learning import FederatedServer

class APFIDS:
    """
    Adaptive Privacy-Preserving Federated Intrusion Detection System
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or self._default_config()
        self.data_processor = IoTDataProcessor()
        self.privacy_controller = ThreatAwarePrivacyController()
        self.federated_server = None
        self.model_evaluator = ModelEvaluator()
        
        # Setup logging
        self._setup_logging()
        self.logger = logging.getLogger(__name__)
        
        # Results storage
        self.results = {}
        self.training_history = []
        
    def _default_config(self) -> Dict[str, Any]:
        """Default configuration for AP-FIDS"""
        return {
            'data_path': 'ciciot2022.parquet',
            'n_clients': 5,
            'n_rounds': 10,
            'model_type': 'random_forest',
            'n_features': 30,
            'test_size': 0.2,
            'balance_method': 'smote',
            'output_dir': 'results',
            'save_models': True,
            'plot_results': True
        }
    
    def _setup_logging(self):
        """Setup logging configuration"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler('ap_fids.log'),
                logging.StreamHandler(sys.stdout)
            ]
        )
    
    def _create_output_dir(self):
        """Create output directory for results"""
        if not os.path.exists(self.config['output_dir']):
            os.makedirs(self.config['output_dir'])
            self.logger.info(f"Created output directory: {self.config['output_dir']}")
    
    def preprocess_data(self) -> Dict[str, Any]:
        """Preprocess IoT network data"""
        self.logger.info("Starting data preprocessing...")
        
        try:
            # Run complete preprocessing pipeline
            processed_data = self.data_processor.process_pipeline(
                test_size=self.config['test_size'],
                n_features=self.config['n_features'],
                balance_method=self.config['balance_method']
            )
            
            # Save preprocessor
            if self.config['save_models']:
                self.data_processor.save_preprocessor(
                    os.path.join(self.config['output_dir'], 'preprocessor.pkl')
                )
            
            self.logger.info("Data preprocessing completed successfully")
            return processed_data
            
        except Exception as e:
            self.logger.error(f"Error in data preprocessing: {e}")
            raise
    
    def train_centralized_models(self, processed_data: Dict[str, Any]) -> List[Any]:
        """Train centralized models for comparison"""
        self.logger.info("Training centralized models...")
        
        models = []
        model_types = ['random_forest', 'gradient_boosting']  # Only fast models
        
        for model_type in model_types:
            try:
                self.logger.info(f"Training {model_type} model...")
                model = ModelFactory.create_model(model_type)
                model.feature_names = processed_data['feature_names']
                model.train(processed_data['X_train'], processed_data['y_train'])
                models.append(model)
                
                # Save model
                if self.config['save_models']:
                    model.save_model(
                        os.path.join(self.config['output_dir'], f'{model_type}_centralized.pkl')
                    )
                
            except Exception as e:
                self.logger.error(f"Error training {model_type} model: {e}")
                continue
        
        self.logger.info(f"Trained {len(models)} centralized models")
        return models
    
    def evaluate_centralized_models(self, models: List[Any], processed_data: Dict[str, Any]):
        """Evaluate centralized models"""
        self.logger.info("Evaluating centralized models...")
        
        # Evaluate each model
        for model in models:
            self.model_evaluator.evaluate_model(
                model, 
                processed_data['X_test'], 
                processed_data['y_test']
            )
        
        # Print comparison
        self.model_evaluator.print_comparison()
        
        # Save results
        if self.config['save_models']:
            comparison_df = self.model_evaluator.compare_models(
                models, processed_data['X_test'], processed_data['y_test']
            )
            comparison_df.to_csv(
                os.path.join(self.config['output_dir'], 'centralized_model_comparison.csv'),
                index=False
            )
    
    def setup_federated_learning(self, processed_data: Dict[str, Any]):
        """Setup federated learning system"""
        self.logger.info("Setting up federated learning system...")
        
        # Initialize federated server
        self.federated_server = FederatedServer(n_clients=self.config['n_clients'])
        
        # Initialize clients with federated data
        self.federated_server.initialize_clients(
            processed_data['federated_data'],
            processed_data['feature_names'],
            self.config['model_type']
        )
        
        self.logger.info("Federated learning system initialized")
    
    def run_federated_training(self, processed_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Run federated learning training"""
        self.logger.info("Starting federated learning training...")
        
        if self.federated_server is None:
            raise ValueError("Federated server not initialized")
        
        # Run federated training
        training_results = self.federated_server.run_federated_training(
            processed_data['feature_names'],
            self.config['n_rounds'],
            processed_data['X_test'],
            processed_data['y_test']
        )
        
        # Store results
        self.training_history = training_results
        
        # Save federated model
        if self.config['save_models']:
            self.federated_server.save_federated_model(
                os.path.join(self.config['output_dir'], 'federated_model.pkl')
            )
        
        self.logger.info("Federated learning training completed")
        return training_results
    
    def analyze_privacy_tradeoffs(self):
        """Analyze privacy-utility trade-offs"""
        self.logger.info("Analyzing privacy-utility trade-offs...")
        
        if self.federated_server is None:
            self.logger.warning("No federated server available for privacy analysis")
            return
        
        # Get privacy statistics
        privacy_stats = self.federated_server.get_federated_statistics()
        
        # Save privacy analysis
        if self.config['save_models']:
            with open(os.path.join(self.config['output_dir'], 'privacy_analysis.json'), 'w') as f:
                json.dump(privacy_stats, f, indent=2, default=str)
        
        # Print privacy summary
        self._print_privacy_summary(privacy_stats)
    
    def _print_privacy_summary(self, privacy_stats: Dict[str, Any]):
        """Print privacy analysis summary"""
        print("\n" + "="*80)
        print("PRIVACY-UTILITY TRADE-OFF ANALYSIS")
        print("="*80)
        
        performance_metrics = privacy_stats.get('privacy_status', {}).get('performance_metrics', {})
        print(f"Average Detection Accuracy: {performance_metrics.get('avg_accuracy', 0):.4f}")
        print(f"Average Privacy Loss: {performance_metrics.get('avg_privacy_loss', 0):.4f}")
        print(f"Trade-off Score: {performance_metrics.get('tradeoff_score', 0):.4f}")
        
        adaptation_stats = privacy_stats.get('privacy_status', {}).get('adaptation_statistics', {})
        print(f"Total Privacy Adaptations: {adaptation_stats.get('total_adaptations', 0)}")
        print(f"Average Adaptation Interval: {adaptation_stats.get('avg_adaptation_interval', 0):.2f} seconds")
        
        print("="*80)
    
    def plot_results(self):
        """Plot training results and performance metrics"""
        if not self.config['plot_results']:
            return
        
        self.logger.info("Generating performance plots...")
        
        try:
            # Create plots directory
            plots_dir = os.path.join(self.config['output_dir'], 'plots')
            if not os.path.exists(plots_dir):
                os.makedirs(plots_dir)
            
            # Plot 1: Training performance over rounds
            self._plot_training_performance(plots_dir)
            
            # Plot 2: Privacy-utility trade-off
            self._plot_privacy_tradeoff(plots_dir)
            
            # Plot 3: Threat level adaptations
            self._plot_threat_adaptations(plots_dir)
            
            self.logger.info("Performance plots generated successfully")
            
        except Exception as e:
            self.logger.error(f"Error generating plots: {e}")
    
    def _plot_training_performance(self, plots_dir: str):
        """Plot training performance over rounds"""
        if not self.training_history:
            return
        
        # Extract performance data
        rounds = []
        accuracies = []
        f1_scores = []
        
        for i, result in enumerate(self.training_history):
            if result.get('success') and result.get('performance'):
                rounds.append(i + 1)
                accuracies.append(result['performance']['accuracy'])
                f1_scores.append(result['performance']['f1_score'])
        
        if not rounds:
            return
        
        plt.figure(figsize=(12, 6))
        
        plt.subplot(1, 2, 1)
        plt.plot(rounds, accuracies, 'b-o', label='Accuracy')
        plt.xlabel('Training Round')
        plt.ylabel('Accuracy')
        plt.title('Training Accuracy Over Rounds')
        plt.legend()
        plt.grid(True)
        
        plt.subplot(1, 2, 2)
        plt.plot(rounds, f1_scores, 'r-o', label='F1-Score')
        plt.xlabel('Training Round')
        plt.ylabel('F1-Score')
        plt.title('Training F1-Score Over Rounds')
        plt.legend()
        plt.grid(True)
        
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, 'training_performance.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_privacy_tradeoff(self, plots_dir: str):
        """Plot privacy-utility trade-off"""
        if self.federated_server is None:
            return
        
        privacy_stats = self.federated_server.get_federated_statistics()
        performance_history = privacy_stats.get('performance_history', [])
        
        if not performance_history:
            return
        
        # Extract data
        accuracies = [p['f1_score'] for p in performance_history]
        privacy_losses = [0.1] * len(accuracies)  # Simplified privacy loss
        
        plt.figure(figsize=(10, 6))
        plt.scatter(privacy_losses, accuracies, alpha=0.7, s=50)
        plt.xlabel('Privacy Loss')
        plt.ylabel('Detection Accuracy (F1-Score)')
        plt.title('Privacy-Utility Trade-off')
        plt.grid(True)
        
        # Add trend line
        z = np.polyfit(privacy_losses, accuracies, 1)
        p = np.poly1d(z)
        plt.plot(privacy_losses, p(privacy_losses), "r--", alpha=0.8)
        
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, 'privacy_tradeoff.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_threat_adaptations(self, plots_dir: str):
        """Plot threat level adaptations over time"""
        if self.federated_server is None:
            return
        
        privacy_stats = self.federated_server.get_federated_statistics()
        threat_history = privacy_stats.get('privacy_status', {}).get('recent_threat_history', [])
        
        if not threat_history:
            return
        
        # Extract data
        timestamps = [h['timestamp'] for h in threat_history]
        threat_levels = [h['new_level'].value for h in threat_history]
        
        plt.figure(figsize=(12, 6))
        plt.plot(timestamps, threat_levels, 'g-o', linewidth=2, markersize=8)
        plt.xlabel('Time')
        plt.ylabel('Threat Level')
        plt.title('Threat Level Adaptations Over Time')
        plt.yticks([1, 2, 3, 4], ['Low', 'Medium', 'High', 'Critical'])
        plt.grid(True)
        
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, 'threat_adaptations.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def generate_report(self):
        """Generate comprehensive system report"""
        self.logger.info("Generating system report...")
        
        report = {
            'system_info': {
                'name': 'Adaptive Privacy-Preserving Federated Intrusion Detection System (AP-FIDS)',
                'version': '1.0.0',
                'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
                'configuration': self.config
            },
            'data_processing': {
                'n_features': self.config['n_features'],
                'balance_method': self.config['balance_method'],
                'test_size': self.config['test_size']
            },
            'federated_learning': {
                'n_clients': self.config['n_clients'],
                'n_rounds': self.config['n_rounds'],
                'model_type': self.config['model_type']
            },
            'results': {
                'training_history': self.training_history,
                'best_centralized_model': self.model_evaluator.get_best_model() if self.model_evaluator.results else None,
                'federated_statistics': self.federated_server.get_federated_statistics() if self.federated_server else None
            }
        }
        
        # Save report
        report_path = os.path.join(self.config['output_dir'], 'system_report.json')
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        self.logger.info(f"System report saved to {report_path}")
        return report
    
    def run_complete_pipeline(self):
        """Run the complete AP-FIDS pipeline"""
        self.logger.info("Starting AP-FIDS complete pipeline...")
        
        try:
            # Create output directory
            self._create_output_dir()
            
            # Step 1: Preprocess data
            processed_data = self.preprocess_data()
            
            # Step 2: Train centralized models for comparison
            centralized_models = self.train_centralized_models(processed_data)
            self.evaluate_centralized_models(centralized_models, processed_data)
            
            # Step 3: Setup federated learning
            self.setup_federated_learning(processed_data)
            
            # Step 4: Run federated training
            training_results = self.run_federated_training(processed_data)
            
            # Step 5: Analyze privacy trade-offs
            self.analyze_privacy_tradeoffs()
            
            # Step 6: Generate plots
            self.plot_results()
            
            # Step 7: Generate final report
            report = self.generate_report()
            
            self.logger.info("AP-FIDS pipeline completed successfully!")
            
            return {
                'success': True,
                'processed_data': processed_data,
                'centralized_models': centralized_models,
                'training_results': training_results,
                'report': report
            }
            
        except Exception as e:
            self.logger.error(f"Error in AP-FIDS pipeline: {e}")
            return {'success': False, 'error': str(e)}

def main():
    """Main function to run AP-FIDS"""
    parser = argparse.ArgumentParser(description='AP-FIDS: Adaptive Privacy-Preserving Federated Intrusion Detection System')
    
    parser.add_argument('--data-path', type=str, default='ciciot2022.parquet',
                       help='Path to IoT network data file')
    parser.add_argument('--n-clients', type=int, default=5,
                       help='Number of federated learning clients')
    parser.add_argument('--n-rounds', type=int, default=10,
                       help='Number of federated learning rounds')
    parser.add_argument('--model-type', type=str, default='random_forest',
                       choices=['random_forest', 'gradient_boosting', 'svm', 'neural_network'],
                       help='Type of machine learning model')
    parser.add_argument('--n-features', type=int, default=30,
                       help='Number of features to select')
    parser.add_argument('--output-dir', type=str, default='results',
                       help='Output directory for results')
    parser.add_argument('--no-plots', action='store_true',
                       help='Disable plot generation')
    parser.add_argument('--no-save', action='store_true',
                       help='Disable model saving')
    
    args = parser.parse_args()
    
    # Create configuration
    config = {
        'data_path': args.data_path,
        'n_clients': args.n_clients,
        'n_rounds': args.n_rounds,
        'model_type': args.model_type,
        'n_features': args.n_features,
        'test_size': 0.2,  # Default test size
        'balance_method': 'smote',  # Default balance method
        'output_dir': args.output_dir,
        'plot_results': not args.no_plots,
        'save_models': not args.no_save
    }
    
    # Initialize and run AP-FIDS
    ap_fids = APFIDS(config)
    results = ap_fids.run_complete_pipeline()
    
    if results['success']:
        print("\n" + "="*80)
        print("AP-FIDS COMPLETED SUCCESSFULLY!")
        print("="*80)
        print(f"Results saved to: {args.output_dir}")
        print("Check the output directory for detailed results, models, and plots.")
        print("="*80)
    else:
        print(f"\nAP-FIDS failed with error: {results['error']}")
        sys.exit(1)

if __name__ == "__main__":
    main() 