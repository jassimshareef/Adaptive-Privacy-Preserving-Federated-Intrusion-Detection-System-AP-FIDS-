import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any, Optional
import joblib
import time
import logging
from dataclasses import dataclass
from models import IntrusionDetectionModel, ModelFactory
from privacy_controller import ThreatAwarePrivacyController, PrivacyConfig
import os

@dataclass
class ClientConfig:
    """Configuration for federated learning clients"""
    client_id: str
    data: pd.DataFrame
    model_type: str = 'random_forest'
    local_epochs: int = 1
    batch_size: int = 32

class FederatedClient:
    """
    Federated Learning Client that trains local models and shares updates
    """
    
    def __init__(self, config: ClientConfig):
        self.config = config
        self.client_id = config.client_id
        self.local_model = ModelFactory.create_model(config.model_type)
        self.local_data = config.data
        self.is_trained = False
        
        # Privacy controller for this client
        self.privacy_controller = ThreatAwarePrivacyController()
        
        # Training history
        self.training_history = []
        
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(f"Client_{self.client_id}")
    
    def prepare_local_data(self, feature_names: List[str], target_col: str = 'is_intrusion'):
        """Prepare local data for training"""
        if target_col not in self.local_data.columns:
            raise ValueError(f"Target column {target_col} not found in local data")
        
        # Select features and target
        X = self.local_data[feature_names].values
        y = self.local_data[target_col].values
        
        return X, y
    
    def train_local_model(self, X: np.ndarray, y: np.ndarray, 
                         privacy_config: Optional[PrivacyConfig] = None):
        """Train local model with privacy-preserving techniques"""
        self.logger.info(f"Training local model for client {self.client_id}")
        
        # Update privacy controller with current threat assessment
        network_metrics = self._extract_network_metrics()
        threat_level = self.privacy_controller.assess_threat_level(
            network_metrics, [], []
        )
        self.privacy_controller.update_threat_level(threat_level)
        
        # Get current privacy configuration
        if privacy_config is None:
            privacy_config = self.privacy_controller.get_current_privacy_config()
        
        # Train the model
        self.local_model.train(X, y)
        self.is_trained = True
        
        # Record training
        self.training_history.append({
            'timestamp': time.time(),
            'client_id': self.client_id,
            'privacy_config': privacy_config,
            'threat_level': threat_level.value
        })
        
        self.logger.info(f"Local model training completed for client {self.client_id}")
    
    def get_model_update(self) -> Dict[str, Any]:
        """Get model update for federated aggregation"""
        if not self.is_trained:
            raise ValueError("Model must be trained before getting updates")
        
        # Get model parameters (simplified for tree-based models)
        if hasattr(self.local_model.model, 'feature_importances_'):
            model_params = {
                'feature_importances': self.local_model.model.feature_importances_.tolist(),
                'n_estimators': self.local_model.model.n_estimators,
                'model_type': self.config.model_type
            }
        else:
            # For other model types, use a simplified representation
            model_params = {
                'model_type': self.config.model_type,
                'is_trained': True
            }
        
        # Add differential privacy noise to the update
        if hasattr(self.local_model.model, 'feature_importances_'):
            noisy_importances = self.privacy_controller.add_differential_privacy_noise(
                self.local_model.model.feature_importances_
            )
            model_params['feature_importances'] = noisy_importances.tolist()
        
        return {
            'client_id': self.client_id,
            'model_params': model_params,
            'data_size': len(self.local_data),
            'privacy_config': self.privacy_controller.get_current_privacy_config(),
            'timestamp': time.time()
        }
    
    def update_local_model(self, global_model_params: Dict[str, Any]):
        """Update local model with global parameters"""
        self.logger.info(f"Updating local model for client {self.client_id}")
        
        # For tree-based models, we'll use a simplified update mechanism
        # In practice, this would be more sophisticated for different model types
        if 'feature_importances' in global_model_params:
            # Update feature importances (simplified)
            if hasattr(self.local_model.model, 'feature_importances_'):
                # Blend local and global feature importances
                local_importances = self.local_model.model.feature_importances_
                global_importances = np.array(global_model_params['feature_importances'])
                
                # Weighted average (local: 0.7, global: 0.3)
                blended_importances = 0.7 * local_importances + 0.3 * global_importances
                self.local_model.model.feature_importances_ = blended_importances
        
        self.logger.info(f"Local model updated for client {self.client_id}")
    
    def evaluate_local_model(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
        """Evaluate local model performance"""
        if not self.is_trained:
            return {'accuracy': 0.0, 'precision': 0.0, 'recall': 0.0, 'f1_score': 0.0}
        
        return self.local_model.evaluate(X_test, y_test)
    
    def _extract_network_metrics(self) -> Dict[str, float]:
        """Extract network metrics for threat assessment"""
        metrics = {}
        
        if 'traffic_intensity' in self.local_data.columns:
            metrics['traffic_intensity'] = self.local_data['traffic_intensity'].mean()
        
        if 'network_activity' in self.local_data.columns:
            metrics['connection_count'] = self.local_data['network_activity'].sum()
        
        return metrics
    
    def get_privacy_status(self) -> Dict[str, Any]:
        """Get privacy status and statistics"""
        return self.privacy_controller.get_status_report()

class FederatedServer:
    """
    Federated Learning Server that coordinates training and aggregates models
    """
    
    def __init__(self, n_clients: int = 5):
        self.n_clients = n_clients
        self.clients = []
        self.global_model = None
        self.aggregation_history = []
        
        # Privacy controller for the server
        self.privacy_controller = ThreatAwarePrivacyController()
        
        # Performance tracking
        self.global_performance = []
        
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger("FederatedServer")
    
    def add_client(self, client: FederatedClient):
        """Add a client to the federated learning system"""
        self.clients.append(client)
        self.logger.info(f"Added client {client.client_id}")
    
    def initialize_clients(self, federated_data: List[pd.DataFrame], 
                          feature_names: List[str], model_type: str = 'random_forest'):
        """Initialize clients with federated data"""
        self.logger.info(f"Initializing {len(federated_data)} clients...")
        
        for i, data in enumerate(federated_data):
            config = ClientConfig(
                client_id=f"client_{i+1}",
                data=data,
                model_type=model_type
            )
            client = FederatedClient(config)
            self.add_client(client)
        
        self.logger.info(f"Initialized {len(self.clients)} clients")
    
    def aggregate_models(self, client_updates: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Aggregate model updates from clients"""
        self.logger.info("Aggregating model updates...")
        
        if not client_updates:
            raise ValueError("No client updates to aggregate")
        
        # Calculate weights based on data size
        total_data_size = sum(update['data_size'] for update in client_updates)
        weights = [update['data_size'] / total_data_size for update in client_updates]
        
        # Aggregate feature importances (for tree-based models)
        aggregated_params = {}
        
        if 'feature_importances' in client_updates[0]['model_params']:
            importances_list = []
            for update in client_updates:
                if 'feature_importances' in update['model_params']:
                    importances_list.append(np.array(update['model_params']['feature_importances']))
            
            if importances_list:
                # Weighted average of feature importances
                aggregated_importances = np.zeros_like(importances_list[0])
                for i, importances in enumerate(importances_list):
                    aggregated_importances += weights[i] * importances
                
                aggregated_params['feature_importances'] = aggregated_importances.tolist()
        
        aggregated_params['model_type'] = client_updates[0]['model_params']['model_type']
        aggregated_params['aggregation_timestamp'] = time.time()
        
        # Record aggregation
        self.aggregation_history.append({
            'timestamp': time.time(),
            'n_clients': len(client_updates),
            'total_data_size': total_data_size,
            'privacy_config': self.privacy_controller.get_current_privacy_config()
        })
        
        self.logger.info("Model aggregation completed")
        return aggregated_params
    
    def federated_round(self, feature_names: List[str], X_test: np.ndarray = None, 
                       y_test: np.ndarray = None) -> Dict[str, Any]:
        """Execute one round of federated learning"""
        self.logger.info("Starting federated learning round...")
        
        # Train local models
        client_updates = []
        round_performance = []
        
        for client in self.clients:
            try:
                # Prepare local data
                X, y = client.prepare_local_data(feature_names)
                
                # Train local model
                client.train_local_model(X, y)
                
                # Get model update
                update = client.get_model_update()
                client_updates.append(update)
                
                # Evaluate if test data provided
                if X_test is not None and y_test is not None:
                    performance = client.evaluate_local_model(X_test, y_test)
                    round_performance.append(performance)
                
            except Exception as e:
                self.logger.error(f"Error training client {client.client_id}: {e}")
                continue
        
        # Aggregate models
        if client_updates:
            global_params = self.aggregate_models(client_updates)
            
            # Update local models with global parameters
            for client in self.clients:
                try:
                    client.update_local_model(global_params)
                except Exception as e:
                    self.logger.error(f"Error updating client {client.client_id}: {e}")
            
            # Calculate average performance
            if round_performance:
                avg_performance = {
                    'accuracy': np.mean([p['accuracy'] for p in round_performance]),
                    'precision': np.mean([p['precision'] for p in round_performance]),
                    'recall': np.mean([p['recall'] for p in round_performance]),
                    'f1_score': np.mean([p['f1_score'] for p in round_performance])
                }
                self.global_performance.append(avg_performance)
            
            return {
                'success': True,
                'n_clients': len(client_updates),
                'global_params': global_params,
                'performance': avg_performance if round_performance else None
            }
        else:
            return {'success': False, 'error': 'No successful client updates'}
    
    def run_federated_training(self, feature_names: List[str], n_rounds: int = 10,
                              X_test: np.ndarray = None, y_test: np.ndarray = None) -> List[Dict[str, Any]]:
        """Run multiple rounds of federated learning"""
        self.logger.info(f"Starting federated training for {n_rounds} rounds...")
        
        training_results = []
        
        for round_num in range(n_rounds):
            self.logger.info(f"Round {round_num + 1}/{n_rounds}")
            
            # Check if we should aggregate based on privacy controller
            if self.privacy_controller.should_aggregate(round_num):
                result = self.federated_round(feature_names, X_test, y_test)
                training_results.append(result)
                
                # Update privacy controller with performance metrics
                if result['success'] and result.get('performance'):
                    performance = result['performance']
                    privacy_loss = self.privacy_controller.calculate_privacy_loss(
                        self.privacy_controller.get_current_privacy_config().dp_epsilon,
                        self.privacy_controller.get_current_privacy_config().dp_delta
                    )
                    self.privacy_controller.update_performance_metrics(
                        performance['f1_score'], privacy_loss
                    )
            else:
                # Skip aggregation for this round
                self.logger.info(f"Skipping aggregation for round {round_num + 1}")
                training_results.append({
                    'success': True,
                    'n_clients': 0,
                    'skipped': True,
                    'round': round_num + 1
                })
        
        self.logger.info("Federated training completed")
        return training_results
    
    def get_best_client_model(self, X_test: np.ndarray, y_test: np.ndarray) -> Tuple[str, float]:
        """Get the best performing client model"""
        best_client = None
        best_score = -1
        
        for client in self.clients:
            try:
                performance = client.evaluate_local_model(X_test, y_test)
                if performance['f1_score'] > best_score:
                    best_score = performance['f1_score']
                    best_client = client.client_id
            except Exception as e:
                self.logger.error(f"Error evaluating client {client.client_id}: {e}")
        
        return best_client, best_score
    
    def get_federated_statistics(self) -> Dict[str, Any]:
        """Get comprehensive federated learning statistics"""
        return {
            'n_clients': len(self.clients),
            'n_aggregations': len(self.aggregation_history),
            'privacy_status': self.privacy_controller.get_status_report(),
            'performance_history': self.global_performance[-10:] if self.global_performance else [],
            'recent_aggregations': self.aggregation_history[-5:] if self.aggregation_history else []
        }
    
    def save_federated_model(self, filepath: str):
        """Save the federated learning system state"""
        federated_data = {
            'n_clients': self.n_clients,
            'aggregation_history': self.aggregation_history,
            'global_performance': self.global_performance,
            'privacy_controller_state': self.privacy_controller.get_status_report()
        }
        
        joblib.dump(federated_data, filepath)
        self.logger.info(f"Federated system saved to {filepath}")
    
    def load_federated_model(self, filepath: str):
        """Load federated learning system state"""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Federated model file {filepath} not found")
        
        federated_data = joblib.load(filepath)
        self.aggregation_history = federated_data.get('aggregation_history', [])
        self.global_performance = federated_data.get('global_performance', [])
        
        self.logger.info(f"Federated system loaded from {filepath}") 