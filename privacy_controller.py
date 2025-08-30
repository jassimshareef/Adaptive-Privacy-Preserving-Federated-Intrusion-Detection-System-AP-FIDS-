import numpy as np
import time
from enum import Enum
from dataclasses import dataclass
from typing import Dict, List, Optional
import logging

class ThreatLevel(Enum):
    """Enumeration for different threat levels"""
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4

@dataclass
class PrivacyConfig:
    """Configuration for privacy parameters"""
    dp_epsilon: float  # Differential privacy epsilon
    dp_delta: float    # Differential privacy delta
    encryption_strength: int  # Encryption key size (bits)
    aggregation_frequency: int  # How often to aggregate (rounds)
    noise_scale: float  # Noise scale for model updates

class ThreatAwarePrivacyController:
    """
    Threat-Aware Privacy Controller (TAPC) that dynamically adjusts privacy parameters
    based on real-time threat analysis and network conditions.
    """
    
    def __init__(self):
        self.current_threat_level = ThreatLevel.LOW
        self.threat_history = []
        self.privacy_configs = self._initialize_privacy_configs()
        self.current_config = self.privacy_configs[ThreatLevel.LOW]
        self.adaptation_history = []
        
        # Threat detection parameters
        self.anomaly_threshold = 0.7
        self.threat_window_size = 100
        self.consecutive_threats_threshold = 5
        
        # Performance tracking
        self.detection_accuracy_history = []
        self.privacy_loss_history = []
        
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
    
    def _initialize_privacy_configs(self) -> Dict[ThreatLevel, PrivacyConfig]:
        """Initialize privacy configurations for different threat levels"""
        return {
            ThreatLevel.LOW: PrivacyConfig(
                dp_epsilon=1.0,
                dp_delta=1e-5,
                encryption_strength=128,
                aggregation_frequency=5,
                noise_scale=0.1
            ),
            ThreatLevel.MEDIUM: PrivacyConfig(
                dp_epsilon=0.5,
                dp_delta=1e-6,
                encryption_strength=192,
                aggregation_frequency=3,
                noise_scale=0.2
            ),
            ThreatLevel.HIGH: PrivacyConfig(
                dp_epsilon=0.2,
                dp_delta=1e-7,
                encryption_strength=256,
                aggregation_frequency=2,
                noise_scale=0.4
            ),
            ThreatLevel.CRITICAL: PrivacyConfig(
                dp_epsilon=0.1,
                dp_delta=1e-8,
                encryption_strength=512,
                aggregation_frequency=1,
                noise_scale=0.8
            )
        }
    
    def assess_threat_level(self, network_metrics: Dict, model_predictions: List[float], 
                          recent_anomalies: List[float]) -> ThreatLevel:
        """
        Assess current threat level based on network metrics and model predictions
        
        Args:
            network_metrics: Dictionary containing network statistics
            model_predictions: Recent model prediction probabilities
            recent_anomalies: Recent anomaly scores
            
        Returns:
            ThreatLevel: Current assessed threat level
        """
        threat_score = 0.0
        
        # Factor 1: Anomaly rate in recent predictions
        if model_predictions:
            anomaly_rate = np.mean([1 if p > self.anomaly_threshold else 0 for p in model_predictions])
            threat_score += anomaly_rate * 0.4
        
        # Factor 2: Recent anomaly scores
        if recent_anomalies:
            avg_anomaly_score = np.mean(recent_anomalies)
            threat_score += min(avg_anomaly_score, 1.0) * 0.3
        
        # Factor 3: Network activity patterns
        if 'traffic_intensity' in network_metrics:
            traffic_intensity = network_metrics['traffic_intensity']
            normalized_intensity = min(traffic_intensity / 1000, 1.0)  # Normalize
            threat_score += normalized_intensity * 0.2
        
        # Factor 4: Connection patterns
        if 'connection_count' in network_metrics:
            connection_count = network_metrics['connection_count']
            normalized_connections = min(connection_count / 100, 1.0)
            threat_score += normalized_connections * 0.1
        
        # Determine threat level based on score
        if threat_score < 0.25:
            return ThreatLevel.LOW
        elif threat_score < 0.5:
            return ThreatLevel.MEDIUM
        elif threat_score < 0.75:
            return ThreatLevel.HIGH
        else:
            return ThreatLevel.CRITICAL
    
    def update_threat_level(self, new_threat_level: ThreatLevel):
        """Update current threat level and adjust privacy parameters"""
        if new_threat_level != self.current_threat_level:
            self.logger.info(f"Threat level changed from {self.current_threat_level} to {new_threat_level}")
            
            # Update threat history
            self.threat_history.append({
                'timestamp': time.time(),
                'old_level': self.current_threat_level,
                'new_level': new_threat_level
            })
            
            # Keep only recent history
            if len(self.threat_history) > 100:
                self.threat_history = self.threat_history[-100:]
            
            # Update current threat level and privacy config
            self.current_threat_level = new_threat_level
            self.current_config = self.privacy_configs[new_threat_level]
            
            # Record adaptation
            self.adaptation_history.append({
                'timestamp': time.time(),
                'threat_level': new_threat_level,
                'privacy_config': self.current_config
            })
    
    def get_current_privacy_config(self) -> PrivacyConfig:
        """Get current privacy configuration"""
        return self.current_config
    
    def add_differential_privacy_noise(self, model_update: np.ndarray, 
                                     config: Optional[PrivacyConfig] = None) -> np.ndarray:
        """
        Add differential privacy noise to model updates
        
        Args:
            model_update: Model parameters/gradients
            config: Privacy configuration (uses current if None)
            
        Returns:
            Noisy model update
        """
        if config is None:
            config = self.current_config
        
        # Calculate noise scale based on privacy parameters
        noise_scale = config.noise_scale * np.sqrt(2 * np.log(1.25 / config.dp_delta)) / config.dp_epsilon
        
        # Add Gaussian noise
        noise = np.random.normal(0, noise_scale, model_update.shape)
        noisy_update = model_update + noise
        
        return noisy_update
    
    def should_aggregate(self, round_number: int) -> bool:
        """Determine if model aggregation should occur based on current privacy config"""
        return round_number % self.current_config.aggregation_frequency == 0
    
    def calculate_privacy_loss(self, epsilon: float, delta: float) -> float:
        """Calculate privacy loss based on differential privacy parameters"""
        # Simplified privacy loss calculation
        return np.log(1 + epsilon) + delta
    
    def update_performance_metrics(self, detection_accuracy: float, privacy_loss: float):
        """Update performance tracking metrics"""
        self.detection_accuracy_history.append(detection_accuracy)
        self.privacy_loss_history.append(privacy_loss)
        
        # Keep only recent history
        if len(self.detection_accuracy_history) > 1000:
            self.detection_accuracy_history = self.detection_accuracy_history[-1000:]
            self.privacy_loss_history = self.privacy_loss_history[-1000:]
    
    def get_privacy_utility_tradeoff(self) -> Dict:
        """Get current privacy-utility trade-off metrics"""
        if not self.detection_accuracy_history or not self.privacy_loss_history:
            return {
                'avg_accuracy': 0.0,
                'avg_privacy_loss': 0.0,
                'tradeoff_score': 0.0
            }
        
        avg_accuracy = np.mean(self.detection_accuracy_history[-100:])  # Last 100 rounds
        avg_privacy_loss = np.mean(self.privacy_loss_history[-100:])
        
        # Calculate trade-off score (higher is better)
        tradeoff_score = avg_accuracy - avg_privacy_loss
        
        return {
            'avg_accuracy': avg_accuracy,
            'avg_privacy_loss': avg_privacy_loss,
            'tradeoff_score': tradeoff_score,
            'current_threat_level': self.current_threat_level.value
        }
    
    def get_adaptation_statistics(self) -> Dict:
        """Get statistics about privacy adaptations"""
        if not self.adaptation_history:
            return {
                'total_adaptations': 0,
                'threat_level_distribution': {},
                'avg_adaptation_interval': 0.0
            }
        
        # Count adaptations per threat level
        threat_level_counts = {}
        for adaptation in self.adaptation_history:
            level = adaptation['threat_level']
            threat_level_counts[level.value] = threat_level_counts.get(level.value, 0) + 1
        
        # Calculate average adaptation interval
        timestamps = [a['timestamp'] for a in self.adaptation_history]
        if len(timestamps) > 1:
            intervals = [timestamps[i] - timestamps[i-1] for i in range(1, len(timestamps))]
            avg_interval = np.mean(intervals)
        else:
            avg_interval = 0.0
        
        return {
            'total_adaptations': len(self.adaptation_history),
            'threat_level_distribution': threat_level_counts,
            'avg_adaptation_interval': avg_interval
        }
    
    def reset_controller(self):
        """Reset the privacy controller to initial state"""
        self.current_threat_level = ThreatLevel.LOW
        self.current_config = self.privacy_configs[ThreatLevel.LOW]
        self.threat_history = []
        self.adaptation_history = []
        self.detection_accuracy_history = []
        self.privacy_loss_history = []
        self.logger.info("Privacy controller reset to initial state")
    
    def get_status_report(self) -> Dict:
        """Get comprehensive status report of the privacy controller"""
        tradeoff_metrics = self.get_privacy_utility_tradeoff()
        adaptation_stats = self.get_adaptation_statistics()
        
        return {
            'current_threat_level': self.current_threat_level.value,
            'current_privacy_config': {
                'dp_epsilon': self.current_config.dp_epsilon,
                'dp_delta': self.current_config.dp_delta,
                'encryption_strength': self.current_config.encryption_strength,
                'aggregation_frequency': self.current_config.aggregation_frequency,
                'noise_scale': self.current_config.noise_scale
            },
            'performance_metrics': tradeoff_metrics,
            'adaptation_statistics': adaptation_stats,
            'recent_threat_history': self.threat_history[-10:] if self.threat_history else []
        } 