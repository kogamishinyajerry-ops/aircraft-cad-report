"""
CAD Recognition Services
=======================
Machine learning assisted CAD component recognition system.

Modules:
- ml_classifier: ML-based component classification
- rules: YAML-based rule engine with hot reload
- context: Context-aware inference and assembly hierarchy
"""

from .ml_classifier import MLComponentClassifier, ComponentType, FeatureExtractor
from .rules import RulesEngine, RecognitionRule, RulePriority
from .context import ContextInferenceEngine, SpatialRelation, AssemblyLevel

__all__ = [
    'MLComponentClassifier',
    'ComponentType',
    'FeatureExtractor',
    'RulesEngine',
    'RecognitionRule',
    'RulePriority',
    'ContextInferenceEngine',
    'SpatialRelation',
    'AssemblyLevel',
]
