#!/usr/bin/env python3
"""
Boundary Condition Intelligent Inference Package
===============================================
Provides BC type prediction, template matching, and user feedback learning
for aircraft CAD boundary condition inference.

Author: CAD BC Inference Agent
Date: 2026-03-25
"""

from .predictor import (
    BoundaryType,
    FaceFeatures,
    BCPrediction,
    FeatureExtractor,
    BCTypesPredictor,
    ContextAwareBCPredictor
)

from .templates import (
    AircraftComponent,
    BCTemplate,
    BCParameter,
    MatchResult,
    BCTemplateLibrary,
    create_geometry_characteristics_from_mesh
)

from .feedback import (
    FeedbackEntry,
    LearningMetrics,
    BCUpdate,
    FeedbackCollector,
    FeedbackLearner,
    FeedbackLearningSystem
)

__all__ = [
    # Predictor
    'BoundaryType',
    'FaceFeatures',
    'BCPrediction',
    'FeatureExtractor',
    'BCTypesPredictor',
    'ContextAwareBCPredictor',
    # Templates
    'AircraftComponent',
    'BCTemplate',
    'BCParameter',
    'MatchResult',
    'BCTemplateLibrary',
    'create_geometry_characteristics_from_mesh',
    # Feedback
    'FeedbackEntry',
    'LearningMetrics',
    'BCUpdate',
    'FeedbackCollector',
    'FeedbackLearner',
    'FeedbackLearningSystem',
]

__version__ = "1.0.0"
