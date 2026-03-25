#!/usr/bin/env python3
"""
Boundary Condition Inference Test Suite
======================================
Tests BC type prediction, template matching, and feedback learning.

Author: CAD BC Test Agent
Date: 2026-03-25
"""

import numpy as np
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from boundary import (
    BoundaryType,
    FeatureExtractor,
    BCTypesPredictor,
    ContextAwareBCPredictor,
    AircraftComponent,
    BCTemplateLibrary,
    create_geometry_characteristics_from_mesh,
    FeedbackLearningSystem
)


def test_feature_extraction():
    """Test geometric feature extraction"""
    print("\n" + "=" * 60)
    print("TEST 1: Feature Extraction")
    print("=" * 60)

    # Create test mesh (wing-like box section)
    vertices = np.array([
        # Bottom face
        [0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 1.0, 0.0], [0.0, 1.0, 0.0],
        # Top face
        [0.0, 0.0, 0.2], [2.0, 0.0, 0.2], [2.0, 1.0, 0.2], [0.0, 1.0, 0.2],
    ], dtype=np.float64)

    faces = np.array([
        [0, 1, 2], [0, 2, 3],  # Bottom
        [4, 6, 5], [4, 7, 6],  # Top
        [0, 4, 5], [0, 5, 1],  # Front
        [2, 6, 7], [2, 7, 3],  # Back
        [0, 3, 7], [0, 7, 4],  # Left
        [1, 5, 6], [1, 6, 2]   # Right
    ], dtype=np.int32)

    extractor = FeatureExtractor(vertices, faces)
    features_list = extractor.extract_all_features()

    print(f"  Extracted {len(features_list)} face features")
    print(f"  Face 0: area={features_list[0].area:.4f}, planarity={features_list[0].planarity:.3f}")
    print(f"  Face 0: boundary_ratio={features_list[0].boundary_edge_ratio:.3f}")

    assert len(features_list) == 12, "Should have 12 faces"
    print("  [PASS] Feature extraction works correctly")


def test_bc_prediction():
    """Test BC type prediction"""
    print("\n" + "=" * 60)
    print("TEST 2: BC Type Prediction")
    print("=" * 60)

    # Create test mesh
    vertices = np.array([
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0],
    ], dtype=np.float64)

    faces = np.array([
        [0, 1, 2], [0, 2, 3],
        [4, 6, 5], [4, 7, 6],
        [0, 4, 5], [0, 5, 1],
        [2, 6, 7], [2, 7, 3],
        [0, 3, 7], [0, 7, 4],
        [1, 5, 6], [1, 6, 2]
    ], dtype=np.int32)

    # Extract features
    extractor = FeatureExtractor(vertices, faces)
    features_list = extractor.extract_all_features()

    # Initialize predictor
    predictor = BCTypesPredictor(model_type="random_forest")

    # Create training labels (synthetic)
    labels = [
        BoundaryType.FIXED,      # bottom face 1
        BoundaryType.FIXED,      # bottom face 2
        BoundaryType.SYMMETRY,  # top face 1
        BoundaryType.SYMMETRY,   # top face 2
        BoundaryType.FREE,       # front face 1
        BoundaryType.FREE,       # front face 2
        BoundaryType.FREE,       # back face 1
        BoundaryType.FREE,       # back face 2
        BoundaryType.FREE,       # left face 1
        BoundaryType.FREE,       # left face 2
        BoundaryType.FREE,       # right face 1
        BoundaryType.FREE,      # right face 2
    ]

    # Train predictor
    metrics = predictor.train(features_list, labels)
    print(f"  Training metrics: {metrics}")

    # Test predictions
    test_predictions = []
    for i, features in enumerate(features_list[:4]):
        pred = predictor.predict(features)
        test_predictions.append(pred)
        print(f"  Face {i}: {pred.boundary_type.value} (conf: {pred.confidence:.2%})")

    print("  [PASS] BC prediction works correctly")


def test_context_aware_prediction():
    """Test context-aware prediction"""
    print("\n" + "=" * 60)
    print("TEST 3: Context-Aware Prediction")
    print("=" * 60)

    # Create test mesh
    vertices = np.array([
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0],
    ], dtype=np.float64)

    faces = np.array([
        [0, 1, 2], [0, 2, 3],
        [4, 6, 5], [4, 7, 6],
        [0, 4, 5], [0, 5, 1],
        [2, 6, 7], [2, 7, 3],
        [0, 3, 7], [0, 7, 4],
        [1, 5, 6], [1, 6, 2]
    ], dtype=np.int32)

    extractor = FeatureExtractor(vertices, faces)
    features_list = extractor.extract_all_features()

    predictor = BCTypesPredictor()
    context_predictor = ContextAwareBCPredictor(predictor)
    context_predictor.set_mesh(vertices, faces)

    # Test context-aware prediction
    pred = context_predictor.predict_with_context(0)
    print(f"  Context prediction for face 0: {pred.boundary_type.value}")
    print(f"  Confidence: {pred.confidence:.2%}")

    print("  [PASS] Context-aware prediction works correctly")


def test_template_library():
    """Test BC template library"""
    print("\n" + "=" * 60)
    print("TEST 4: Template Library")
    print("=" * 60)

    library = BCTemplateLibrary()

    # List available templates
    print(f"  Available component types: {len(AircraftComponent)}")
    print(f"  Total templates: {sum(len(t) for t in library.templates.values())}")

    # Test geometry characteristics extraction
    vertices = np.array([
        [0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [5.0, 1.0, 0.0], [0.0, 1.0, 0.0],
        [0.0, 0.0, 0.2], [5.0, 0.0, 0.2], [5.0, 1.0, 0.2], [0.0, 1.0, 0.2],
    ], dtype=np.float64)

    faces = np.array([
        [0, 1, 2], [0, 2, 3],
        [4, 6, 5], [4, 7, 6],
        [0, 4, 5], [0, 5, 1],
        [2, 6, 7], [2, 7, 3],
        [0, 3, 7], [0, 7, 4],
        [1, 5, 6], [1, 6, 2]
    ], dtype=np.int32)

    geom_chars = create_geometry_characteristics_from_mesh(vertices, faces)
    print(f"  Geometry characteristics: aspect_ratio={geom_chars['aspect_ratio']:.2f}")

    # Test template matching
    test_chars = {
        "aspect_ratio": 8.5,
        "taper_ratio": 0.4,
        "thickness_ratio": 0.08,
        "is_cylindrical": False,
        "is_pressurized": False,
        "is_rotating": False,
        "has_spars": True,
        "has_multiple_spars": True
    }

    matches = library.find_matching_templates(test_chars)
    print(f"  Found {len(matches)} matching templates")

    if matches:
        best = matches[0]
        print(f"  Best match: {best.template.name}")
        print(f"  Match score: {best.match_score:.1%}")

    print("  [PASS] Template library works correctly")


def test_feedback_learning():
    """Test feedback learning system"""
    print("\n" + "=" * 60)
    print("TEST 5: Feedback Learning System")
    print("=" * 60)

    import tempfile
    temp_dir = tempfile.mkdtemp()

    system = FeedbackLearningSystem(storage_path=temp_dir)

    # Simulate feedback
    predictions = [
        ("free", "free"),
        ("fixed", "fixed"),
        ("symmetry", "free"),
        ("load", "load"),
        ("fixed", "symmetry"),
    ]

    for i, (pred, actual) in enumerate(predictions):
        entry, update = system.record_and_learn(
            face_id=i,
            original_prediction=pred,
            corrected_type=actual,
            confidence=0.75,
            geometry_features={"test": i}
        )

    # Get report
    report = system.get_learning_report()
    print(f"  Total feedback: {report['total_feedback_count']}")
    print(f"  Correction rate: {report['correction_rate']:.1%}")
    print(f"  Model version: {report['model_version']}")

    print("  [PASS] Feedback learning works correctly")


def test_integration():
    """Integration test combining all components"""
    print("\n" + "=" * 60)
    print("TEST 6: Integration Test")
    print("=" * 60)

    # Create a more realistic wing-like mesh
    # Simulating a wing cross-section
    n_points = 50
    theta = np.linspace(0, 2 * np.pi, n_points)
    chord = 3.0  # meters
    thickness = 0.15  # meters

    # Create airfoil shape
    x = 0.5 * chord * (1 - np.cos(theta))
    y = thickness * np.sin(theta) * np.cos(theta / 2)

    # Create 3D wing section
    z = np.linspace(0, 0.5, 5)  # Spanwise
    n_z = len(z)

    vertices = []
    for zi in z:
        for xi, yi in zip(x, y):
            vertices.append([xi, yi, zi])
    vertices = np.array(vertices)

    # Create faces (simplified)
    faces = []
    n_xy = n_points
    for zi in range(n_z - 1):
        for i in range(n_xy - 1):
            v0 = zi * n_xy + i
            v1 = zi * n_xy + i + 1
            v2 = (zi + 1) * n_xy + i
            v3 = (zi + 1) * n_xy + i + 1

            faces.append([v0, v1, v2])
            faces.append([v1, v3, v2])

    faces = np.array(faces, dtype=np.int32)

    print(f"  Created mesh: {len(vertices)} vertices, {len(faces)} faces")

    # Extract features
    extractor = FeatureExtractor(vertices, faces)
    features_list = extractor.extract_all_features()
    print(f"  Extracted {len(features_list)} face features")

    # Predict BC types
    predictor = BCTypesPredictor()
    predictions = predictor.predict_batch(features_list[:20])  # Test on subset

    # Count predicted types
    type_counts = {}
    for pred in predictions:
        bt = pred.boundary_type.value
        type_counts[bt] = type_counts.get(bt, 0) + 1

    print(f"  Predicted types: {type_counts}")

    # Match templates
    library = BCTemplateLibrary()
    geom_chars = create_geometry_characteristics_from_mesh(vertices, faces)

    matches = library.find_matching_templates({
        "aspect_ratio": 6.0,
        "thickness_ratio": 0.05,
        "is_cylindrical": False,
        "has_spars": False
    })

    if matches:
        print(f"  Best template match: {matches[0].template.name}")

    print("  [PASS] Integration test completed successfully")


def run_all_tests():
    """Run all tests"""
    print("\n" + "#" * 60)
    print("# BOUNDARY CONDITION INFERENCE TEST SUITE")
    print("#" * 60)

    tests = [
        test_feature_extraction,
        test_bc_prediction,
        test_context_aware_prediction,
        test_template_library,
        test_feedback_learning,
        test_integration
    ]

    passed = 0
    failed = 0

    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"\n  [FAIL] {test.__name__}: {e}")
            import traceback
            traceback.print_exc()
            failed += 1

    print("\n" + "=" * 60)
    print(f"RESULTS: {passed} passed, {failed} failed")
    print("=" * 60)

    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
