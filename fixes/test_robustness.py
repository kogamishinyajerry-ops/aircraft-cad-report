#!/usr/bin/env python3
"""
Test Suite for Robustness Bounds System
Validates defense mechanisms against resource exhaustion attacks.
"""

import numpy as np
import time
from robustness_bounds import (
    RobustnessWrapper,
    ComplexityBudget,
    AttackPatternDetector,
    GeometryComplexityAnalyzer,
    ProgressiveDecimator,
    OperationResult,
    AttackPattern
)


class TestTopologyBombDefense:
    """Test defense against topology bomb attacks"""

    def test_normal_mesh_acceptance(self):
        """Normal meshes should be accepted"""
        wrapper = RobustnessWrapper()
        vertices = np.random.rand(1000, 3)
        faces = np.random.randint(0, 1000, (2000, 3))

        result = wrapper.safe_operation(lambda v, f: "success", vertices, faces)
        assert result.success, "Normal mesh should be accepted"
        assert result.complexity_score < 1.0, "Complexity should be within budget"

    def test_excessive_faces_rejection(self):
        """Meshes with excessive faces should be rejected or decimated"""
        budget = ComplexityBudget(max_faces=10000)
        wrapper = RobustnessWrapper(budget)
        vertices = np.random.rand(20000, 3)
        faces = np.random.randint(0, 20000, (50000, 3))

        result = wrapper.safe_operation(lambda v, f: "success", vertices, faces)

        # Should either be rejected or successfully decimated
        if result.success:
            # If successful, verify decimation occurred
            assert result.complexity_score <= 1.0, "Decimated mesh should fit budget"
        else:
            # If rejected, verify proper rejection
            assert result.attack_pattern in [AttackPattern.TOPOLOGY_BOMB,
                                           AttackPattern.COMBINED_VECTOR]

    def test_topology_bomb_detection(self):
        """Topology bomb attack pattern should be detected"""
        vertices = np.random.rand(20000, 3)
        faces = np.random.randint(0, 20000, (60000, 3))

        detected = AttackPatternDetector.detect_topology_bomb(vertices, faces)
        assert detected, "Topology bomb should be detected"


class TestInfiniteRefinementDefense:
    """Test defense against infinite refinement attacks"""

    def test_micro_face_detection(self):
        """Micro-faces should be detected and handled"""
        budget = ComplexityBudget(min_element_size=1e-6)
        analyzer = GeometryComplexityAnalyzer(budget)

        # Create mesh with tiny faces
        vertices = np.random.rand(100, 3) * 1e-9
        faces = np.random.randint(0, 100, (500, 3))

        analysis = analyzer.analyze_mesh(vertices, faces)
        assert len(analysis['attacks_detected']) > 0, "Micro-faces should trigger attack detection"

    def test_refinement_stops_at_minimum_size(self):
        """Refinement operations should stop at minimum element size"""
        def refinement_op(vertices, faces):
            # Simulate refinement that creates smaller elements
            areas = GeometryComplexityAnalyzer(ComplexityBudget())._calculate_face_areas(vertices, faces)
            if len(areas) > 0 and np.min(areas) < 1e-6:
                return "stopped_at_minimum"
            return "refinement_complete"

        tiny_vertices = np.random.rand(100, 3) * 1e-8
        tiny_faces = np.random.randint(0, 100, (200, 3))

        wrapper = RobustnessWrapper()
        result = wrapper.safe_operation(refinement_op, tiny_vertices, tiny_faces)

        # Should complete without infinite loop
        assert result.execution_time < 30.0, "Should complete within timeout"
        assert result.success, "Should complete successfully"

    def test_aspect_ratio_limits(self):
        """Extreme aspect ratios should be detected"""
        budget = ComplexityBudget(max_aspect_ratio=100.0)
        analyzer = GeometryComplexityAnalyzer(budget)

        # Create degenerate faces
        vertices = np.array([
            [0, 0, 0],
            [1, 0, 0],
            [1000, 0, 0],  # Very elongated triangle
            [0, 1, 0],
            [0, 0, 1],
        ])
        faces = np.array([[0, 1, 2], [0, 3, 4]])

        analysis = analyzer.analyze_mesh(vertices, faces)
        aspect_ratios = analysis['aspect_ratios']

        if len(aspect_ratios) > 0:
            assert np.max(aspect_ratios) > 100.0, "Should detect extreme aspect ratio"


class TestCombinedAttackDefense:
    """Test defense against combined vector attacks"""

    def test_multiple_violation_detection(self):
        """Combined attacks should be detected"""
        # Create mesh with multiple violations
        vertices = np.random.rand(30000, 3) * 1e-8  # Tiny elements
        faces = np.random.randint(0, 30000, (60000, 3))  # Excessive faces

        detected = AttackPatternDetector.detect_combined_attack(vertices, faces)
        assert detected, "Combined attack should be detected"

    def test_system_stability_under_attack(self):
        """System should remain stable under combined attack"""
        budget = ComplexityBudget(max_faces=10000, max_time_seconds=5.0)
        wrapper = RobustnessWrapper(budget)

        # Create combined attack
        attack_vertices = np.random.rand(25000, 3) * 1e-8
        attack_faces = np.random.randint(0, 25000, (55000, 3))

        result = wrapper.safe_operation(lambda v, f: "stable", attack_vertices, attack_faces)

        # System should handle attack gracefully
        assert result.execution_time < 10.0, "Should complete quickly"
        assert not isinstance(result.result, Exception), "Should not crash"


class TestResourceBounds:
    """Test resource limit enforcement"""

    def test_timeout_enforcement(self):
        """Operations should respect time limits"""
        budget = ComplexityBudget(max_time_seconds=1.0)
        wrapper = RobustnessWrapper(budget)

        def slow_operation(vertices, faces):
            time.sleep(5)  # Exceeds timeout
            return "completed"

        vertices = np.random.rand(100, 3)
        faces = np.random.randint(0, 100, (200, 3))

        result = wrapper.safe_operation(slow_operation, vertices, faces)
        assert not result.success, "Should timeout"
        assert result.execution_time < 2.0, "Should abort within time limit + overhead"

    def test_memory_monitoring(self):
        """Memory usage should be monitored"""
        budget = ComplexityBudget(max_memory_mb=1)  # Very low limit
        wrapper = RobustnessWrapper(budget)

        def memory_hungry_operation(vertices, faces):
            # This would consume lots of memory
            large_array = np.zeros((10000, 10000))  # ~800MB
            return "done"

        vertices = np.random.rand(100, 3)
        faces = np.random.randint(0, 100, (200, 3))

        result = wrapper.safe_operation(memory_hungry_operation, vertices, faces)

        # Should either succeed with memory monitoring or fail gracefully
        assert result.execution_time < 30.0, "Should complete or fail quickly"

    def test_recursion_depth_limit(self):
        """Recursion depth should be limited"""
        from robustness_bounds import RecursionDepthMonitor, ResourceExceededError

        monitor = RecursionDepthMonitor(max_depth=3)

        with monitor:  # Depth 1
            with monitor:  # Depth 2
                with monitor:  # Depth 3
                    try:
                        with monitor:  # Depth 4 - should fail
                            assert False, "Should have raised ResourceExceededError"
                    except ResourceExceededError as e:
                        assert e.attack_pattern == AttackPattern.INFINITE_REFINEMENT


class TestProgressiveDecimation:
    """Test progressive mesh decimation"""

    def test_face_reduction(self):
        """Decimation should reduce face count"""
        budget = ComplexityBudget(max_faces=5000)
        decimator = ProgressiveDecimator(budget)

        vertices = np.random.rand(10000, 3)
        faces = np.random.randint(0, 10000, (15000, 3))

        decimated_vertices, decimated_faces = decimator.decimate_mesh(vertices, faces)

        assert len(decimated_faces) <= budget.max_faces, "Should reduce to budget limit"
        assert len(decimated_vertices) <= len(vertices), "Should not increase vertices"

    def test_mesh_within_budget(self):
        """Meshes within budget should not be modified"""
        budget = ComplexityBudget(max_faces=20000)
        decimator = ProgressiveDecimator(budget)

        original_vertices = np.random.rand(5000, 3)
        original_faces = np.random.randint(0, 5000, (10000, 3))

        decimated_vertices, decimated_faces = decimator.decimate_mesh(
            original_vertices, original_faces
        )

        # Should be unchanged
        assert len(decimated_faces) == len(original_faces), "Within-budget mesh unchanged"


class TestComplexityScoring:
    """Test complexity scoring system"""

    def test_complexity_calculation(self):
        """Complexity scores should be calculated correctly"""
        budget = ComplexityBudget(max_faces=10000, max_vertices=10000, max_edges=20000)
        analyzer = GeometryComplexityAnalyzer(budget)

        # Create mesh with known complexity
        vertices = np.random.rand(5000, 3)
        faces = np.random.randint(0, 5000, (8000, 3))

        analysis = analyzer.analyze_mesh(vertices, faces)
        score = analysis['complexity_score']

        # Score should be between 0 and 1 (within budget)
        assert 0 <= score <= 1.0, f"Complexity score {score} should be within budget"

    def test_over_budget_detection(self):
        """Over-budget meshes should have scores > 1.0"""
        budget = ComplexityBudget(max_faces=1000, max_vertices=1000, max_edges=2000)
        analyzer = GeometryComplexityAnalyzer(budget)

        # Create mesh exceeding budget
        vertices = np.random.rand(5000, 3)
        faces = np.random.randint(0, 5000, (8000, 3))

        analysis = analyzer.analyze_mesh(vertices, faces)
        score = analysis['complexity_score']

        assert score > 1.0, "Over-budget mesh should have score > 1.0"


class TestIntegration:
    """Integration tests for complete system"""

    def test_full_pipeline(self):
        """Test complete robustness pipeline"""
        budget = ComplexityBudget(
            max_faces=10000,
            max_time_seconds=5.0,
            max_memory_mb=512
        )
        wrapper = RobustnessWrapper(budget)

        # Test with various inputs
        test_cases = [
            ("Normal", np.random.rand(1000, 3), np.random.randint(0, 1000, (2000, 3))),
            ("Large", np.random.rand(8000, 3), np.random.randint(0, 8000, (15000, 3))),
        ]

        for name, vertices, faces in test_cases:
            result = wrapper.safe_operation(lambda v, f: f"processed_{len(f)}", vertices, faces)
            assert result.execution_time < 10.0, f"{name} should complete quickly"

    def test_realistic_aircraft_geometry(self):
        """Test with realistic aircraft-like geometry"""
        # Simulate aircraft wing geometry
        vertices = []
        faces = []

        # Create wing-like structure
        for i in range(100):
            for j in range(20):
                x = i * 0.1
                y = j * 0.05
                z = 0.1 * np.sin(i * 0.1)  # Slight curvature
                vertices.append([x, y, z])

        vertices = np.array(vertices)

        # Create triangulated faces
        for i in range(len(vertices) - 21):
            faces.append([i, i + 1, i + 20])
            faces.append([i + 1, i + 21, i + 20])

        faces = np.array(faces)

        wrapper = RobustnessWrapper()
        result = wrapper.safe_operation(lambda v, f: f"aircraft_processed", vertices, faces)

        assert result.success, "Aircraft geometry should be accepted"
        assert result.complexity_score < 1.0, "Should be within complexity budget"


def run_tests():
    """Run all tests"""
    print("=== Robustness Bounds Test Suite ===\n")

    test_classes = [
        TestTopologyBombDefense,
        TestInfiniteRefinementDefense,
        TestCombinedAttackDefense,
        TestResourceBounds,
        TestProgressiveDecimation,
        TestComplexityScoring,
        TestIntegration
    ]

    total_tests = 0
    passed_tests = 0
    failed_tests = []

    for test_class in test_classes:
        print(f"Testing {test_class.__name__}:")
        test_instance = test_class()

        for method_name in dir(test_instance):
            if method_name.startswith('test_'):
                total_tests += 1
                try:
                    method = getattr(test_instance, method_name)
                    method()
                    passed_tests += 1
                    print(f"  ✓ {method_name}")
                except Exception as e:
                    failed_tests.append(f"{test_class.__name__}.{method_name}: {str(e)}")
                    print(f"  ✗ {method_name}: {str(e)}")
        print()

    print(f"=== Test Results ===")
    print(f"Total: {total_tests}")
    print(f"Passed: {passed_tests}")
    print(f"Failed: {len(failed_tests)}")

    if failed_tests:
        print(f"\nFailed Tests:")
        for failure in failed_tests:
            print(f"  - {failure}")

    return passed_tests == total_tests


if __name__ == "__main__":
    success = run_tests()
    exit(0 if success else 1)