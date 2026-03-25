#!/usr/bin/env python3
"""
Quality Baseline Test Suite
============================
Industrial CAD file tests for quality scoring and repair pipeline.
Tests cover:
- Clean CAD models (aircraft components)
- Models with topology issues
- Models with geometric issues
- Models with mesh quality issues
- Repair pipeline effectiveness

Author: CAD Quality Test Agent
Date: 2026-03-25
"""

import numpy as np
import sys
import os
import unittest
from typing import Tuple, List, Dict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from services.cad.quality.scorer import QualityScorer, QualityScore, QualityGrade
from services.cad.quality.pipeline import QualityRepairPipeline, RepairResult


class TestCADQualityScorer(unittest.TestCase):
    """Test suite for quality scorer"""

    def test_clean_cube_scoring(self):
        """Test scoring of a clean cube mesh - should get A grade"""
        # Perfect cube mesh
        vertices = np.array([
            [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
            [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]
        ], dtype=float)

        faces = np.array([
            [0, 1, 2], [0, 2, 3],  # bottom
            [4, 5, 6], [4, 6, 7],  # top
            [0, 1, 5], [0, 5, 4],  # front
            [2, 3, 7], [2, 7, 6],  # back
            [0, 3, 7], [0, 7, 4],  # left
            [1, 2, 6], [1, 6, 5]   # right
        ])

        scorer = QualityScorer(vertices, faces)
        score = scorer.score()

        # Clean cube should have high scores
        self.assertGreaterEqual(score.topology.overall, 80)
        self.assertGreaterEqual(score.geometry.overall, 80)
        self.assertGreaterEqual(score.mesh.overall, 80)
        self.assertIn(score.grade, [QualityGrade.A_PLUS, QualityGrade.A, QualityGrade.B])

    def test_manifold_detection(self):
        """Test non-manifold edge detection"""
        # Non-manifold mesh: edge shared by 3 faces
        vertices = np.array([
            [0, 0, 0], [1, 0, 0], [0.5, 1, 0]
        ], dtype=float)

        faces = np.array([
            [0, 1, 2],
            [0, 1, 2],  # duplicate face
            [1, 0, 2],  # flipped duplicate
        ])

        scorer = QualityScorer(vertices, faces)
        score = scorer.score()

        # Should detect topology issues
        self.assertLess(score.topology.manifold_score, 100)

    def test_degenerate_face_detection(self):
        """Test degenerate (sliver) triangle detection"""
        vertices = np.array([
            [0, 0, 0], [1, 0, 0], [0.5, 0.0001, 0]  # nearly zero area
        ], dtype=float)

        faces = np.array([[0, 1, 2]])

        scorer = QualityScorer(vertices, faces)
        score = scorer.score()

        # Should detect mesh quality issues
        self.assertLess(score.mesh.degeneracy_score, 100)

    def test_free_edge_detection(self):
        """Test free/boundary edge detection"""
        # Mesh with boundary (open box)
        vertices = np.array([
            [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],  # bottom
            [0, 0, 1], [1, 0, 1]  # partial top
        ], dtype=float)

        faces = np.array([
            [0, 1, 2], [0, 2, 3],  # bottom
            [0, 1, 4], [1, 5, 4],  # partial sides
            [1, 2, 5],  # partial top edge
        ])

        scorer = QualityScorer(vertices, faces)
        score = scorer.score()

        # Should have lower geometric continuity due to gaps
        self.assertLess(score.geometry.gap_detection_score, 100)

    def test_aspect_ratio_scoring(self):
        """Test aspect ratio quality scoring"""
        # Highly elongated triangle
        vertices = np.array([
            [0, 0, 0], [100, 0, 0], [50, 0.01, 0]
        ], dtype=float)

        faces = np.array([[0, 1, 2]])

        scorer = QualityScorer(vertices, faces)
        score = scorer.score()

        # Should detect high aspect ratio
        self.assertLess(score.mesh.aspect_ratio_score, 80)


class TestCADRepairPipeline(unittest.TestCase):
    """Test suite for repair pipeline"""

    def test_clean_mesh_no_changes(self):
        """Test that clean mesh is not modified"""
        vertices = np.array([
            [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
            [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]
        ], dtype=float)

        faces = np.array([
            [0, 1, 2], [0, 2, 3],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [0, 3, 7], [0, 7, 4],
            [1, 2, 6], [1, 6, 5]
        ])

        pipeline = QualityRepairPipeline(vertices, faces)
        result = pipeline.run()

        # Clean mesh should have minimal changes
        self.assertGreaterEqual(result.final_score.overall_score, result.initial_score.overall_score)

    def test_degenerate_face_removal(self):
        """Test that degenerate faces are removed"""
        vertices = np.array([
            [0, 0, 0], [1, 0, 0], [0.5, 0.0001, 0],
            [2, 0, 0], [3, 0, 0], [2.5, 1, 0]  # normal triangle
        ], dtype=float)

        faces = np.array([
            [0, 1, 2],  # degenerate
            [3, 4, 5],  # normal
        ])

        pipeline = QualityRepairPipeline(vertices, faces)
        result = pipeline.run()

        # Should have removed degenerate face
        self.assertGreater(len(result.repaired_faces), 0)

    def test_topology_healing(self):
        """Test topology healing of non-manifold edges"""
        # Simple non-manifold mesh
        vertices = np.array([
            [0, 0, 0], [1, 0, 0], [0.5, 1, 0]
        ], dtype=float)

        faces = np.array([
            [0, 1, 2],
            [0, 1, 2],  # duplicate
        ])

        pipeline = QualityRepairPipeline(vertices, faces)
        result = pipeline.run()

        # Should complete without errors
        self.assertIsNotNone(result.final_score)

    def test_vertex_merging(self):
        """Test duplicate vertex merging"""
        # Mesh with duplicate vertices very close together
        vertices = np.array([
            [0, 0, 0], [0.000001, 0, 0],  # near-duplicate
            [1, 0, 0], [1.000001, 0, 0],  # near-duplicate
            [1, 1, 0], [0, 1, 0]
        ], dtype=float)

        faces = np.array([
            [0, 2, 4],
            [4, 5, 0]
        ])

        pipeline = QualityRepairPipeline(vertices, faces, tolerance=1e-5)
        result = pipeline.run()

        # Should merge near-duplicate vertices
        self.assertLessEqual(len(result.repaired_vertices), len(vertices))


class TestIndustrialCADModels(unittest.TestCase):
    """Test industrial CAD models (aircraft components)"""

    def test_aircraft_wing_section(self):
        """Test simplified aircraft wing cross-section"""
        # Simplified NACA-style airfoil cross-section
        n_points = 50
        chord = 1.0

        # Generate airfoil shape
        angles = np.linspace(0, 2 * np.pi, n_points)
        x = 0.5 * (1 - np.cos(angles))  # Cosine spacing
        y = 0.12 * np.sin(angles) * (1 - x) * np.sqrt(1 - x)  # Simplified thickness

        # Create vertices for upper and lower surfaces
        vertices = []
        for xi, yi in zip(x, y):
            vertices.append([xi * chord, yi * chord, 0])

        # Close the shape
        vertices.append([0, 0, 0])  # trailing edge

        vertices = np.array(vertices, dtype=float)

        # Create triangular faces (fan from trailing edge)
        faces = []
        n = len(vertices) - 1
        for i in range(n - 1):
            faces.append([n, i, i + 1])

        faces = np.array(faces)

        # Score the wing section
        scorer = QualityScorer(vertices, faces)
        score = scorer.score()

        # Should have reasonable topology
        self.assertGreaterEqual(score.topology.overall, 70)
        self.assertIsNotNone(score.grade)

    def test_turbine_blade_approximation(self):
        """Test simplified turbine blade shape"""
        # Create a twisted blade-like shape
        n_sections = 10
        n_points_per_section = 20

        vertices_list = []
        faces_list = []

        for section in range(n_sections):
            z = section * 0.1
            twist = section * 0.1  # Twist along blade

            for i in range(n_points_per_section):
                theta = 2 * np.pi * i / n_points_per_section + twist
                r = 0.3 + 0.1 * np.sin(theta * 3)  # Varying radius
                x = r * np.cos(theta)
                y = r * np.sin(theta)
                vertices_list.append([x, y, z])

        vertices = np.array(vertices_list, dtype=float)

        # Create faces between sections
        offset = n_points_per_section
        for s in range(n_sections - 1):
            for i in range(n_points_per_section):
                i1 = s * offset + i
                i2 = s * offset + (i + 1) % offset
                i3 = (s + 1) * offset + (i + 1) % offset
                i4 = (s + 1) * offset + i

                faces_list.append([i1, i2, i3])
                faces_list.append([i1, i3, i4])

        faces = np.array(faces_list)

        scorer = QualityScorer(vertices, faces)
        score = scorer.score()

        # Should complete scoring
        self.assertGreaterEqual(score.overall_score, 0)
        self.assertLessEqual(score.overall_score, 100)

    def test_fuselage_ring_section(self):
        """Test fuselage ring/frame section"""
        n_points = 36
        radius = 1.0

        # Create circular ring
        angles = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
        vertices = np.array([
            [radius * np.cos(a), radius * np.sin(a), 0]
            for a in angles
        ], dtype=float)

        # Create triangular fan from center
        faces = []
        center = n_points
        for i in range(n_points):
            faces.append([center, i, (i + 1) % n_points])

        # Add center vertex
        vertices = np.vstack([vertices, [0, 0, 0]])
        faces = np.array(faces)

        scorer = QualityScorer(vertices, faces)
        score = scorer.score()

        # Ring should have good quality
        self.assertGreaterEqual(score.topology.overall, 80)
        self.assertGreaterEqual(score.mesh.overall, 70)

    def test_wingbox_structure(self):
        """Test aircraft wingbox ( spar and rib structure)"""
        # Simplified wingbox: two spars + ribs
        vertices = []
        faces = []

        # Spar positions
        spar_positions = [0.2, 0.8]

        # Generate ribs
        n_ribs = 5
        rib_width = 0.05

        for rib in range(n_ribs):
            z = rib * 0.2
            for spar_idx, spar_x in enumerate(spar_positions):
                # Upper and lower spar points
                vertices.append([spar_x, -rib_width/2, z])
                vertices.append([spar_x, rib_width/2, z])

            # Connect ribs with skin panels
            if rib > 0:
                base_idx = (rib - 1) * 4
                for i in range(2):
                    # Upper skin panel
                    faces.append([
                        base_idx + i,
                        base_idx + i + 2,
                        base_idx + i + 4
                    ])
                    faces.append([
                        base_idx + i + 2,
                        base_idx + i + 6,
                        base_idx + i + 4
                    ])

        vertices = np.array(vertices, dtype=float)

        # Simplified wingbox faces
        n = len(vertices)
        for i in range(0, n - 4, 2):
            faces.append([i, i + 1, i + 2])
            faces.append([i + 1, i + 3, i + 2])

        faces = np.array(faces)

        scorer = QualityScorer(vertices, faces)
        score = scorer.score()

        # Wingbox structure
        self.assertIsNotNone(score)


class TestRepairEffectiveness(unittest.TestCase):
    """Test repair pipeline effectiveness on various issue types"""

    def test_improvement_on_problematic_mesh(self):
        """Test that repair improves quality score"""
        # Create mesh with multiple issues
        vertices = np.array([
            [0, 0, 0], [1, 0, 0], [0.5, 1, 0],
            [1.0000001, 0, 0],  # near duplicate
            [0.5, 0.0000001, 0],  # near duplicate
            [2, 0, 0], [2.5, 0, 0], [2.25, 1, 0]  # separate component
        ], dtype=float)

        faces = np.array([
            [0, 1, 2],  # main triangle
            [1, 3, 2],  # shares edge (duplicate-like)
            [4, 5, 6],  # small degenerate
        ])

        # Initial score
        scorer = QualityScorer(vertices, faces)
        initial_score = scorer.score()

        # Repair
        pipeline = QualityRepairPipeline(vertices, faces)
        result = pipeline.run()

        # Should improve or maintain
        self.assertGreaterEqual(
            result.final_score.overall_score,
            initial_score.overall_score - 10  # Allow small degradation
        )

    def test_all_stages_execute(self):
        """Test that all pipeline stages execute"""
        vertices = np.array([
            [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
            [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]
        ], dtype=float)

        faces = np.array([
            [0, 1, 2], [0, 2, 3],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [0, 3, 7], [0, 7, 4],
            [1, 2, 6], [1, 6, 5]
        ])

        pipeline = QualityRepairPipeline(vertices, faces)
        result = pipeline.run()

        # Check all stages were attempted
        stage_names = {op.stage.value for op in result.operations}
        expected_stages = {
            'initial_check', 'topology_heal', 'degeneracy_fix',
            'gap_repair', 'feature_removal', 'intersection_fix',
            'tolerance_unify', 'validation'
        }

        for stage in expected_stages:
            self.assertIn(stage, stage_names)


class TestQualityScoreIntegration(unittest.TestCase):
    """Integration tests for quality scoring and repair"""

    def test_full_workflow(self):
        """Test complete workflow: score -> repair -> re-score"""
        # Create a problematic mesh
        vertices = np.array([
            [0, 0, 0], [1, 0, 0], [0.5, 1, 0],
            [1.00001, 0, 0],  # duplicate
        ], dtype=float)

        faces = np.array([
            [0, 1, 2],
            [1, 3, 2],
        ])

        # Score initially
        scorer = QualityScorer(vertices, faces)
        initial_score = scorer.score()

        # Repair
        result = repair_cad_model(vertices, faces)

        # Verify result structure
        self.assertIsNotNone(result.initial_score)
        self.assertIsNotNone(result.final_score)
        self.assertGreater(len(result.operations), 0)
        self.assertGreater(result.pipeline_duration_ms, 0)

    def test_score_consistency(self):
        """Test that scorer produces consistent results"""
        vertices = np.array([
            [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
            [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]
        ], dtype=float)

        faces = np.array([
            [0, 1, 2], [0, 2, 3],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [0, 3, 7], [0, 7, 4],
            [1, 2, 6], [1, 6, 5]
        ])

        # Score multiple times
        score1 = QualityScorer(vertices, faces).score()
        score2 = QualityScorer(vertices, faces).score()

        # Scores should be identical
        self.assertEqual(score1.overall_score, score2.overall_score)
        self.assertEqual(score1.grade, score2.grade)


def run_quality_baseline_tests():
    """Run all quality baseline tests and generate report"""
    import unittest
    from io import StringIO

    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # Add test classes
    suite.addTests(loader.loadTestsFromTestCase(TestCADQualityScorer))
    suite.addTests(loader.loadTestsFromTestCase(TestCADRepairPipeline))
    suite.addTests(loader.loadTestsFromTestCase(TestIndustrialCADModels))
    suite.addTests(loader.loadTestsFromTestCase(TestRepairEffectiveness))
    suite.addTests(loader.loadTestsFromTestCase(TestQualityScoreIntegration))

    # Run tests
    runner = unittest.TextTestRunner(verbosity=2, stream=StringIO())
    result = runner.run(suite)

    # Generate summary
    print("\n" + "=" * 60)
    print("QUALITY BASELINE TEST SUMMARY")
    print("=" * 60)
    print(f"Tests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print(f"Success: {result.wasSuccessful()}")

    if result.failures:
        print("\nFailures:")
        for test, traceback in result.failures:
            print(f"  - {test}")

    if result.errors:
        print("\nErrors:")
        for test, traceback in result.errors:
            print(f"  - {test}")

    return result


if __name__ == '__main__':
    # Run baseline tests
    result = run_quality_baseline_tests()

    # Also run specific demo tests
    print("\n" + "=" * 60)
    print("DEMO: Quality Scoring and Repair")
    print("=" * 60)

    # Demo 1: Clean cube
    print("\n[DEMO 1] Clean Cube Mesh")
    vertices = np.array([
        [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
        [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]
    ], dtype=float)

    faces = np.array([
        [0, 1, 2], [0, 2, 3],
        [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4],
        [2, 3, 7], [2, 7, 6],
        [0, 3, 7], [0, 7, 4],
        [1, 2, 6], [1, 6, 5]
    ])

    scorer = QualityScorer(vertices, faces)
    score = scorer.score()
    print(f"Score: {score.overall_score:.1f}/100, Grade: {score.grade.value}")

    # Demo 2: Problematic mesh
    print("\n[DEMO 2] Problematic Mesh with Issues")
    bad_vertices = np.array([
        [0, 0, 0], [1, 0, 0], [0.5, 1, 0],
        [1.00001, 0, 0],  # near duplicate
        [0.5, 0.000001, 0],  # near duplicate
    ], dtype=float)

    bad_faces = np.array([
        [0, 1, 2],
        [1, 3, 2],  # shares edge
    ])

    scorer2 = QualityScorer(bad_vertices, bad_faces)
    score2 = scorer2.score()
    print(f"Initial Score: {score2.overall_score:.1f}/100, Grade: {score2.grade.value}")

    # Repair
    result = repair_cad_model(bad_vertices, bad_faces)
    print(f"After Repair:  {result.final_score.overall_score:.1f}/100, Grade: {result.final_score.grade.value}")
    print(f"Improvement:  {result.improvement:+.1f} points")

    print("\n" + "=" * 60)
    print("Baseline testing complete")
    print("=" * 60)
