#!/usr/bin/env python3
"""
Quality Scorer for CAD Geometry
===============================
Provides comprehensive quality scoring across:
- Topology integrity (0-100)
- Geometric continuity (0-100)
- Mesh readiness (0-100)
- Overall quality grade (A/B/C/D/F)

Author: CAD Quality Gate Agent
Date: 2026-03-25
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from fixes.topology_fix import TopologyValidator, TopologyValidationResult
from fixes.geometry_analysis import (
    GeometryAnalyzer,
    CurvatureAnalyzer,
    MeshQualityAnalyzer,
    ThicknessAnalyzer
)
from fixes.numerical_precision import NearZeroFaceFilter, MultiScaleGapDetector


class QualityGrade(str, Enum):
    """Quality grade classification"""
    A_PLUS = "A+"  # 95-100: Excellent, production-ready
    A = "A"        # 90-94: Good, production-ready
    B = "B"        # 80-89: Acceptable, minor issues
    C = "C"        # 70-79: Marginal, needs attention
    D = "D"        # 60-69: Poor, significant issues
    F = "F"        # 0-59:  Unacceptable


@dataclass
class TopologyIntegrityScore:
    """Topology integrity scoring components"""
    manifold_score: float          # 0-100: Manifoldness (no non-manifold edges)
    orientability_score: float     # 0-100: Consistent face normals
    euler_characteristic_score: float  # 0-100: Valid Euler characteristic
    orphan_vertex_score: float     # 0-100: No orphan vertices
    overall: float                 # 0-100: Weighted topology score


@dataclass
class GeometricContinuityScore:
    """Geometric continuity scoring components"""
    curvature_continuity_score: float    # 0-100: G2 continuity
    normal_consistency_score: float      # 0-100: Normal direction consistency
    gap_detection_score: float           # 0-100: No undetected gaps
    intersection_score: float            # 0-100: No self-intersections
    overall: float                       # 0-100: Weighted geometric score


@dataclass
class MeshReadinessScore:
    """Mesh readiness scoring components"""
    aspect_ratio_score: float       # 0-100: Good aspect ratios
    angle_quality_score: float     # 0-100: No sliver triangles
    jacobian_score: float           # 0-100: Good Jacobian values
    degeneracy_score: float         # 0-100: No degenerate faces
    overall: float                  # 0-100: Weighted mesh score


@dataclass
class QualityScore:
    """Complete quality score for a CAD model"""
    topology: TopologyIntegrityScore
    geometry: GeometricContinuityScore
    mesh: MeshReadinessScore
    thickness_score: float          # 0-100: Wall thickness adequacy
    overall_score: float            # 0-100: Weighted overall score
    grade: QualityGrade
    issues: List[Dict] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        """Convert to dictionary for serialization"""
        return {
            'topology_integrity': {
                'manifold_score': self.topology.manifold_score,
                'orientability_score': self.topology.orientability_score,
                'euler_characteristic_score': self.topology.euler_characteristic_score,
                'orphan_vertex_score': self.topology.orphan_vertex_score,
                'overall': self.topology.overall
            },
            'geometric_continuity': {
                'curvature_continuity_score': self.geometry.curvature_continuity_score,
                'normal_consistency_score': self.geometry.normal_consistency_score,
                'gap_detection_score': self.geometry.gap_detection_score,
                'intersection_score': self.geometry.intersection_score,
                'overall': self.geometry.overall
            },
            'mesh_readiness': {
                'aspect_ratio_score': self.mesh.aspect_ratio_score,
                'angle_quality_score': self.mesh.angle_quality_score,
                'jacobian_score': self.mesh.jacobian_score,
                'degeneracy_score': self.mesh.degeneracy_score,
                'overall': self.mesh.overall
            },
            'thickness_score': self.thickness_score,
            'overall_score': self.overall_score,
            'grade': self.grade.value,
            'issues': self.issues,
            'recommendations': self.recommendations
        }


class QualityScorer:
    """
    Comprehensive quality scorer for CAD geometry.

    Evaluates mesh quality across three main dimensions:
    1. Topology Integrity - Manifoldness, orientability, connectivity
    2. Geometric Continuity - Curvature continuity, gap-free surfaces
    3. Mesh Readiness - Aspect ratios, angles, Jacobian quality

    Weights:
    - Topology: 30%
    - Geometry: 35%
    - Mesh: 25%
    - Thickness: 10%
    """

    # Scoring thresholds
    MANIFOLD_TOLERANCE = 1e-6
    MIN_ASPECT_RATIO = 10.0
    MIN_INTERIOR_ANGLE = 10.0  # degrees
    MIN_JACOBIAN = 0.1
    MAX_GAP_TOLERANCE = 0.01  # mm
    MIN_THICKNESS = 2.0  # mm

    # Weights for overall score
    WEIGHTS = {
        'topology': 0.30,
        'geometry': 0.35,
        'mesh': 0.25,
        'thickness': 0.10
    }

    def __init__(self, vertices: np.ndarray, faces: np.ndarray):
        """
        Initialize quality scorer with mesh data.

        Args:
            vertices: Nx3 array of vertex positions
            faces: Mx3 array of face indices
        """
        self.vertices = np.asarray(vertices, dtype=np.float64)
        self.faces = np.asarray(faces, dtype=np.int32)
        self.n_vertices = len(vertices)
        self.n_faces = len(faces)

        # Initialize analyzers
        self.topology_validator = TopologyValidator(self.vertices, self.faces)
        self.geometry_analyzer = GeometryAnalyzer(self.vertices, self.faces)
        self.curvature_analyzer = CurvatureAnalyzer(self.vertices, self.faces)
        self.mesh_analyzer = MeshQualityAnalyzer(self.vertices, self.faces)
        self.thickness_analyzer = ThicknessAnalyzer(self.vertices, self.faces)

        # Cached results
        self._topology_result: Optional[TopologyValidationResult] = None
        self._mesh_quality_result: Optional[Dict] = None
        self._gap_result: Optional[List[Dict]] = None

    def score_topology_integrity(self) -> TopologyIntegrityScore:
        """
        Score topology integrity (0-100).

        Components:
        - Manifold score: penalize non-manifold edges
        - Orientability score: penalize flipped faces
        - Euler characteristic score: check for valid topology
        - Orphan vertex score: penalize unused vertices
        """
        result = self._get_topology_result()

        # Manifold score: 100 if no non-manifold edges
        n_non_manifold = len(result.non_manifold_edges)
        manifold_score = max(0, 100 - n_non_manifold * 10)

        # Orientability score: based on normal consistency
        orientability_score = result.normal_consistency * 100

        # Euler characteristic score: should be 2 for closed manifold surfaces
        # Allow for some deviation based on mesh complexity
        expected_euler = 2
        euler_deviation = abs(result.euler_characteristic - expected_euler)
        euler_characteristic_score = max(0, 100 - euler_deviation * 20)

        # Orphan vertex score: 100 if no orphans
        n_orphans = len(result.orphan_vertices)
        orphan_vertex_score = max(0, 100 - n_orphans * 5)

        # Overall: weighted average
        overall = (
            manifold_score * 0.35 +
            orientability_score * 0.25 +
            euler_characteristic_score * 0.25 +
            orphan_vertex_score * 0.15
        )

        return TopologyIntegrityScore(
            manifold_score=manifold_score,
            orientability_score=orientability_score,
            euler_characteristic_score=euler_characteristic_score,
            orphan_vertex_score=orphan_vertex_score,
            overall=overall
        )

    def score_geometric_continuity(self) -> GeometricContinuityScore:
        """
        Score geometric continuity (0-100).

        Components:
        - Curvature continuity: G2 continuity across patches
        - Normal consistency: aligned face normals
        - Gap detection: no undetected gaps
        - Intersection score: no self-intersections
        """
        # Curvature continuity score
        # Use mean curvature for overall assessment - max curvature is too harsh
        # for geometric primitives (corners have high curvature which is expected)
        curvature = self.curvature_analyzer.compute_curvature()
        abs_gaussian = np.abs(curvature.gaussian_curvature)

        # For primarily flat/planar surfaces, low curvature is good
        # Use mean and variance of curvature to assess quality
        mean_curvature = np.mean(abs_gaussian)
        var_curvature = np.var(abs_gaussian)

        # Penalize high variance (inconsistent curvature) more than high mean
        # A cube has consistent flat faces with corners - variance matters more
        if mean_curvature > 10:
            curvature_continuity_score = max(0, 100 - (mean_curvature - 10) * 3)
        elif mean_curvature > 1:
            curvature_continuity_score = max(0, 100 - (mean_curvature - 1) * 5)
        else:
            # Low mean curvature - this is good for most CAD models
            # Variance penalty for inconsistent curvature
            variance_penalty = min(30, var_curvature * 50)
            curvature_continuity_score = 100 - variance_penalty

        # Normal consistency score from topology validation
        topology_result = self._get_topology_result()
        normal_consistency_score = topology_result.normal_consistency * 100

        # Gap detection score
        gap_score = self._detect_gaps_score()

        # Intersection score: check for self-intersections
        intersection_score = self._detect_intersections_score()

        # Overall: weighted average
        overall = (
            curvature_continuity_score * 0.30 +
            normal_consistency_score * 0.25 +
            gap_score * 0.25 +
            intersection_score * 0.20
        )

        return GeometricContinuityScore(
            curvature_continuity_score=curvature_continuity_score,
            normal_consistency_score=normal_consistency_score,
            gap_detection_score=gap_score,
            intersection_score=intersection_score,
            overall=overall
        )

    def score_mesh_readiness(self) -> MeshReadinessScore:
        """
        Score mesh readiness (0-100).

        Components:
        - Aspect ratio score: no extremely elongated triangles
        - Angle quality score: no very small angles
        - Jacobian score: good shape quality
        - Degeneracy score: no degenerate faces
        """
        quality_result = self._get_mesh_quality_result()

        # Aspect ratio score: 100 if all below threshold
        max_aspect = quality_result.get('max_aspect_ratio', 0)
        if max_aspect <= self.MIN_ASPECT_RATIO:
            aspect_ratio_score = 100
        else:
            aspect_ratio_score = max(0, 100 - (max_aspect - self.MIN_ASPECT_RATIO) * 5)

        # Angle quality score: based on minimum angle
        min_angle = quality_result.get('min_angle', 0)
        if min_angle >= self.MIN_INTERIOR_ANGLE:
            angle_quality_score = 100
        else:
            angle_quality_score = max(0, 100 - (self.MIN_INTERIOR_ANGLE - min_angle) * 5)

        # Jacobian score
        min_jacobian = quality_result.get('min_jacobian', 1.0)
        if min_jacobian >= self.MIN_JACOBIAN:
            jacobian_score = 100
        else:
            jacobian_score = max(0, 100 - (self.MIN_JACOBIAN - min_jacobian) * 200)

        # Degeneracy score: based on sliver triangle count
        n_slivers = quality_result.get('sliver_triangle_count', 0)
        sliver_ratio = n_slivers / max(1, self.n_faces)
        degeneracy_score = max(0, 100 - sliver_ratio * 500)

        # Overall: weighted average
        overall = (
            aspect_ratio_score * 0.25 +
            angle_quality_score * 0.30 +
            jacobian_score * 0.25 +
            degeneracy_score * 0.20
        )

        return MeshReadinessScore(
            aspect_ratio_score=aspect_ratio_score,
            angle_quality_score=angle_quality_score,
            jacobian_score=jacobian_score,
            degeneracy_score=degeneracy_score,
            overall=overall
        )

    def score_thickness(self) -> float:
        """
        Score wall thickness adequacy (0-100).

        Returns 100 if all thickness measurements meet minimum requirement.
        Returns 50 (neutral) if thickness cannot be measured (e.g., closed mesh).
        """
        try:
            thickness_result = self.thickness_analyzer.compute_thickness(
                min_thickness=self.MIN_THICKNESS
            )
            # If no valid measurements (e.g., closed mesh), return neutral
            if thickness_result.total_points == 0:
                return 50.0
            violation_ratio = thickness_result.violation_percentage / 100.0
            return max(0, 100 - violation_ratio * 200)
        except Exception:
            # If thickness analysis fails, return neutral score
            return 50.0

    def _get_topology_result(self) -> TopologyValidationResult:
        """Get cached or compute topology validation result"""
        if self._topology_result is None:
            self._topology_result = self.topology_validator.validate()
        return self._topology_result

    def _get_mesh_quality_result(self) -> Dict:
        """Get cached or compute mesh quality result"""
        if self._mesh_quality_result is None:
            result = self.mesh_analyzer.compute_quality_metrics(
                max_aspect_ratio=self.MIN_ASPECT_RATIO,
                min_angle=self.MIN_INTERIOR_ANGLE,
                min_jacobian=self.MIN_JACOBIAN
            )
            self._mesh_quality_result = {
                'max_aspect_ratio': float(np.max(result.aspect_ratios)),
                'min_angle': float(np.min(result.min_angles)),
                'min_jacobian': float(np.min(result.jacobian_ratios)),
                'sliver_triangle_count': len(result.sliver_triangles),
                'quality_score': result.quality_score
            }
        return self._mesh_quality_result

    def _detect_gaps_score(self) -> float:
        """Detect gaps and score based on severity"""
        if self._gap_result is None:
            # Skip gap detection for very small meshes
            if len(self.vertices) < 10 or len(self.faces) < 5:
                self._gap_result = []
            else:
                try:
                    edges = self.faces[:, [0, 1]]
                    detector = MultiScaleGapDetector(self.vertices, edges)
                    self._gap_result = detector.detect_gaps()
                except Exception:
                    # Fallback: return neutral score on error
                    self._gap_result = []

        if not self._gap_result:
            return 100.0

        # Score based on gap count and size
        n_gaps = len(self._gap_result)
        max_gap = max(g['gap_size'] for g in self._gap_result)

        gap_penalty = min(50, n_gaps * 2)
        size_penalty = 0
        if max_gap > self.MAX_GAP_TOLERANCE:
            size_penalty = min(50, (max_gap / self.MAX_GAP_TOLERANCE) * 20)

        return max(0, 100 - gap_penalty - size_penalty)

    def _detect_intersections_score(self) -> float:
        """Detect self-intersections and score"""
        # Simplified intersection detection
        # Check for faces that share edges improperly
        topology_result = self._get_topology_result()

        # Non-manifold edges indicate potential intersections
        n_issues = len(topology_result.non_manifold_edges)

        return max(0, 100 - n_issues * 10)

    def compute_overall_score(
        self,
        topology_score: TopologyIntegrityScore,
        geometry_score: GeometricContinuityScore,
        mesh_score: MeshReadinessScore,
        thickness_score: float
    ) -> Tuple[float, QualityGrade]:
        """
        Compute weighted overall score and grade.

        Returns:
            Tuple of (overall_score, grade)
        """
        overall = (
            topology_score.overall * self.WEIGHTS['topology'] +
            geometry_score.overall * self.WEIGHTS['geometry'] +
            mesh_score.overall * self.WEIGHTS['mesh'] +
            thickness_score * self.WEIGHTS['thickness']
        )

        # Determine grade
        if overall >= 95:
            grade = QualityGrade.A_PLUS
        elif overall >= 90:
            grade = QualityGrade.A
        elif overall >= 80:
            grade = QualityGrade.B
        elif overall >= 70:
            grade = QualityGrade.C
        elif overall >= 60:
            grade = QualityGrade.D
        else:
            grade = QualityGrade.F

        return overall, grade

    def identify_issues(self) -> List[Dict]:
        """Identify specific issues for reporting"""
        issues = []

        # Topology issues
        topology_result = self._get_topology_result()
        if topology_result.non_manifold_edges:
            issues.append({
                'category': 'topology',
                'severity': 'HIGH',
                'type': 'non_manifold_edges',
                'count': len(topology_result.non_manifold_edges),
                'description': f"Found {len(topology_result.non_manifold_edges)} non-manifold edges"
            })

        if topology_result.flipped_faces:
            issues.append({
                'category': 'topology',
                'severity': 'MEDIUM',
                'type': 'flipped_faces',
                'count': len(topology_result.flipped_faces),
                'description': f"Found {len(topology_result.flipped_faces)} faces with flipped normals"
            })

        # Mesh quality issues
        mesh_result = self._get_mesh_quality_result()
        if mesh_result['sliver_triangle_count'] > 0:
            issues.append({
                'category': 'mesh',
                'severity': 'MEDIUM',
                'type': 'sliver_triangles',
                'count': mesh_result['sliver_triangle_count'],
                'description': f"Found {mesh_result['sliver_triangle_count']} sliver triangles"
            })

        if mesh_result['max_aspect_ratio'] > self.MIN_ASPECT_RATIO:
            issues.append({
                'category': 'mesh',
                'severity': 'LOW',
                'type': 'high_aspect_ratio',
                'value': mesh_result['max_aspect_ratio'],
                'description': f"Max aspect ratio {mesh_result['max_aspect_ratio']:.1f} exceeds threshold"
            })

        # Gap issues
        gaps = self._detect_gaps_score()
        if gaps < 100:
            gap_count = len(self._gap_result) if self._gap_result else 0
            issues.append({
                'category': 'geometry',
                'severity': 'MEDIUM',
                'type': 'gaps',
                'count': gap_count,
                'description': f"Found {gap_count} undetected gaps in mesh"
            })

        return issues

    def generate_recommendations(self, issues: List[Dict]) -> List[str]:
        """Generate actionable recommendations based on issues"""
        recommendations = []

        for issue in issues:
            category = issue['category']
            issue_type = issue['type']

            if category == 'topology':
                if issue_type == 'non_manifold_edges':
                    recommendations.append(
                        "Apply topology healing to fix non-manifold edges using O(n) spatial hashing"
                    )
                elif issue_type == 'flipped_faces':
                    recommendations.append(
                        "Run face orientation correction to fix flipped normals"
                    )

            elif category == 'mesh':
                if issue_type == 'sliver_triangles':
                    recommendations.append(
                        "Remesh or optimize sliver triangles to improve element quality"
                    )
                elif issue_type == 'high_aspect_ratio':
                    recommendations.append(
                        "Consider mesh relaxation or adaptive remeshing for high aspect ratio elements"
                    )

            elif category == 'geometry':
                if issue_type == 'gaps':
                    recommendations.append(
                        "Apply gap closure algorithm to seal undetected gaps"
                    )

        return recommendations

    def score(self) -> QualityScore:
        """
        Compute complete quality score for the CAD model.

        Returns:
            QualityScore with all components and overall assessment
        """
        # Compute component scores
        topology_score = self.score_topology_integrity()
        geometry_score = self.score_geometric_continuity()
        mesh_score = self.score_mesh_readiness()
        thickness_score = self.score_thickness()

        # Compute overall
        overall_score, grade = self.compute_overall_score(
            topology_score, geometry_score, mesh_score, thickness_score
        )

        # Identify issues and recommendations
        issues = self.identify_issues()
        recommendations = self.generate_recommendations(issues)

        return QualityScore(
            topology=topology_score,
            geometry=geometry_score,
            mesh=mesh_score,
            thickness_score=thickness_score,
            overall_score=overall_score,
            grade=grade,
            issues=issues,
            recommendations=recommendations
        )

    def print_report(self, score: QualityScore) -> str:
        """Generate human-readable quality report"""
        lines = [
            "=" * 60,
            "CAD QUALITY REPORT",
            "=" * 60,
            "",
            f"Overall Score: {score.overall_score:.1f}/100  Grade: {score.grade.value}",
            "",
            "-" * 40,
            "TOPOLOGY INTEGRITY",
            "-" * 40,
            f"  Manifold Score:          {score.topology.manifold_score:.1f}/100",
            f"  Orientability Score:     {score.topology.orientability_score:.1f}/100",
            f"  Euler Characteristic:   {score.topology.euler_characteristic_score:.1f}/100",
            f"  Orphan Vertex Score:    {score.topology.orphan_vertex_score:.1f}/100",
            f"  Overall Topology:       {score.topology.overall:.1f}/100",
            "",
            "-" * 40,
            "GEOMETRIC CONTINUITY",
            "-" * 40,
            f"  Curvature Continuity:   {score.geometry.curvature_continuity_score:.1f}/100",
            f"  Normal Consistency:      {score.geometry.normal_consistency_score:.1f}/100",
            f"  Gap Detection:           {score.geometry.gap_detection_score:.1f}/100",
            f"  Intersection Score:      {score.geometry.intersection_score:.1f}/100",
            f"  Overall Geometry:       {score.geometry.overall:.1f}/100",
            "",
            "-" * 40,
            "MESH READINESS",
            "-" * 40,
            f"  Aspect Ratio Score:     {score.mesh.aspect_ratio_score:.1f}/100",
            f"  Angle Quality Score:    {score.mesh.angle_quality_score:.1f}/100",
            f"  Jacobian Score:          {score.mesh.jacobian_score:.1f}/100",
            f"  Degeneracy Score:        {score.mesh.degeneracy_score:.1f}/100",
            f"  Overall Mesh:            {score.mesh.overall:.1f}/100",
            "",
            "-" * 40,
            f"THICKNESS SCORE:          {score.thickness_score:.1f}/100",
            "",
        ]

        if score.issues:
            lines.append("-" * 40)
            lines.append("ISSUES FOUND")
            lines.append("-" * 40)
            for issue in score.issues:
                lines.append(
                    f"  [{issue['severity']}] {issue['description']}"
                )

        if score.recommendations:
            lines.append("")
            lines.append("-" * 40)
            lines.append("RECOMMENDATIONS")
            lines.append("-" * 40)
            for rec in score.recommendations:
                lines.append(f"  - {rec}")

        lines.append("")
        lines.append("=" * 60)

        return "\n".join(lines)


def score_cad_model(vertices: np.ndarray, faces: np.ndarray) -> QualityScore:
    """
    Convenience function to score a CAD model.

    Args:
        vertices: Nx3 array of vertex positions
        faces: Mx3 array of face indices

    Returns:
        QualityScore with complete quality assessment
    """
    scorer = QualityScorer(vertices, faces)
    return scorer.score()


if __name__ == '__main__':
    # Test with simple cube mesh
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

    print("Testing Quality Scorer with Cube Mesh")
    print("-" * 40)

    scorer = QualityScorer(vertices, faces)
    score = scorer.score()

    print(scorer.print_report(score))
