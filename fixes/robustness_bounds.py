#!/usr/bin/env python3
"""
Robustness Bounds for Aircraft CAD System
Prevents resource exhaustion attacks against geometry processing algorithms.

Target Failures:
- #3: Topology Bomb Defense (100k micro-faces timeout)
- #4: Infinite Refinement Loop (spiral features OOM)
- #5: Combined Vector Attack (triple attack crash)
- #10: Non-Manifold at Junction (80% pass rate)

Root Cause: No input complexity budgets, time budgets, or memory limits.
Required Fix: Comprehensive hard bounds on all geometry operations.
"""

import time
import signal
import functools
import resource
import threading
import multiprocessing
from typing import Callable, Any, Optional, Dict, List, Tuple
from dataclasses import dataclass
from enum import Enum
import psutil
import numpy as np


class AttackPattern(Enum):
    """Detected attack patterns"""
    TOPOLOGY_BOMB = "topology_bomb"
    INFINITE_REFINEMENT = "infinite_refinement"
    COMBINED_VECTOR = "combined_vector"
    SELF_INTERSECTION = "self_intersection"
    NORMAL_FLIP = "normal_flip"
    NON_MANIFOLD = "non_manifold"
    UNKNOWN = "unknown"


@dataclass
class ComplexityBudget:
    """Resource limits for geometry operations"""
    max_faces: int = 50000
    max_vertices: int = 50000
    max_edges: int = 100000
    max_time_seconds: float = 30.0
    max_memory_mb: int = 2048
    max_recursion_depth: int = 100
    min_element_size: float = 1e-6
    max_aspect_ratio: float = 1000.0
    max_operations: int = 1000000
    # New parameters for intelligent simplification
    quality_threshold: float = 0.8
    max_normal_angle_deviation: float = 30.0  # degrees
    vertex_cluster_tolerance: float = 1e-4


@dataclass
class OperationResult:
    """Result of bounded operation"""
    success: bool
    result: Any = None
    attack_pattern: Optional[AttackPattern] = None
    complexity_score: float = 0.0
    execution_time: float = 0.0
    memory_peak_mb: float = 0.0
    rejection_reason: str = ""
    simplified: bool = False
    quality_preserved: float = 1.0


class ResourceExceededError(Exception):
    """Raised when resource limits are exceeded"""
    def __init__(self, reason: str, attack_pattern: AttackPattern = AttackPattern.UNKNOWN):
        self.reason = reason
        self.attack_pattern = attack_pattern
        super().__init__(f"Resource exceeded: {reason}")


class TimeoutError(Exception):
    """Operation timed out"""
    pass


class MemoryExceededError(Exception):
    """Memory limit exceeded"""
    pass


class GeometryComplexityAnalyzer:
    """Analyzes geometry complexity and detects attack patterns"""

    def __init__(self, budget: ComplexityBudget):
        self.budget = budget

    def analyze_mesh(self, vertices: np.ndarray, faces: np.ndarray) -> Dict[str, Any]:
        """Comprehensive mesh analysis for attack detection"""
        num_vertices = len(vertices)
        num_faces = len(faces)

        # Calculate edge count (each face has 3 edges, but shared)
        estimated_edges = num_faces * 3 // 2  # Approximation

        # Calculate complexity metrics
        face_areas = self._calculate_face_areas(vertices, faces)
        aspect_ratios = self._calculate_aspect_ratios(vertices, faces)

        # Detect attack patterns
        attacks = self._detect_attack_patterns(
            num_vertices, num_faces, estimated_edges,
            face_areas, aspect_ratios
        )

        return {
            'num_vertices': num_vertices,
            'num_faces': num_faces,
            'estimated_edges': estimated_edges,
            'face_areas': face_areas,
            'aspect_ratios': aspect_ratios,
            'attacks_detected': attacks,
            'complexity_score': self._calculate_complexity_score(
                num_vertices, num_faces, estimated_edges
            )
        }

    def _calculate_face_areas(self, vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
        """Calculate areas of all faces"""
        if len(faces) == 0:
            return np.array([])

        v0 = vertices[faces[:, 0]]
        v1 = vertices[faces[:, 1]]
        v2 = vertices[faces[:, 2]]

        # Cross product magnitude gives twice the area
        cross = np.cross(v1 - v0, v2 - v0)
        areas = 0.5 * np.linalg.norm(cross, axis=1)
        return areas

    def _calculate_aspect_ratios(self, vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
        """Calculate aspect ratios of faces (edge length ratio)"""
        ratios = []
        for face in faces:
            if len(face) < 3:
                continue

            v0, v1, v2 = vertices[face[0]], vertices[face[1]], vertices[face[2]]

            # Calculate edge lengths
            e0 = np.linalg.norm(v1 - v0)
            e1 = np.linalg.norm(v2 - v1)
            e2 = np.linalg.norm(v0 - v2)

            edges = [e0, e1, e2]
            if min(edges) > 1e-10:  # Avoid division by zero
                ratio = max(edges) / min(edges)
                ratios.append(ratio)

        return np.array(ratios) if ratios else np.array([])

    def _detect_attack_patterns(
        self, num_vertices: int, num_faces: int, estimated_edges: int,
        face_areas: np.ndarray, aspect_ratios: np.ndarray
    ) -> List[AttackPattern]:
        """Detect specific attack patterns"""
        attacks = []

        # Topology Bomb Detection
        if num_faces > self.budget.max_faces:
            attacks.append(AttackPattern.TOPOLOGY_BOMB)

        # Micro-face detection (many tiny faces)
        if len(face_areas) > 0:
            micro_face_ratio = np.sum(face_areas < self.budget.min_element_size) / len(face_areas)
            if micro_face_ratio > 0.5:  # More than 50% are micro-faces
                attacks.append(AttackPattern.TOPOLOGY_BOMB)

        # High aspect ratio detection (degenerate faces)
        if len(aspect_ratios) > 0:
            extreme_ratio_ratio = np.sum(aspect_ratios > self.budget.max_aspect_ratio) / len(aspect_ratios)
            if extreme_ratio_ratio > 0.3:  # More than 30% are extreme
                attacks.append(AttackPattern.INFINITE_REFINEMENT)

        # Combined vector attack (multiple violations)
        violation_count = sum([
            num_faces > self.budget.max_faces,
            num_vertices > self.budget.max_vertices,
            estimated_edges > self.budget.max_edges
        ])
        if violation_count >= 2:
            attacks.append(AttackPattern.COMBINED_VECTOR)

        return attacks

    def _calculate_complexity_score(self, num_vertices: int, num_faces: int, num_edges: int) -> float:
        """Calculate overall complexity score"""
        # Weighted sum normalized by budget
        score = (
            (num_vertices / self.budget.max_vertices) * 0.3 +
            (num_faces / self.budget.max_faces) * 0.5 +
            (num_edges / self.budget.max_edges) * 0.2
        )
        return score


class IntelligentSimplifier:
    """Smart mesh simplifier that preserves topology and detects non-manifold structures"""

    def __init__(self, budget: ComplexityBudget):
        self.budget = budget
        self.analyzer = GeometryComplexityAnalyzer(budget)

    def predict_complexity(self, vertices: np.ndarray, faces: np.ndarray) -> Dict[str, Any]:
        """
        Predict if mesh will cause topology issues before processing.
        Uses vertex/face ratio, average edge length, and normal variance.
        """
        num_vertices = len(vertices)
        num_faces = len(faces)

        # Calculate metrics
        if num_faces == 0:
            return {
                'is_suspicious': False,
                'topology_bomb_risk': 0.0,
                'non_manifold_risk': 0.0,
                'predicted_issues': []
            }

        # Vertex to face ratio (normal mesh ~0.5-2.0)
        vfr = num_vertices / num_faces if num_faces > 0 else 0

        # Average edge length
        edge_lengths = self._calculate_edge_lengths(vertices, faces)
        avg_edge_length = np.mean(edge_lengths) if len(edge_lengths) > 0 else 0
        edge_length_variance = np.var(edge_lengths) if len(edge_lengths) > 0 else 0

        # Normal variance (indicates complexity/spiral features)
        normals = self._calculate_normals(vertices, faces)
        normal_variance = np.var(normals, axis=0).sum() if len(normals) > 0 else 0

        # Calculate risk scores
        topology_bomb_risk = self._calculate_topology_bomb_risk(
            num_vertices, num_faces, vfr, edge_length_variance
        )

        non_manifold_risk = self._calculate_non_manifold_risk(
            vertices, faces, edge_lengths, normals
        )

        # Identify potential issues
        issues = []
        if topology_bomb_risk > 0.7:
            issues.append("high_topology_bomb_risk")
        if non_manifold_risk > 0.7:
            issues.append("high_non_manifold_risk")
        if normal_variance > 2.0:
            issues.append("high_normal_variance")
        if edge_length_variance > 1e-4:
            issues.append("high_edge_length_variance")

        return {
            'is_suspicious': topology_bomb_risk > 0.5 or non_manifold_risk > 0.5,
            'topology_bomb_risk': topology_bomb_risk,
            'non_manifold_risk': non_manifold_risk,
            'vertex_face_ratio': vfr,
            'avg_edge_length': avg_edge_length,
            'edge_length_variance': edge_length_variance,
            'normal_variance': normal_variance,
            'predicted_issues': issues
        }

    def _calculate_edge_lengths(self, vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
        """Calculate all edge lengths in mesh"""
        if len(faces) == 0:
            return np.array([])

        edges = set()
        for face in faces:
            for i in range(len(face)):
                e = tuple(sorted([face[i], face[(i + 1) % len(face)]]))
                edges.add(e)

        lengths = []
        for e in edges:
            if e[0] < len(vertices) and e[1] < len(vertices):
                length = np.linalg.norm(vertices[e[0]] - vertices[e[1]])
                lengths.append(length)

        return np.array(lengths)

    def _calculate_normals(self, vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
        """Calculate face normals"""
        if len(faces) == 0:
            return np.array([])

        normals = []
        for face in faces:
            if len(face) >= 3:
                v0, v1, v2 = vertices[face[0]], vertices[face[1]], vertices[face[2]]
                cross = np.cross(v1 - v0, v2 - v0)
                norm = np.linalg.norm(cross)
                if norm > 1e-10:
                    normals.append(cross / norm)

        return np.array(normals) if normals else np.array([])

    def _calculate_topology_bomb_risk(
        self, num_vertices: int, num_faces: int, vfr: float, edge_variance: float
    ) -> float:
        """Calculate probability of topology bomb"""
        risk = 0.0

        # Too many faces relative to vertices (suspicious)
        if num_faces > self.budget.max_faces:
            risk += 0.4
        elif num_faces > self.budget.max_faces * 0.5:
            risk += 0.2

        # Abnormal vertex-face ratio
        if vfr < 0.2:  # Many faces per vertex = micro-faces
            risk += 0.3
        elif vfr > 10:  # Very few faces per vertex
            risk += 0.2

        # High edge length variance (indicates spiral/recursive features)
        if edge_variance > 1e-6:
            risk += 0.3
        elif edge_variance > 1e-8:
            risk += 0.15

        return min(risk, 1.0)

    def _calculate_non_manifold_risk(
        self, vertices: np.ndarray, faces: np.ndarray,
        edge_lengths: np.ndarray, normals: np.ndarray
    ) -> float:
        """Calculate probability of non-manifold geometry at junctions"""
        risk = 0.0

        # Check for vertex clusters (potential non-manifold merge points)
        vertex_cluster_count = self._detect_vertex_clusters(vertices)
        if vertex_cluster_count > 0:
            risk += min(0.4, vertex_cluster_count * 0.05)

        # High normal variance at edges (junction normal flip)
        if len(normals) > 0:
            normal_variance = np.var(normals, axis=0).sum()
            if normal_variance > 1.0:
                risk += 0.3

        # Edge length anomalies near vertices (indicates T-junctions)
        if len(edge_lengths) > 0:
            edge_variance = np.var(edge_lengths)
            median_length = np.median(edge_lengths)
            short_edge_ratio = np.sum(edge_lengths < median_length * 0.1) / len(edge_lengths)
            if short_edge_ratio > 0.1:
                risk += 0.3

        return min(risk, 1.0)

    def _detect_vertex_clusters(self, vertices: np.ndarray) -> int:
        """Detect clusters of vertices that may indicate non-manifold geometry"""
        if len(vertices) < 2:
            return 0

        # Find vertices that are very close (within tolerance)
        clusters = []
        tolerance = self.budget.vertex_cluster_tolerance

        for i in range(len(vertices)):
            for j in range(i + 1, len(vertices)):
                dist = np.linalg.norm(vertices[i] - vertices[j])
                if dist < tolerance:
                    clusters.append((i, j))

        return len(clusters)

    def progressive_decimate(
        self, mesh: Tuple[np.ndarray, np.ndarray],
        target_faces: int, quality_threshold: float = 0.8
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Decimate mesh progressively while preserving quality.
        Uses quadric error simplification with normal cone preservation.
        """
        vertices, faces = mesh
        num_faces = len(faces)

        if num_faces <= target_faces:
            return vertices, faces, 1.0

        # Stage 1: Quality-preserving decimation with normal cone control
        decimated_v, decimated_f, quality1 = self._quadric_error_decimate(
            vertices, faces, target_faces, quality_threshold
        )

        # Stage 2: Vertex cluster consolidation for non-manifold detection
        consolidated_v, consolidated_f, quality2 = self._vertex_cluster_consolidate(
            decimated_v, decimated_f
        )

        # Combined quality score
        final_quality = quality1 * 0.6 + quality2 * 0.4

        return consolidated_v, consolidated_f, final_quality

    def _quadric_error_decimate(
        self, vertices: np.ndarray, faces: np.ndarray,
        target_faces: int, quality_threshold: float
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Quadric error-based mesh simplification with normal cone angle control.
        Preserves visual quality by controlling edge collapse angles.
        """
        current_faces = len(faces)
        decimation_factor = target_faces / current_faces if current_faces > 0 else 1.0

        if decimation_factor >= 1.0:
            return vertices, faces, 1.0

        # Calculate quadric error metrics for each vertex
        quadric_errors = self._compute_quadric_errors(vertices, faces)

        # Calculate normal cones for topology preservation
        normal_cones = self._compute_normal_cones(vertices, faces)

        # Iteratively collapse edges with lowest quadric error
        decimated_faces = faces.copy()
        decimated_vertices = vertices.copy()
        quadric_errors = quadric_errors.copy()
        normal_cones = normal_cones.copy()

        max_normal_angle = self.budget.max_normal_angle_deviation
        min_quality = quality_threshold

        iteration = 0
        max_iterations = min(len(faces), 10000)

        while len(decimated_faces) > target_faces and iteration < max_iterations:
            # Find edge with minimum quadric error
            min_error_idx = np.argmin(quadric_errors)
            if min_error_idx >= len(decimated_faces):
                break

            # Check if collapse would violate normal cone angle
            if not self._check_normal_cone_collapse(
                decimated_vertices, decimated_faces, min_error_idx,
                normal_cones, max_normal_angle
            ):
                quadric_errors[min_error_idx] = np.inf  # Skip this edge
                iteration += 1
                continue

            # Perform edge collapse
            new_vertices, new_faces, error = self._collapse_edge(
                decimated_vertices, decimated_faces, min_error_idx, quadric_errors
            )

            if new_vertices is None:
                break

            decimated_vertices = new_vertices
            decimated_faces = new_faces

            # Update quadric errors for affected vertices
            quadric_errors = self._update_quadric_errors(
                decimated_vertices, decimated_faces, quadric_errors, min_error_idx
            )

            # Update normal cones
            normal_cones = self._update_normal_cones(
                decimated_vertices, decimated_faces, normal_cones
            )

            iteration += 1

        # Calculate quality preserved
        original_area = np.sum(self._compute_face_areas(vertices, faces))
        decimated_area = np.sum(self._compute_face_areas(decimated_vertices, decimated_faces))
        quality = min(1.0, decimated_area / (original_area + 1e-10))

        return decimated_vertices, decimated_faces, quality

    def _compute_quadric_errors(self, vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
        """Compute quadric error for each face (simplified metric)"""
        errors = np.ones(len(faces)) * 0.1

        if len(faces) == 0:
            return errors

        areas = self._compute_face_areas(vertices, faces)

        for i, face in enumerate(faces):
            if len(face) >= 3:
                # Quadric error based on face curvature and area
                v0, v1, v2 = vertices[face[0]], vertices[face[1]], vertices[face[2]]
                e0 = v1 - v0
                e1 = v2 - v1
                curvature = np.linalg.norm(np.cross(e0, e1))
                errors[i] = curvature * areas[i] if i < len(areas) else 0.1

        return errors

    def _compute_face_areas(self, vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
        """Compute areas of all faces"""
        if len(faces) == 0:
            return np.array([])

        areas = []
        for face in faces:
            if len(face) >= 3:
                v0, v1, v2 = vertices[face[0]], vertices[face[1]], vertices[face[2]]
                cross = np.cross(v1 - v0, v2 - v0)
                areas.append(0.5 * np.linalg.norm(cross))
            else:
                areas.append(0.0)

        return np.array(areas)

    def _compute_normal_cones(self, vertices: np.ndarray, faces: np.ndarray) -> Dict[int, Tuple[np.ndarray, float]]:
        """Compute normal cone for each vertex (normal + aperture angle)"""
        cones = {}

        for i, face in enumerate(faces):
            if len(face) >= 3:
                v0, v1, v2 = vertices[face[0]], vertices[face[1]], vertices[face[2]]
                normal = np.cross(v1 - v0, v2 - v0)
                norm = np.linalg.norm(normal)
                if norm > 1e-10:
                    normal = normal / norm

                    # For each vertex in face, store normal cone
                    for vid in face:
                        if vid not in cones:
                            cones[vid] = (normal, 0.0)
                        else:
                            existing_normal, existing_aperture = cones[vid]
                            angle = np.arccos(np.clip(np.dot(existing_normal, normal), -1, 1))
                            cones[vid] = (existing_normal, max(existing_aperture, angle / 2))

        return cones

    def _check_normal_cone_collapse(
        self, vertices: np.ndarray, faces: np.ndarray,
        face_idx: int, normal_cones: Dict[int, Tuple[np.ndarray, float]],
        max_angle_deg: float
    ) -> bool:
        """Check if edge collapse would violate normal cone constraints"""
        if face_idx >= len(faces) or len(faces[face_idx]) < 3:
            return False

        max_angle_rad = np.radians(max_angle_deg)

        # Get vertices of the face being collapsed
        v0, v1, v2 = faces[face_idx][:3]

        # Check normal cone compatibility for edge between v0 and v1
        for vid in [v0, v1]:
            if vid in normal_cones:
                normal, aperture = normal_cones[vid]
                if aperture > max_angle_rad:
                    return False

        return True

    def _collapse_edge(
        self, vertices: np.ndarray, faces: np.ndarray,
        face_idx: int, quadric_errors: np.ndarray
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], float]:
        """Collapse an edge (simplified: merge two vertices)"""
        if face_idx >= len(faces) or len(faces[face_idx]) < 3:
            return None, None, 0.0

        face = faces[face_idx]
        v0, v1, v2 = face[0], face[1], face[2]

        # Merge v0 and v1 (simplified: use midpoint)
        midpoint = (vertices[v0] + vertices[v1]) / 2

        # Create new vertices array with merged vertex
        new_vertices = np.delete(vertices, v1, axis=0)
        new_vertices[v0] = midpoint

        # Remap vertex indices
        remap = np.arange(len(vertices))
        remap[v1:] -= 1
        remap[v0] = v0

        # Update faces
        new_faces = []
        for i, f in enumerate(faces):
            if i == face_idx:
                continue

            new_face = [remap.get(idx, idx) for idx in f]
            # Remove degenerate faces
            if len(set(new_face)) >= 3:
                new_faces.append(new_face)

        new_faces = np.array(new_faces) if new_faces else np.array([]).reshape(0, 3)

        error = quadric_errors[face_idx] if face_idx < len(quadric_errors) else 0.0

        return new_vertices, new_faces, error

    def _update_quadric_errors(
        self, vertices: np.ndarray, faces: np.ndarray,
        quadric_errors: np.ndarray, collapsed_idx: int
    ) -> np.ndarray:
        """Update quadric errors after edge collapse"""
        # Simplified: just recompute for affected region
        if collapsed_idx < len(quadric_errors):
            quadric_errors = np.delete(quadric_errors, collapsed_idx)

        # Recompute errors for remaining faces (simplified)
        new_errors = self._compute_quadric_errors(vertices, faces)
        return new_errors

    def _update_normal_cones(
        self, vertices: np.ndarray, faces: np.ndarray,
        normal_cones: Dict[int, Tuple[np.ndarray, float]]
    ) -> Dict[int, Tuple[np.ndarray, float]]:
        """Update normal cones after edge collapse"""
        return self._compute_normal_cones(vertices, faces)

    def _vertex_cluster_consolidate(
        self, vertices: np.ndarray, faces: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Vertex cluster-based simplification for non-manifold detection.
        Identifies and merges vertices that are too close together.
        """
        if len(vertices) < 2:
            return vertices, faces, 1.0

        tolerance = self.budget.vertex_cluster_tolerance

        # Find vertex clusters
        used = np.zeros(len(vertices), dtype=bool)
        cluster_representatives = []
        cluster_map = np.arange(len(vertices))

        for i in range(len(vertices)):
            if used[i]:
                continue

            # Find all vertices close to vertex i
            cluster = [i]
            used[i] = True

            for j in range(i + 1, len(vertices)):
                if not used[j]:
                    dist = np.linalg.norm(vertices[i] - vertices[j])
                    if dist < tolerance:
                        cluster.append(j)
                        used[j] = True

            # Use centroid as representative
            if len(cluster) > 1:
                centroid = np.mean(vertices[cluster], axis=0)
                cluster_representatives.append((i, centroid, cluster))

        # Apply consolidation
        if not cluster_representatives:
            return vertices, faces, 1.0

        new_vertices = vertices.copy()
        new_faces = faces.copy()

        # Merge clustered vertices
        for rep_idx, centroid, cluster in cluster_representatives:
            new_vertices[rep_idx] = centroid
            for old_idx in cluster[1:]:
                # Remap all faces using old_idx to rep_idx
                mask = new_faces == old_idx
                new_faces[mask] = rep_idx

        # Remove duplicate vertices and remap faces
        unique_vertices, inverse_map = np.unique(
            new_vertices, axis=0, return_inverse=True
        )

        # Remap face indices
        remapped_faces = inverse_map[new_faces]

        # Remove degenerate faces
        valid_faces = []
        for f in remapped_faces:
            unique_verts = np.unique(f)
            if len(unique_verts) >= 3:
                valid_faces.append([unique_verts[0], unique_verts[1], unique_verts[2]])

        new_faces = np.array(valid_faces) if valid_faces else np.array([]).reshape(0, 3)

        # Calculate quality preservation
        original_area = np.sum(self._compute_face_areas(vertices, faces))
        consolidated_area = np.sum(self._compute_face_areas(unique_vertices, new_faces))
        quality = min(1.0, consolidated_area / (original_area + 1e-10))

        return unique_vertices, new_faces, quality

    def preemptive_simplify(
        self, mesh: Tuple[np.ndarray, np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray, float, List[str]]:
        """
        Pre-emptive simplification for suspected topology bombs.
        Analyzes risk and applies targeted simplification before full processing.
        """
        vertices, faces = mesh
        prediction = self.predict_complexity(vertices, faces)

        if not prediction['is_suspicious']:
            return vertices, faces, 1.0, []

        applied_fixes = []

        # Apply progressive decimation if topology bomb risk is high
        if prediction['topology_bomb_risk'] > 0.5:
            target_faces = int(len(faces) * 0.5)  # Reduce by 50%
            target_faces = max(target_faces, self.budget.max_faces)

            vertices, faces, quality = self.progressive_decimate(
                (vertices, faces), target_faces, self.budget.quality_threshold
            )
            applied_fixes.append("progressive_decimation")

        # Apply vertex cluster consolidation if non-manifold risk is high
        if prediction['non_manifold_risk'] > 0.5:
            vertices, faces, quality = self._vertex_cluster_consolidate(vertices, faces)
            applied_fixes.append("vertex_cluster_consolidation")

        # Apply aspect ratio simplification
        vertices, faces, quality = self._simplify_aspect_ratios(vertices, faces)
        if quality < 1.0:
            applied_fixes.append("aspect_ratio_simplification")

        return vertices, faces, prediction['topology_bomb_risk'], applied_fixes

    def _simplify_aspect_ratios(
        self, vertices: np.ndarray, faces: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Simplify faces with extreme aspect ratios"""
        analyzer = GeometryComplexityAnalyzer(self.budget)
        aspect_ratios = analyzer._calculate_aspect_ratios(vertices, faces)

        if len(aspect_ratios) == 0:
            return vertices, faces, 1.0

        # Remove faces with extreme aspect ratios
        valid_mask = aspect_ratios < self.budget.max_aspect_ratio

        if len(valid_mask) != len(faces):
            return vertices, faces, 1.0

        if np.sum(valid_mask) == 0:
            return vertices, faces, 0.0

        valid_indices = np.where(valid_mask)[0]
        simplified_faces = faces[valid_indices]

        # Remove unused vertices
        if len(simplified_faces) > 0:
            used_vertices = np.unique(simplified_faces.flatten())
            vertex_map = np.zeros(len(vertices), dtype=int)
            vertex_map[used_vertices] = np.arange(len(used_vertices))

            simplified_vertices = vertices[used_vertices]
            simplified_faces = vertex_map[simplified_faces]

            # Calculate quality
            original_area = np.sum(self._compute_face_areas(vertices, faces))
            simplified_area = np.sum(self._compute_face_areas(simplified_vertices, simplified_faces))
            quality = min(1.0, simplified_area / (original_area + 1e-10))

            return simplified_vertices, simplified_faces, quality

        return vertices, faces, 1.0

    def detect_non_manifold(
        self, vertices: np.ndarray, faces: np.ndarray
    ) -> Dict[str, Any]:
        """
        Detect non-manifold structures in mesh.
        Identifies T-junctions, self-intersections, and invalid vertex connectivity.
        """
        issues = []
        issue_locations = []

        # Check for T-junctions (vertices on edges)
        t_junctions = self._detect_t_junctions(vertices, faces)
        if t_junctions > 0:
            issues.append("t_junctions")
            issue_locations.append(('vertex', t_junctions))

        # Check for non-manifold edges (edges shared by more than 2 faces)
        non_manifold_edges = self._detect_non_manifold_edges(faces)
        if non_manifold_edges > 0:
            issues.append("non_manifold_edges")
            issue_locations.append(('edge', non_manifold_edges))

        # Check for isolated vertices (not in any face)
        isolated = self._detect_isolated_vertices(vertices, faces)
        if isolated > 0:
            issues.append("isolated_vertices")
            issue_locations.append(('vertex', isolated))

        # Check for degenerate faces (zero area)
        degenerate = self._detect_degenerate_faces(vertices, faces)
        if degenerate > 0:
            issues.append("degenerate_faces")
            issue_locations.append(('face', degenerate))

        severity = len(issues) / 4.0  # Normalize by total check types

        return {
            'has_non_manifold': len(issues) > 0,
            'issues': issues,
            'issue_locations': issue_locations,
            'severity': severity,
            'is_fixable': severity < 0.5
        }

    def _detect_t_junctions(self, vertices: np.ndarray, faces: np.ndarray) -> int:
        """Detect T-junctions (vertex lying on edge but not at endpoint)"""
        if len(faces) < 2:
            return 0

        tolerance = self.budget.vertex_cluster_tolerance
        t_junction_count = 0

        # Build edge list
        edges = []
        for face in faces:
            for i in range(len(face)):
                e = tuple(sorted([face[i], face[(i + 1) % len(face)]]))
                edges.append(e)

        # For each vertex, check if it lies on any edge it doesn't belong to
        for v_idx, vertex in enumerate(vertices):
            for e in edges:
                if v_idx in e:
                    continue

                # Check if vertex is on this edge
                p1, p2 = vertices[e[0]], vertices[e[1]]
                edge_vec = p2 - p1
                edge_len = np.linalg.norm(edge_vec)

                if edge_len < 1e-10:
                    continue

                # Project vertex onto edge line
                t = np.dot(vertex - p1, edge_vec) / (edge_len ** 2)
                if 0 < t < 1:  # Between endpoints
                    closest = p1 + t * edge_vec
                    dist = np.linalg.norm(vertex - closest)
                    if dist < tolerance:
                        t_junction_count += 1

        return t_junction_count

    def _detect_non_manifold_edges(self, faces: np.ndarray) -> int:
        """Detect edges shared by more than 2 faces"""
        edge_counts = {}

        for face in faces:
            for i in range(len(face)):
                e = tuple(sorted([face[i], face[(i + 1) % len(face)]]))
                edge_counts[e] = edge_counts.get(e, 0) + 1

        # Count edges shared by more than 2 faces
        non_manifold_count = sum(1 for count in edge_counts.values() if count > 2)

        return non_manifold_count

    def _detect_isolated_vertices(self, vertices: np.ndarray, faces: np.ndarray) -> int:
        """Detect vertices not used in any face"""
        if len(faces) == 0:
            return len(vertices)

        used_vertices = set()
        for face in faces:
            used_vertices.update(face)

        isolated = sum(1 for i in range(len(vertices)) if i not in used_vertices)

        return isolated

    def _detect_degenerate_faces(self, vertices: np.ndarray, faces: np.ndarray) -> int:
        """Detect faces with zero or near-zero area"""
        degenerate_count = 0

        for face in faces:
            if len(face) < 3:
                degenerate_count += 1
                continue

            v0, v1, v2 = vertices[face[0]], vertices[face[1]], vertices[face[2]]
            cross = np.cross(v1 - v0, v2 - v0)
            area = 0.5 * np.linalg.norm(cross)

            if area < 1e-12:
                degenerate_count += 1

        return degenerate_count


class TimeoutController:
    """Enforces time limits on operations"""

    def __init__(self, timeout_seconds: float):
        self.timeout_seconds = timeout_seconds
        self.timer = None

    def _timeout_handler(self, signum, frame):
        raise TimeoutError(f"Operation exceeded {self.timeout_seconds}s timeout")

    def __enter__(self):
        signal.signal(signal.SIGALRM, self._timeout_handler)
        signal.alarm(int(self.timeout_seconds))
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        signal.alarm(0)  # Disable alarm
        return False


class MemoryMonitor:
    """Monitors and limits memory usage"""

    def __init__(self, max_memory_mb: int):
        self.max_memory_mb = max_memory_mb
        self.process = psutil.Process()
        self.initial_memory = self._get_memory_mb()
        self.peak_memory = self.initial_memory

    def _get_memory_mb(self) -> float:
        """Get current memory usage in MB"""
        return self.process.memory_info().rss / (1024 * 1024)

    def check_memory(self):
        """Check if memory limit exceeded"""
        current_memory = self._get_memory_mb()
        self.peak_memory = max(self.peak_memory, current_memory)

        if current_memory > self.max_memory_mb:
            raise MemoryExceededError(
                f"Memory limit exceeded: {current_memory:.1f}MB > {self.max_memory_mb}MB"
            )

    def get_peak_memory(self) -> float:
        """Get peak memory usage during operation"""
        return self.peak_memory


class ProgressiveDecimator:
    """Progressively reduces mesh complexity to fit budget"""

    def __init__(self, budget: ComplexityBudget):
        self.budget = budget

    def decimate_mesh(self, vertices: np.ndarray, faces: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Progressively decimate mesh to fit complexity budget"""
        num_faces = len(faces)

        if num_faces <= self.budget.max_faces:
            return vertices, faces  # No decimation needed

        # Calculate decimation factor
        target_faces = min(self.budget.max_faces, int(num_faces * 0.8))
        decimation_factor = target_faces / num_faces

        # Simple random decimation (replace with proper edge collapse in production)
        np.random.seed(42)  # Deterministic
        keep_indices = np.random.choice(num_faces, target_faces, replace=False)
        decimated_faces = faces[keep_indices]

        # Remove unused vertices
        used_vertices = np.unique(decimated_faces.flatten())
        vertex_map = np.zeros(len(vertices), dtype=int)
        vertex_map[used_vertices] = np.arange(len(used_vertices))

        decimated_vertices = vertices[used_vertices]
        decimated_faces = vertex_map[decimated_faces]

        return decimated_vertices, decimated_faces

    def simplify_aspects(self, vertices: np.ndarray, faces: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Simplify faces with extreme aspect ratios"""
        analyzer = GeometryComplexityAnalyzer(self.budget)
        aspect_ratios = analyzer._calculate_aspect_ratios(vertices, faces)

        if len(aspect_ratios) == 0:
            return vertices, faces

        # Remove faces with extreme aspect ratios
        valid_mask = aspect_ratios < self.budget.max_aspect_ratio

        # Ensure mask matches faces array length
        if len(valid_mask) != len(faces):
            # If lengths don't match, be conservative and keep all faces
            return vertices, faces

        if np.sum(valid_mask) == 0:  # No valid faces
            return vertices, faces

        valid_indices = np.where(valid_mask)[0]
        simplified_faces = faces[valid_indices]

        # Remove unused vertices
        if len(simplified_faces) > 0:
            used_vertices = np.unique(simplified_faces.flatten())
            vertex_map = np.zeros(len(vertices), dtype=int)
            vertex_map[used_vertices] = np.arange(len(used_vertices))

            simplified_vertices = vertices[used_vertices]
            simplified_faces = vertex_map[simplified_faces]

            return simplified_vertices, simplified_faces

        return vertices, faces


class RecursionDepthMonitor:
    """Monitors and limits recursion depth"""

    def __init__(self, max_depth: int):
        self.max_depth = max_depth
        self.current_depth = 0

    def __enter__(self):
        self.current_depth += 1
        if self.current_depth > self.max_depth:
            raise ResourceExceededError(
                f"Maximum recursion depth exceeded: {self.current_depth} > {self.max_depth}",
                AttackPattern.INFINITE_REFINEMENT
            )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.current_depth -= 1
        return False


class ComplexityScreener:
    """Screens input complexity before expensive operations"""

    def __init__(self, budget: ComplexityBudget):
        self.budget = budget
        self.analyzer = GeometryComplexityAnalyzer(budget)
        self.decimator = ProgressiveDecimator(budget)
        self.intelligent_simplifier = IntelligentSimplifier(budget)

    def screen_and_preprocess(
        self, vertices: np.ndarray, faces: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, OperationResult]:
        """Screen input and preprocess if needed"""
        start_time = time.time()

        try:
            # Analyze complexity
            analysis = self.analyzer.analyze_mesh(vertices, faces)

            # Check if attacks detected
            if analysis['attacks_detected']:
                print(f"  Attack detected: {[a.value for a in analysis['attacks_detected']]}")

                # Try to decimate and fix
                vertices, faces = self.decimator.decimate_mesh(vertices, faces)
                vertices, faces = self.decimator.simplify_aspects(vertices, faces)

                # Re-analyze
                analysis = self.analyzer.analyze_mesh(vertices, faces)

                # If still over budget, reject
                if analysis['complexity_score'] > 1.0:
                    return vertices, faces, OperationResult(
                        success=False,
                        attack_pattern=analysis['attacks_detected'][0],
                        complexity_score=analysis['complexity_score'],
                        rejection_reason="Complexity exceeds budget even after decimation"
                    )

            # Check for non-manifold issues using intelligent simplifier
            non_manifold_check = self.intelligent_simplifier.detect_non_manifold(vertices, faces)
            if non_manifold_check['has_non_manifold'] and non_manifold_check['severity'] > 0.3:
                print(f"  Non-manifold detected: {non_manifold_check['issues']}")

                # Attempt to fix non-manifold issues
                vertices, faces, quality = self.intelligent_simplifier._vertex_cluster_consolidate(
                    vertices, faces
                )

                # Re-check
                non_manifold_check = self.intelligent_simplifier.detect_non_manifold(vertices, faces)
                if non_manifold_check['has_non_manifold'] and non_manifold_check['severity'] > 0.5:
                    return vertices, faces, OperationResult(
                        success=False,
                        attack_pattern=AttackPattern.NON_MANIFOLD,
                        complexity_score=analysis['complexity_score'],
                        rejection_reason=f"Non-manifold geometry: {non_manifold_check['issues']}"
                    )

            execution_time = time.time() - start_time

            return vertices, faces, OperationResult(
                success=True,
                complexity_score=analysis['complexity_score'],
                execution_time=execution_time
            )

        except Exception as e:
            execution_time = time.time() - start_time
            return vertices, faces, OperationResult(
                success=False,
                rejection_reason=str(e),
                execution_time=execution_time
            )


class RobustnessWrapper:
    """Main wrapper for robust geometry operations"""

    def __init__(self, budget: Optional[ComplexityBudget] = None):
        self.budget = budget or ComplexityBudget()
        self.screener = ComplexityScreener(self.budget)
        self.recursion_monitor = RecursionDepthMonitor(self.budget.max_recursion_depth)
        self.intelligent_simplifier = IntelligentSimplifier(self.budget)

    def safe_operation(
        self,
        operation: Callable,
        vertices: np.ndarray,
        faces: np.ndarray,
        *args,
        **kwargs
    ) -> OperationResult:
        """Execute operation with full robustness bounds"""
        start_time = time.time()
        memory_monitor = MemoryMonitor(self.budget.max_memory_mb)

        try:
            # Phase 0: Pre-emptive simplification for suspected topology bombs
            vertices, faces, risk, applied_fixes = self.intelligent_simplifier.preemptive_simplify(
                (vertices, faces)
            )
            if applied_fixes:
                print(f"  Pre-emptive simplification applied: {applied_fixes}")

            # Phase 1: Screen and preprocess
            vertices, faces, screen_result = self.screener.screen_and_preprocess(vertices, faces)
            if not screen_result.success:
                return screen_result

            # Phase 2: Execute with timeout
            with TimeoutController(self.budget.max_time_seconds):
                # Phase 3: Execute with memory monitoring
                result = operation(vertices, faces, *args, **kwargs)
                memory_monitor.check_memory()

            execution_time = time.time() - start_time

            return OperationResult(
                success=True,
                result=result,
                complexity_score=screen_result.complexity_score,
                execution_time=execution_time,
                memory_peak_mb=memory_monitor.get_peak_memory(),
                simplified=len(applied_fixes) > 0
            )

        except TimeoutError as e:
            return OperationResult(
                success=False,
                attack_pattern=AttackPattern.TOPOLOGY_BOMB,
                execution_time=time.time() - start_time,
                rejection_reason=f"Timeout: {str(e)}"
            )

        except MemoryExceededError as e:
            return OperationResult(
                success=False,
                attack_pattern=AttackPattern.INFINITE_REFINEMENT,
                execution_time=time.time() - start_time,
                memory_peak_mb=memory_monitor.get_peak_memory(),
                rejection_reason=f"Memory: {str(e)}"
            )

        except ResourceExceededError as e:
            return OperationResult(
                success=False,
                attack_pattern=e.attack_pattern,
                execution_time=time.time() - start_time,
                memory_peak_mb=memory_monitor.get_peak_memory(),
                rejection_reason=e.reason
            )

        except Exception as e:
            return OperationResult(
                success=False,
                execution_time=time.time() - start_time,
                memory_peak_mb=memory_monitor.get_peak_memory(),
                rejection_reason=f"Unexpected error: {str(e)}"
            )


class AttackPatternDetector:
    """Detects specific attack patterns in geometry data"""

    @staticmethod
    def detect_topology_bomb(vertices: np.ndarray, faces: np.ndarray) -> bool:
        """Detect topology bomb (excessive faces)"""
        num_faces = len(faces)
        num_vertices = len(vertices)

        # Suspicious if faces >> vertices typical ratio
        if num_faces > 50000:
            return True

        # Check Euler characteristic violations
        euler_characteristic = num_vertices - num_faces + (num_faces * 3 // 2)
        if abs(euler_characteristic) > num_faces * 0.5:
            return True

        return False

    @staticmethod
    def detect_infinite_refinement(vertices: np.ndarray, faces: np.ndarray) -> bool:
        """Detect infinite refinement loop (spiral features)"""
        if len(faces) == 0:
            return False

        # Check for many tiny faces
        areas = GeometryComplexityAnalyzer(ComplexityBudget())._calculate_face_areas(vertices, faces)
        if len(areas) == 0:
            return False

        median_area = np.median(areas)

        if median_area < 1e-8:  # Extremely small faces
            return True

        # Check for degenerate faces (zero area)
        zero_area_ratio = np.sum(areas < 1e-12) / len(areas)
        if zero_area_ratio > 0.1:  # More than 10% degenerate
            return True

        return False

    @staticmethod
    def detect_combined_attack(vertices: np.ndarray, faces: np.ndarray) -> bool:
        """Detect combined vector attack"""
        attacks = 0
        attacks += AttackPatternDetector.detect_topology_bomb(vertices, faces)
        attacks += AttackPatternDetector.detect_infinite_refinement(vertices, faces)

        # Check for normal inconsistencies
        if len(faces) > 0:
            normals = AttackPatternDetector._calculate_normals(vertices, faces)
            if len(normals) > 0:
                normal_variance = np.std(normals, axis=0).sum()
                if normal_variance > 2.0:  # High inconsistency
                    attacks += 1

        return attacks >= 2

    @staticmethod
    def _calculate_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
        """Calculate face normals"""
        v0 = vertices[faces[:, 0]]
        v1 = vertices[faces[:, 1]]
        v2 = vertices[faces[:, 2]]

        normals = np.cross(v1 - v0, v2 - v0)
        norms = np.linalg.norm(normals, axis=1, keepdims=True)

        # Avoid division by zero
        valid = norms.flatten() > 1e-10
        normalized_normals = np.zeros_like(normals)
        normalized_normals[valid] = normals[valid] / norms[valid]

        return normalized_normals


class DefectDependencyNode:
    """Defect dependency graph node for tracking defect relationships"""

    def __init__(self, defect_type: str, severity: float, affected_geometry: List[int]):
        self.defect_type = defect_type
        self.severity = severity
        self.affected_geometry = affected_geometry
        self.dependencies = []  # Must be fixed before this defect
        self.dependents = []   # Defects that depend on this one
        self.fixed = False

    def add_dependency(self, node: 'DefectDependencyNode'):
        """Add a defect that must be fixed before this one"""
        if node not in self.dependencies:
            self.dependencies.append(node)
            if self not in node.dependents:
                node.dependents.append(self)

    def remove_dependency(self, node: 'DefectDependencyNode'):
        """Remove a dependency relationship"""
        if node in self.dependencies:
            self.dependencies.remove(node)
        if self in node.dependents:
            node.dependents.remove(self)

    def __repr__(self) -> str:
        return f"DefectNode({self.defect_type}, severity={self.severity:.2f}, deps={len(self.dependencies)}, dependents={len(self.dependents)})"


class CombinedAttackHealer:
    """
    Handles combined attacks (multiple defect types coexisting).

    Uses a defect dependency graph to determine the optimal fix order,
    with checkpoint/rollback mechanisms to prevent cascade failures.
    """

    def __init__(self, tolerance: float = 1e-6):
        self.tolerance = tolerance
        self.checkpoints = []
        self.fix_history = []

    def build_defect_graph(
        self,
        geometry: Tuple[np.ndarray, np.ndarray],
        all_defects: List[Dict[str, Any]]
    ) -> List[DefectDependencyNode]:
        """
        Build defect dependency graph and return topologically sorted fix order.

        Args:
            geometry: Tuple of (vertices, faces)
            all_defects: List of defect dictionaries with keys:
                - type: str (e.g., 'topology_bomb', 'infinite_refinement', 'non_manifold')
                - severity: float (0.0 to 1.0)
                - affected_geometry: List[int] (indices of affected vertices/faces)
                - fix_priority: int (lower = higher priority)

        Returns:
            List of DefectDependencyNode sorted in optimal fix order
        """
        vertices, faces = geometry
        nodes = []

        # Create nodes for all defects
        for defect in all_defects:
            node = DefectDependencyNode(
                defect_type=defect.get('type', 'unknown'),
                severity=defect.get('severity', 0.5),
                affected_geometry=defect.get('affected_geometry', [])
            )
            nodes.append(node)

        # Analyze dependencies between defects
        for i, node_a in enumerate(nodes):
            for j, node_b in enumerate(nodes):
                if i == j:
                    continue

                # Check if fixing node_a might affect node_b
                if self._defects_interact(node_a, node_b, vertices, faces):
                    # If they interact, determine dependency direction based on severity/priority
                    if node_a.severity < node_b.severity:
                        node_b.add_dependency(node_a)
                    elif node_a.severity > node_b.severity:
                        node_a.add_dependency(node_b)
                    else:
                        # Same severity - use type-based ordering
                        if self._type_priority(node_a.defect_type) < self._type_priority(node_b.defect_type):
                            node_b.add_dependency(node_a)
                        else:
                            node_a.add_dependency(node_b)

        # Topological sort (Kahn's algorithm)
        sorted_nodes = self._topological_sort(nodes)

        return sorted_nodes

    def _defects_interact(
        self,
        node_a: DefectDependencyNode,
        node_b: DefectDependencyNode,
        vertices: np.ndarray,
        faces: np.ndarray
    ) -> bool:
        """Check if two defects interact (share geometry or have spatial overlap)"""
        # Check for shared geometry
        shared_geometry = set(node_a.affected_geometry) & set(node_b.affected_geometry)
        if shared_geometry:
            return True

        # Check for spatial proximity (defects near each other may interact)
        if self._geometries_nearby(node_a, node_b, vertices, faces):
            return True

        # Check for topological interaction (face/vertex adjacency)
        if self._topologically_connected(node_a, node_b, faces):
            return True

        return False

    def _geometries_nearby(
        self,
        node_a: DefectDependencyNode,
        node_b: DefectDependencyNode,
        vertices: np.ndarray,
        faces: np.ndarray
    ) -> bool:
        """Check if defect geometries are spatially close"""
        if not node_a.affected_geometry or not node_b.affected_geometry:
            return False

        # Calculate bounding box centers
        try:
            geom_a_indices = [i for i in node_a.affected_geometry if i < len(vertices)]
            geom_b_indices = [i for i in node_b.affected_geometry if i < len(vertices)]

            if not geom_a_indices or not geom_b_indices:
                return False

            center_a = np.mean(vertices[geom_a_indices], axis=0)
            center_b = np.mean(vertices[geom_b_indices], axis=0)

            distance = np.linalg.norm(center_a - center_b)
            return distance < self.tolerance * 1000
        except (IndexError, ValueError):
            return False

    def _topologically_connected(
        self,
        node_a: DefectDependencyNode,
        node_b: DefectDependencyNode,
        faces: np.ndarray
    ) -> bool:
        """Check if defects are connected through face topology"""
        if not node_a.affected_geometry or not node_b.affected_geometry:
            return False

        # Build adjacency sets
        faces_a = set()
        faces_b = set()

        for idx, face in enumerate(faces):
            if idx in node_a.affected_geometry:
                faces_a.update(face)
            if idx in node_b.affected_geometry:
                faces_b.update(face)

        # Check for shared vertices between faces
        shared_verts = faces_a & faces_b
        return len(shared_verts) > 0

    def _type_priority(self, defect_type: str) -> int:
        """Get priority rank for defect type (lower = higher priority)"""
        priority_map = {
            'degenerate_face': 1,
            'non_manifold': 2,
            'self_intersection': 3,
            'normal_flip': 4,
            'topology_bomb': 5,
            'infinite_refinement': 6,
            'micro_face': 7,
            'unknown': 8
        }
        return priority_map.get(defect_type, 8)

    def _topological_sort(self, nodes: List[DefectDependencyNode]) -> List[DefectDependencyNode]:
        """Perform topological sort on defect dependency graph"""
        # Kahn's algorithm
        in_degree = {node: len(node.dependencies) for node in nodes}
        queue = [node for node in nodes if in_degree[node] == 0]
        sorted_nodes = []

        while queue:
            # Sort by severity (highest first) to fix most critical defects
            queue.sort(key=lambda n: -n.severity)
            current = queue.pop(0)
            sorted_nodes.append(current)

            for dependent in current.dependents:
                in_degree[dependent] -= 1
                if in_degree[dependent] == 0:
                    queue.append(dependent)

        # Handle cycles (shouldn't happen in well-formed graphs)
        if len(sorted_nodes) < len(nodes):
            remaining = [n for n in nodes if n not in sorted_nodes]
            sorted_nodes.extend(remaining)

        return sorted_nodes

    def _save_checkpoint(
        self,
        geometry: Tuple[np.ndarray, np.ndarray],
        fix_description: str
    ) -> int:
        """Save a checkpoint before applying a fix"""
        vertices, faces = geometry
        checkpoint = {
            'id': len(self.checkpoints),
            'vertices': vertices.copy(),
            'faces': faces.copy(),
            'fix_description': fix_description,
            'timestamp': time.time()
        }
        self.checkpoints.append(checkpoint)
        return checkpoint['id']

    def heal_with_rollback(
        self,
        geometry: Tuple[np.ndarray, np.ndarray],
        defects: List[Dict[str, Any]],
        fix_functions: Dict[str, Callable]
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """
        Heal defects with rollback mechanism.

        Args:
            geometry: Tuple of (vertices, faces)
            defects: List of defect dictionaries
            fix_functions: Dict mapping defect types to fix functions

        Returns:
            Tuple of (fixed_vertices, fixed_faces, result_dict)
        """
        vertices, faces = geometry
        original_geometry = (vertices.copy(), faces.copy())

        # Build dependency graph
        sorted_defects = self.build_defect_graph(geometry, defects)

        # Track which defects were successfully fixed
        fixed_defects = []
        failed_defects = []
        self.fix_history = []

        # Attempt to fix each defect in topological order
        for node in sorted_defects:
            defect_type = node.defect_type

            # Save checkpoint before attempting fix
            checkpoint_id = self._save_checkpoint(
                (vertices, faces),
                f"Before fixing {defect_type} (severity={node.severity:.2f})"
            )

            # Try to find a fix function for this defect type
            if defect_type in fix_functions:
                fix_func = fix_functions[defect_type]

                try:
                    # Attempt the fix
                    new_vertices, new_faces = fix_func(vertices, faces, node.affected_geometry)

                    # Validate the fix didn't make things worse
                    if self._validate_fix(new_vertices, new_faces, node, vertices, faces):
                        vertices, faces = new_vertices, new_faces
                        node.fixed = True
                        fixed_defects.append(defect_type)
                        self.fix_history.append({
                            'defect_type': defect_type,
                            'checkpoint_id': checkpoint_id,
                            'success': True
                        })
                    else:
                        # Fix made things worse - rollback
                        vertices, faces = self._rollback_to_checkpoint(checkpoint_id)
                        failed_defects.append({
                            'type': defect_type,
                            'reason': 'fix_validation_failed'
                        })
                        self.fix_history.append({
                            'defect_type': defect_type,
                            'checkpoint_id': checkpoint_id,
                            'success': False,
                            'rolled_back': True
                        })

                except Exception as e:
                    # Fix function raised exception - rollback
                    vertices, faces = self._rollback_to_checkpoint(checkpoint_id)
                    failed_defects.append({
                        'type': defect_type,
                        'reason': f'exception: {str(e)}'
                    })
                    self.fix_history.append({
                        'defect_type': defect_type,
                        'checkpoint_id': checkpoint_id,
                        'success': False,
                        'rolled_back': True
                    })
            else:
                # No fix function available for this defect type
                failed_defects.append({
                    'type': defect_type,
                    'reason': 'no_fix_function'
                })

        # Check if we need overall remeshing
        if len(failed_defects) > 0:
            failure_ratio = len(failed_defects) / len(sorted_defects)
            if failure_ratio > 0.5:
                # Too many failures - suggest overall remeshing
                return self._suggest_remeshing(
                    original_geometry,
                    fixed_defects,
                    failed_defects
                )

        return vertices, faces, {
            'success': len(failed_defects) == 0,
            'fixed_defects': fixed_defects,
            'failed_defects': failed_defects,
            'fix_history': self.fix_history,
            'requires_remeshing': len(failed_defects) > 0
        }

    def _validate_fix(
        self,
        new_vertices: np.ndarray,
        new_faces: np.ndarray,
        fixed_node: DefectDependencyNode,
        old_vertices: np.ndarray,
        old_faces: np.ndarray
    ) -> bool:
        """Validate that a fix didn't make things worse"""
        # Check if mesh is still valid
        if len(new_faces) == 0 or len(new_vertices) == 0:
            return False

        # Check if we didn't lose too much geometry
        if len(new_faces) < len(old_faces) * 0.1:
            return False

        # Check if vertices are still valid
        try:
            if np.any(np.isnan(new_vertices)) or np.any(np.isinf(new_vertices)):
                return False
        except (ValueError, TypeError):
            return False

        return True

    def _rollback_to_checkpoint(
        self,
        checkpoint_id: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Rollback to a specific checkpoint"""
        for checkpoint in reversed(self.checkpoints):
            if checkpoint['id'] == checkpoint_id:
                return checkpoint['vertices'].copy(), checkpoint['faces'].copy()

        # If checkpoint not found, return original state
        if self.checkpoints:
            return self.checkpoints[0]['vertices'].copy(), self.checkpoints[0]['faces'].copy()

        raise ValueError(f"Checkpoint {checkpoint_id} not found")

    def _suggest_remeshing(
        self,
        original_geometry: Tuple[np.ndarray, np.ndarray],
        fixed_defects: List[str],
        failed_defects: List[Dict[str, str]]
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """Suggest overall remeshing when individual fixes fail"""
        vertices, faces = original_geometry

        # Count defect types
        defect_type_counts = {}
        for defect in failed_defects:
            defect_type = defect.get('type', 'unknown')
            defect_type_counts[defect_type] = defect_type_counts.get(defect_type, 0) + 1

        suggestion = {
            'requires_remeshing': True,
            'reason': f"{len(failed_defects)} defects could not be fixed individually",
            'defect_distribution': defect_type_counts,
            'fixed_before_remesh': fixed_defects,
            'recommendation': 'Overall remeshing recommended due to cascade failure risk',
            'alternative': 'Consider using robust_remesher with quality_threshold=0.7'
        }

        return vertices, faces, suggestion

    def detect_combined_defects(
        self,
        geometry: Tuple[np.ndarray, np.ndarray]
    ) -> List[Dict[str, Any]]:
        """
        Detect multiple defect types coexisting in geometry.

        Returns:
            List of detected defects with type, severity, and affected geometry
        """
        vertices, faces = geometry
        defects = []

        # Detect topology bomb
        if AttackPatternDetector.detect_topology_bomb(vertices, faces):
            defects.append({
                'type': 'topology_bomb',
                'severity': 0.9,
                'affected_geometry': list(range(len(faces))),
                'fix_priority': 10
            })

        # Detect infinite refinement
        if AttackPatternDetector.detect_infinite_refinement(vertices, faces):
            # Find affected faces (tiny ones)
            analyzer = GeometryComplexityAnalyzer(ComplexityBudget())
            areas = analyzer._calculate_face_areas(vertices, faces)
            if len(areas) > 0:
                median_area = np.median(areas)
                affected_faces = [
                    i for i, area in enumerate(areas)
                    if area < median_area * 0.1
                ]
                defects.append({
                    'type': 'infinite_refinement',
                    'severity': 0.85,
                    'affected_geometry': affected_faces,
                    'fix_priority': 9
                })

        # Detect combined attack
        if AttackPatternDetector.detect_combined_attack(vertices, faces):
            # Mark as combined attack if multiple issues detected
            existing_types = [d['type'] for d in defects]
            if len(existing_types) >= 2:
                # Update severity of existing defects
                for defect in defects:
                    defect['severity'] = min(1.0, defect['severity'] * 1.2)
                    defect['fix_priority'] = 1  # Highest priority

        # Check for non-manifold structures
        simplifier = IntelligentSimplifier(ComplexityBudget())
        nm_result = simplifier.detect_non_manifold(vertices, faces)
        if nm_result['has_non_manifold'] and nm_result['severity'] > 0.3:
            affected = []
            for loc_type, count in nm_result['issue_locations']:
                affected.extend([count])  # Simplified representation
            defects.append({
                'type': 'non_manifold',
                'severity': nm_result['severity'],
                'affected_geometry': affected[:100],  # Limit size
                'fix_priority': 2
            })

        # Check for self-intersection potential
        if len(faces) > 0:
            aspect_ratios = GeometryComplexityAnalyzer(
                ComplexityBudget()
            )._calculate_aspect_ratios(vertices, faces)
            if len(aspect_ratios) > 0 and np.max(aspect_ratios) > 100:
                defects.append({
                    'type': 'self_intersection',
                    'severity': 0.6,
                    'affected_geometry': list(range(min(100, len(faces)))),
                    'fix_priority': 5
                })

        return defects


def example_refinement_operation(vertices: np.ndarray, faces: np.ndarray) -> str:
    """Example operation that could be vulnerable to infinite refinement"""
    # Simulates a refinement that could spiral out of control
    num_iterations = 0
    max_iterations = 100

    while num_iterations < max_iterations:
        # Check minimum element size
        face_areas = GeometryComplexityAnalyzer(ComplexityBudget())._calculate_face_areas(vertices, faces)
        if len(face_areas) > 0 and np.min(face_areas) < 1e-6:
            break  # Stop refinement at minimum size

        # Simulate refinement (in real case, this would add faces)
        num_iterations += 1

    return f"Refinement completed in {num_iterations} iterations"


def example_mesh_processing(vertices: np.ndarray, faces: np.ndarray) -> Dict[str, Any]:
    """Example mesh processing operation"""
    # Simulates expensive mesh processing
    result = {
        'vertices_processed': len(vertices),
        'faces_processed': len(faces),
        'operations_performed': len(faces) * 10  # Simulate multiple operations per face
    }
    return result


def main():
    """Demonstration and testing"""
    print("=== Robustness Bounds System ===\n")

    # Test cases
    budget = ComplexityBudget(
        max_faces=50000,
        max_time_seconds=5.0,
        max_memory_mb=1024
    )

    wrapper = RobustnessWrapper(budget)
    simplifier = IntelligentSimplifier(budget)

    # Test 1: Normal mesh
    print("Test 1: Normal mesh")
    normal_vertices = np.random.rand(1000, 3)
    normal_faces = np.random.randint(0, 1000, (2000, 3))

    result = wrapper.safe_operation(
        example_mesh_processing,
        normal_vertices,
        normal_faces
    )
    print(f"  Result: {'SUCCESS' if result.success else 'FAILED'}")
    print(f"  Complexity: {result.complexity_score:.2f}")
    print(f"  Time: {result.execution_time:.3f}s\n")

    # Test 2: Topology bomb
    print("Test 2: Topology bomb (100k faces)")
    bomb_vertices = np.random.rand(20000, 3)
    bomb_faces = np.random.randint(0, 20000, (100000, 3))

    result = wrapper.safe_operation(
        example_mesh_processing,
        bomb_vertices,
        bomb_faces
    )
    print(f"  Result: {'SUCCESS' if result.success else 'FAILED'}")
    print(f"  Attack: {result.attack_pattern}")
    print(f"  Reason: {result.rejection_reason}\n")

    # Test 3: Infinite refinement
    print("Test 3: Infinite refinement simulation")
    tiny_vertices = np.random.rand(100, 3) * 1e-8  # Very small mesh
    tiny_faces = np.random.randint(0, 100, (1000, 3))

    result = wrapper.safe_operation(
        example_refinement_operation,
        tiny_vertices,
        tiny_faces
    )
    print(f"  Result: {'SUCCESS' if result.success else 'FAILED'}")
    print(f"  Reason: {result.rejection_reason}\n")

    # Test 4: Attack detection
    print("Test 4: Attack pattern detection")
    print(f"  Topology bomb detected: {AttackPatternDetector.detect_topology_bomb(bomb_vertices, bomb_faces)}")
    print(f"  Infinite refinement detected: {AttackPatternDetector.detect_infinite_refinement(tiny_vertices, tiny_faces)}")

    combined_vertices = np.random.rand(30000, 3) * 1e-8
    combined_faces = np.random.randint(0, 30000, (60000, 3))
    print(f"  Combined attack detected: {AttackPatternDetector.detect_combined_attack(combined_vertices, combined_faces)}")

    # Test 5: Intelligent complexity prediction
    print("\nTest 5: Intelligent complexity prediction")
    prediction = simplifier.predict_complexity(combined_vertices, combined_faces)
    print(f"  Suspicious: {prediction['is_suspicious']}")
    print(f"  Topology bomb risk: {prediction['topology_bomb_risk']:.2f}")
    print(f"  Non-manifold risk: {prediction['non_manifold_risk']:.2f}")
    print(f"  Predicted issues: {prediction['predicted_issues']}")

    # Test 6: Non-manifold detection
    print("\nTest 6: Non-manifold detection")
    nm_result = simplifier.detect_non_manifold(combined_vertices, combined_faces)
    print(f"  Has non-manifold: {nm_result['has_non_manifold']}")
    print(f"  Issues: {nm_result['issues']}")
    print(f"  Severity: {nm_result['severity']:.2f}")

    # Test 7: Pre-emptive simplification
    print("\nTest 7: Pre-emptive simplification on high-risk mesh")
    simp_v, simp_f, risk, fixes = simplifier.preemptive_simplify((combined_vertices, combined_faces))
    print(f"  Original faces: {len(combined_faces)}, Simplified faces: {len(simp_f)}")
    print(f"  Remaining risk: {risk:.2f}")
    print(f"  Applied fixes: {fixes}")

    print("\n=== Robustness Bounds System Active ===")


if __name__ == "__main__":
    main()
