#!/usr/bin/env python3
"""
Numerical Precision Adaptive Tolerance Framework
=================================================
Implements curvature-adaptive tolerance for multi-scale gap detection
and near-zero feature handling in aerospace CAD preprocessing.

Target Failures:
- #1: Multi-Scale Gap Detection (0.001mm micro-gaps at saddle curves)
- #6: Near-Zero Face at Fillet (degenerate faces)
- #7: Involute Discretization (gear tooth profile)
- #9: Cooling Hole Boolean (turbine blade intersection)
- #14: Saddle Curve Precision (multi-scale curvature)

Root Cause: Single global tolerance cannot handle gap widths spanning
several orders of magnitude along the same seam.

Solution: Curvature-adaptive tolerance formula with hierarchical sampling.
"""

import numpy as np
from scipy.spatial import cKDTree
from typing import Tuple, List, Dict, Optional
from dataclasses import dataclass


@dataclass
class AdaptiveToleranceConfig:
    """Configuration for adaptive tolerance system"""
    base_tolerance: float = 0.01  # mm, base tolerance
    curvature_scale: float = 0.005  # tolerance per unit curvature
    min_tolerance: float = 1e-6  # mm, absolute minimum
    max_tolerance: float = 0.1  # mm, absolute maximum
    hierarchy_levels: int = 3  # multi-scale sampling levels
    curvature_window: int = 5  # neighbors for curvature estimation


class CurvatureEstimator:
    """Estimate local curvature from mesh or point cloud"""
    
    def __init__(self, vertices: np.ndarray, faces: Optional[np.ndarray] = None):
        self.vertices = vertices
        self.faces = faces
        self.kdtree = cKDTree(vertices)
    
    def estimate_curvature_at_point(self, point_idx: int, config: AdaptiveToleranceConfig) -> float:
        """Estimate curvature using local neighborhood"""
        point = self.vertices[point_idx]
        
        # Query neighbors
        dists, indices = self.kdtree.query(point, k=config.curvature_window + 1)
        neighbors = self.vertices[indices[1:]]  # Exclude self
        
        # Fit local plane using PCA
        centered = neighbors - point
        cov = centered.T @ centered
        eigenvals = np.linalg.eigvalsh(cov)
        
        # Curvature approximation from eigenvalue ratio
        if eigenvals[0] < 1e-12:
            return 0.0
        curvature = eigenvals[1] / eigenvals[0]
        return curvature
    
    def compute_curvature_field(self, config: AdaptiveToleranceConfig) -> np.ndarray:
        """Compute curvature field for all vertices"""
        curvatures = np.zeros(len(self.vertices))
        for i in range(len(self.vertices)):
            curvatures[i] = self.estimate_curvature_at_point(i, config)
        return curvatures


class AdaptiveToleranceCalculator:
    """Compute adaptive tolerance based on local curvature"""
    
    def __init__(self, config: AdaptiveToleranceConfig = None):
        self.config = config or AdaptiveToleranceConfig()
    
    def compute_tolerance(self, curvature: float) -> float:
        """Compute adaptive tolerance for given curvature"""
        # Formula: tol = base_tol * (1 + k * curvature)
        tol = self.config.base_tolerance * (1 + self.config.curvature_scale * curvature)
        
        # Clamp to [min_tolerance, max_tolerance]
        return np.clip(tol, self.config.min_tolerance, self.config.max_tolerance)
    
    def compute_tolerance_field(self, curvatures: np.ndarray) -> np.ndarray:
        """Compute tolerance field from curvature field"""
        tolerances = np.zeros_like(curvatures)
        for i, k in enumerate(curvatures):
            tolerances[i] = self.compute_tolerance(k)
        return tolerances


class MultiScaleGapDetector:
    """Detect gaps at multiple scales using hierarchical sampling"""
    
    def __init__(self, vertices: np.ndarray, edges: np.ndarray, config: AdaptiveToleranceConfig = None):
        self.vertices = vertices
        self.edges = edges
        self.config = config or AdaptiveToleranceConfig()
        
        # Build edge spatial index
        self.edge_tree = self._build_edge_tree()
        
        # Compute curvature and tolerance fields
        self.curvature_estimator = CurvatureEstimator(vertices)
        self.curvatures = self.curvature_estimator.compute_curvature_field(self.config)
        self.tolerances = AdaptiveToleranceCalculator(self.config).compute_tolerance_field(self.curvatures)
    
    def _build_edge_tree(self) -> cKDTree:
        """Build spatial index for edge midpoints"""
        midpoints = (self.vertices[self.edges[:, 0]] + self.vertices[self.edges[:, 1]]) / 2
        return cKDTree(midpoints)
    
    def detect_gaps(self) -> List[Dict]:
        """Detect gaps using multi-scale adaptive tolerance"""
        gaps = []
        
        for level in range(self.config.hierarchy_levels):
            scale_tolerance = self.config.base_tolerance / (2 ** level)
            
            for i, edge in enumerate(self.edges):
                v0, v1 = self.vertices[edge[0]], self.vertices[edge[1]]
                edge_mid = (v0 + v1) / 2
                
                # Find nearby edges
                dists, indices = self.edge_tree.query(edge_mid, k=10)
                nearby_edges = self.edges[indices[1:]]  # Exclude self
                
                for nearby_edge in nearby_edges:
                    if np.array_equal(edge, nearby_edge):
                        continue
                    
                    # Check for gap
                    gap_dist = self._compute_edge_distance(edge, nearby_edge)
                    local_tol = self.tolerances[edge[0]]
                    
                    if gap_dist > local_tol and gap_dist < scale_tolerance * 2:
                        gaps.append({
                            'edge': edge.tolist(),
                            'nearby_edge': nearby_edge.tolist(),
                            'gap_size': gap_dist,
                            'tolerance': local_tol,
                            'scale_level': level,
                            'curvature': self.curvatures[edge[0]]
                        })
        
        return gaps
    
    def _compute_edge_distance(self, edge1: np.ndarray, edge2: np.ndarray) -> float:
        """Compute minimum distance between two edges"""
        p0, p1 = self.vertices[edge1[0]], self.vertices[edge1[1]]
        p2, p3 = self.vertices[edge2[0]], self.vertices[edge2[1]]
        
        # Edge-to-edge distance (simplified)
        # Check all 4 point-segment combinations
        def point_segment_dist(p, a, b):
            ab = b - a
            t = np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0, 1)
            return np.linalg.norm(p - (a + t * ab))
        
        d1 = point_segment_dist(p0, p2, p3)
        d2 = point_segment_dist(p1, p2, p3)
        d3 = point_segment_dist(p2, p0, p1)
        d4 = point_segment_dist(p3, p0, p1)
        
        return min(d1, d2, d3, d4)


class NearZeroFaceFilter:
    """Detect and filter near-zero area faces before boolean operations"""
    
    def __init__(self, vertices: np.ndarray, faces: np.ndarray, min_area: float = 1e-8):
        self.vertices = vertices
        self.faces = faces
        self.min_area = min_area
    
    def compute_face_areas(self) -> np.ndarray:
        """Compute face areas using cross product"""
        v0 = self.vertices[self.faces[:, 0]]
        v1 = self.vertices[self.faces[:, 1]]
        v2 = self.vertices[self.faces[:, 2]]
        
        cross = np.cross(v1 - v0, v2 - v0)
        areas = 0.5 * np.linalg.norm(cross, axis=1)
        return areas
    
    def find_degenerate_faces(self) -> np.ndarray:
        """Find faces with area below threshold"""
        areas = self.compute_face_areas()
        return np.where(areas < self.min_area)[0]
    
    def filter_mesh(self) -> Tuple[np.ndarray, np.ndarray]:
        """Remove degenerate faces from mesh"""
        degenerate = self.find_degenerate_faces()
        valid_faces = np.delete(self.faces, degenerate, axis=0)
        
        # Remove isolated vertices
        valid_vertices = np.unique(valid_faces.flatten())
        vertex_map = {old: new for new, old in enumerate(valid_vertices)}
        
        remapped_faces = np.vectorize(vertex_map.get)(valid_faces)
        clean_vertices = self.vertices[valid_vertices]
        
        return clean_vertices, remapped_faces


class InvoluteDiscretizer:
    """Adaptive discretization for gear involute profiles"""
    
    def __init__(self, base_radius: float, pressure_angle: float = 20.0):
        self.rb = base_radius
        self.phi = np.radians(pressure_angle)
    
    def involute_point(self, t: float) -> Tuple[float, float]:
        """Compute involute point at parameter t"""
        x = self.rb * (np.cos(t) + t * np.sin(t))
        y = self.rb * (np.sin(t) - t * np.cos(t))
        return x, y
    
    def adaptive_discretize(self, max_deviation: float = 0.001) -> np.ndarray:
        """Adaptive sampling based on local curvature"""
        points = []
        t_max = 1.0  # Max involute parameter
        
        def curvature(t):
            return 1.0 / (self.rb * t) if t > 1e-6 else 0.0
        
        def add_point_recursive(t0, t1):
            # Midpoint
            tm = (t0 + t1) / 2
            xm, ym = self.involute_point(tm)
            
            # Linear interpolation
            x0, y0 = self.involute_point(t0)
            x1, y1 = self.involute_point(t1)
            x_lin = 0.5 * (x0 + x1)
            y_lin = 0.5 * (y0 + y1)
            
            # Check deviation
            deviation = np.hypot(xm - x_lin, ym - y_lin)
            
            if deviation > max_deviation:
                add_point_recursive(t0, tm)
                add_point_recursive(tm, t1)
            else:
                if not points:
                    points.append((x0, y0))
                points.append((xm, ym))
                if t1 == t_max:
                    points.append((x1, y1))
        
        add_point_recursive(0, t_max)
        return np.array(points)


class SaddleCurveRefiner:
    """Refine saddle curves with adaptive tolerance"""
    
    def __init__(self, curve_points: np.ndarray):
        self.curve = curve_points
    
    def estimate_curvature(self, idx: int, window: int = 3) -> float:
        """Estimate curvature at point using local neighborhood"""
        n = len(self.curve)
        i0 = max(0, idx - window)
        i1 = min(n, idx + window + 1)
        
        local_points = self.curve[i0:i1]
        if len(local_points) < 3:
            return 0.0
        
        # Fit quadratic and extract curvature
        # Simplified: use angle change
        if idx > 0 and idx < n - 1:
            v0 = self.curve[idx] - self.curve[idx - 1]
            v1 = self.curve[idx + 1] - self.curve[idx]
            angle = np.arccos(np.clip(np.dot(v0, v1) / (np.linalg.norm(v0) * np.linalg.norm(v1)), -1, 1))
            return angle / np.linalg.norm(v0)
        return 0.0
    
    def adaptive_refine(self, min_curvature_tol: float = 0.01) -> np.ndarray:
        """Adaptive refinement based on curvature"""
        refined = [self.curve[0]]
        
        for i in range(1, len(self.curve) - 1):
            k = self.estimate_curvature(i)
            
            # Add more points in high curvature regions
            if k > min_curvature_tol:
                num_insert = min(5, int(np.ceil(k / min_curvature_tol)))
                for j in range(1, num_insert + 1):
                    t = j / (num_insert + 1)
                    new_pt = (1 - t) * self.curve[i - 1] + t * self.curve[i]
                    refined.append(new_pt)
            
            refined.append(self.curve[i])
        
        refined.append(self.curve[-1])
        return np.array(refined)


# Integration function
def apply_numerical_precision_fixes(vertices: np.ndarray, faces: np.ndarray) -> Dict:
    """
    Apply all numerical precision fixes to a mesh.
    
    Returns:
        Dict containing cleaned mesh and fix statistics
    """
    config = AdaptiveToleranceConfig()
    
    # Step 1: Filter near-zero faces
    filter_obj = NearZeroFaceFilter(vertices, faces)
    clean_v, clean_f = filter_obj.filter_mesh()
    
    # Step 2: Compute adaptive tolerance field
    curvature_est = CurvatureEstimator(clean_v, clean_f)
    curvatures = curvature_est.compute_curvature_field(config)
    tolerances = AdaptiveToleranceCalculator(config).compute_tolerance_field(curvatures)
    
    # Step 3: Multi-scale gap detection
    edges = clean_f[:, [0, 1]]  # Extract edges from faces
    gap_detector = MultiScaleGapDetector(clean_v, edges, config)
    gaps = gap_detector.detect_gaps()
    
    return {
        'clean_vertices': clean_v,
        'clean_faces': clean_f,
        'tolerances': tolerances,
        'curvatures': curvatures,
        'detected_gaps': gaps,
        'original_vertices': len(vertices),
        'clean_vertices': len(clean_v),
        'faces_removed': len(faces) - len(clean_f)
    }


if __name__ == '__main__':
    # Test case: Simple cube with micro-gaps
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
    
    result = apply_numerical_precision_fixes(vertices, faces)
    print(f"Numerical precision fixes applied:")
    print(f"  Original: {result['original_vertices']} vertices")
    print(f"  Cleaned: {result['clean_vertices']} vertices")
    print(f"  Faces removed: {result['faces_removed']}")
    print(f"  Detected gaps: {len(result['detected_gaps'])}")
