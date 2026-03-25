#!/usr/bin/env python3
"""
Context Inference Engine
=======================
Context-aware inference for CAD component recognition using spatial
relationships and assembly hierarchy.

Features:
- Based on recognized components, infer unknown components
- Spatial relationship validation
- Assembly hierarchy reconstruction
- Propagation of recognition confidence

Author: CAD Recognition Agent
Date: 2026-03-25
"""

import numpy as np
from scipy.spatial import cKDTree, distance
from scipy.spatial.distance import cdist
from typing import Dict, List, Tuple, Optional, Any, Set, Callable
from dataclasses import dataclass, field
from enum import Enum
from collections import defaultdict
import warnings

warnings.filterwarnings('ignore')


class SpatialRelation(Enum):
    """Types of spatial relationships between components"""
    ABOVE = "above"
    BELOW = "below"
    LEFT_OF = "left_of"
    RIGHT_OF = "right_of"
    IN_FRONT_OF = "in_front_of"
    BEHIND = "behind"
    CONTAINS = "contains"
    CONTAINED_BY = "contained_by"
    OVERLAPS = "overlaps"
    ADJACENT_TO = "adjacent_to"
    CONNECTED_TO = "connected_to"
    PARALLEL_TO = "parallel_to"
    PERPENDICULAR_TO = "perpendicular_to"
    INTERSECTS = "intersects"
    TANGENTIAL_TO = "tangential_to"


class AssemblyLevel(Enum):
    """Assembly hierarchy levels"""
    SYSTEM = 1      # Full aircraft
    SUBSYSTEM = 2  # Wing system, fuselage system
    ASSEMBLY = 3   # Wing assembly
    SUBASSEMBLY = 4  # Wing front spar
    COMPONENT = 5  # Rib, skin panel
    PART = 6      # Individual CAD entities


@dataclass
class ComponentContext:
    """Context information for a recognized component"""
    component_id: str
    component_type: str
    confidence: float
    bounding_box: np.ndarray  # 3x2 array: [[xmin, xmax], [ymin, ymax], [zmin, zmax]]
    center: np.ndarray
    normal: Optional[np.ndarray]  # Principal normal/direction
    features: Dict[str, Any]
    spatial_relations: Dict[SpatialRelation, List[str]]  # Relation -> Related component IDs
    assembly_level: AssemblyLevel
    parent_id: Optional[str] = None
    children_ids: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class InferenceResult:
    """Result of context inference"""
    inferred_type: str
    confidence: float
    reasoning: List[str]  # Human-readable reasoning
    based_on: List[str]  # Component IDs used for inference
    spatial_constraints: Dict[str, Any]  # Constraints for validation


@dataclass
class ValidationResult:
    """Result of spatial relationship validation"""
    is_valid: bool
    constraint_violations: List[str]
    suggested_corrections: List[str]
    confidence: float


class ContextInferenceEngine:
    """
    Context-aware inference engine for CAD component recognition.

    Uses spatial relationships and assembly hierarchy to:
    1. Infer unrecognized components based on neighbors
    2. Validate spatial consistency of recognized components
    3. Reconstruct assembly hierarchy
    """

    # Define expected spatial relationships for different component types
    EXPECTED_RELATIONSHIPS = {
        'wing_skin': {
            'contains': ['wing_rib', 'wing_spar', 'stringer'],
            'adjacent_to': ['wing_le', 'wing_te', 'fairing'],
        },
        'wing_rib': {
            'connected_to': ['wing_skin', 'wing_spar'],
            'adjacent_to': ['wing_rib'],
        },
        'wing_spar': {
            'connected_to': ['wing_skin', 'wing_rib'],
            'parallel_to': ['wing_spar'],
        },
        'wing_le': {
            'adjacent_to': ['wing_skin'],
            'connected_to': ['wing_spar'],
        },
        'wing_te': {
            'adjacent_to': ['wing_skin'],
            'connected_to': ['wing_spar'],
        },
        'fuselage_skin': {
            'contains': ['fuselage_bulkhead', 'fuselage_frame', 'stringer', 'door'],
            'adjacent_to': ['door', 'windshield', 'fairing'],
        },
        'fuselage_bulkhead': {
            'parallel_to': ['fuselage_bulkhead'],
            'connected_to': ['fuselage_skin', 'fuselage_frame'],
        },
        'fuselage_frame': {
            'connected_to': ['fuselage_skin', 'fuselage_bulkhead'],
            'parallel_to': ['fuselage_frame'],
        },
        'stringer': {
            'parallel_to': ['stringer'],
            'connected_to': ['fuselage_skin', 'fuselage_frame'],
        },
        'door': {
            'contained_by': ['fuselage_skin'],
            'adjacent_to': ['stringer', 'frame'],
        },
        'horizontal_stabilizer': {
            'connected_to': ['fuselage_skin'],
            'contains': ['elevator'],
        },
        'vertical_stabilizer': {
            'connected_to': ['fuselage_skin'],
            'contains': ['rudder'],
        },
        'elevator': {
            'adjacent_to': ['horizontal_stabilizer'],
        },
        'rudder': {
            'adjacent_to': ['vertical_stabilizer'],
        },
        'engine_nacelle': {
            'connected_to': ['engine_pylon'],
            'adjacent_to': ['wing_skin', 'fuselage_skin'],
        },
        'engine_pylon': {
            'connected_to': ['wing_skin', 'engine_nacelle'],
        },
        'landing_gear': {
            'contained_by': ['fuselage_skin'],
            'adjacent_to': ['door', 'fairing'],
        },
        'fairing': {
            'adjacent_to': ['wing_skin', 'fuselage_skin', 'landing_gear'],
        },
    }

    # Assembly hierarchy templates
    ASSEMBLY_TEMPLATES = {
        'wing': {
            'level': AssemblyLevel.SUBSYSTEM,
            'children': [
                {'type': 'wing_skin', 'count_range': (1, 2)},
                {'type': 'wing_rib', 'count_range': (5, 20)},
                {'type': 'wing_spar', 'count_range': (2, 4)},
                {'type': 'wing_le', 'count_range': (1, 1)},
                {'type': 'wing_te', 'count_range': (1, 1)},
            ]
        },
        'fuselage': {
            'level': AssemblyLevel.SUBSYSTEM,
            'children': [
                {'type': 'fuselage_skin', 'count_range': (1, 2)},
                {'type': 'fuselage_bulkhead', 'count_range': (5, 15)},
                {'type': 'fuselage_frame', 'count_range': (10, 30)},
                {'type': 'stringer', 'count_range': (20, 60)},
                {'type': 'door', 'count_range': (2, 6)},
            ]
        },
        'tail': {
            'level': AssemblyLevel.SUBSYSTEM,
            'children': [
                {'type': 'horizontal_stabilizer', 'count_range': (1, 1)},
                {'type': 'vertical_stabilizer', 'count_range': (1, 1)},
            ]
        },
    }

    def __init__(self):
        """Initialize context inference engine"""
        self.components: Dict[str, ComponentContext] = {}
        self.spatial_tree: Optional[cKDTree] = None
        self.vertex_tree: Optional[cKDTree] = None

    def add_component(
        self,
        component_id: str,
        component_type: str,
        vertices: np.ndarray,
        faces: np.ndarray,
        confidence: float = 1.0,
        metadata: Optional[Dict[str, Any]] = None
    ) -> ComponentContext:
        """
        Add a recognized component to the context.

        Args:
            component_id: Unique identifier
            component_type: Component type string
            vertices: Component vertices
            faces: Component faces
            confidence: Recognition confidence
            metadata: Additional metadata

        Returns:
            Created ComponentContext
        """
        # Compute bounding box
        bbox_min = np.min(vertices, axis=0)
        bbox_max = np.max(vertices, axis=0)
        bounding_box = np.stack([bbox_min, bbox_max], axis=1)

        # Compute center
        center = np.mean(vertices, axis=0)

        # Compute principal normal (simplified)
        normal = self._compute_principal_normal(vertices)

        context = ComponentContext(
            component_id=component_id,
            component_type=component_type,
            confidence=confidence,
            bounding_box=bounding_box,
            center=center,
            normal=normal,
            features={},
            spatial_relations={},
            assembly_level=AssemblyLevel.COMPONENT,
            metadata=metadata or {}
        )

        self.components[component_id] = context
        self._update_spatial_index()

        return context

    def _compute_principal_normal(self, vertices: np.ndarray) -> np.ndarray:
        """Compute principal normal/direction of component"""
        # Compute covariance matrix
        centered = vertices - np.mean(vertices, axis=0)
        cov = np.dot(centered.T, centered) / len(vertices)

        # Eigenvalues and eigenvectors
        eigenvalues, eigenvectors = np.linalg.eig(cov)
        idx = np.argsort(eigenvalues)[::-1]
        eigenvectors = eigenvectors[:, idx]

        # Principal direction is the eigenvector with largest eigenvalue
        return eigenvectors[:, 0]

    def _update_spatial_index(self):
        """Rebuild spatial index for efficient queries"""
        if not self.components:
            self.spatial_tree = None
            self.vertex_tree = None
            return

        centers = np.array([c.center for c in self.components.values()])
        self.spatial_tree = cKDTree(centers)

    def infer_from_neighbors(
        self,
        unknown_id: str,
        unknown_vertices: np.ndarray,
        neighbor_ids: List[str]
    ) -> InferenceResult:
        """
        Infer the type of an unknown component based on its neighbors.

        Args:
            unknown_id: ID of unknown component
            unknown_vertices: Vertices of unknown component
            neighbor_ids: IDs of neighboring (recognized) components

        Returns:
            InferenceResult with inferred type and reasoning
        """
        unknown_center = np.mean(unknown_vertices, axis=0)
        unknown_bbox = np.array([
            np.min(unknown_vertices, axis=0),
            np.max(unknown_vertices, axis=0)
        ]).T

        reasoning = []
        type_votes: Dict[str, float] = defaultdict(float)
        based_on = list(neighbor_ids)

        # Get neighbor contexts
        neighbors = [self.components[nid] for nid in neighbor_ids if nid in self.components]

        if not neighbors:
            return InferenceResult(
                inferred_type="unknown",
                confidence=0.0,
                reasoning=["No recognized neighbors available for inference"],
                based_on=[],
                spatial_constraints={}
            )

        # Analyze spatial relationships with neighbors
        for neighbor in neighbors:
            rel = self._classify_relationship(unknown_center, unknown_bbox, neighbor)

            # Use expected relationships to infer type
            expected = self.EXPECTED_RELATIONSHIPS.get(neighbor.component_type, {})

            for relation, expected_types in expected.items():
                if rel == relation or rel in [SpatialRelation.ADJACENT_TO, SpatialRelation.CONNECTED_TO]:
                    for expected_type in expected_types:
                        # Higher confidence if relationship matches expectation
                        type_votes[expected_type] += neighbor.confidence * 0.8

            # Also check if unknown could contain/be contained by neighbor
            if self._bbox_contains(unknown_bbox, neighbor.bounding_box):
                if 'contains' in expected:
                    for t in expected['contains']:
                        type_votes[t] += neighbor.confidence * 0.6
                    reasoning.append(f"Unknown contains {neighbor.component_type}")

            if self._bbox_contains(neighbor.bounding_box, unknown_bbox):
                if 'contained_by' in expected:
                    for t in expected['contained_by']:
                        type_votes[t] += neighbor.confidence * 0.6
                    reasoning.append(f"Unknown is contained by {neighbor.component_type}")

            # Check for parallel/perpendicular relationships
            if neighbor.normal is not None:
                unknown_normal = self._compute_principal_normal(unknown_vertices)
                angle = self._compute_angle(unknown_normal, neighbor.normal)

                if angle < 15:  # Nearly parallel
                    if 'parallel_to' in expected:
                        for t in expected['parallel_to']:
                            type_votes[t] += neighbor.confidence * 0.5
                        reasoning.append(f"Unknown is parallel to {neighbor.component_type}")

                elif 75 < angle < 105:  # Nearly perpendicular
                    if 'perpendicular_to' in expected:
                        for t in expected.get('perpendicular_to', []):
                            type_votes[t] += neighbor.confidence * 0.4

        # Size-based inference
        volume = self._estimate_volume(unknown_vertices)
        surface_area = self._estimate_surface_area(unknown_vertices, neighbor_ids)
        aspect_ratios = self._compute_aspect_ratios(unknown_bbox)

        reasoning.append(f"Volume: {volume:.1f}, Surface: {surface_area:.1f}")
        reasoning.append(f"Aspect ratios: L/W={aspect_ratios[0]:.2f}, W/H={aspect_ratios[1]:.2f}")

        # Vote tally
        if type_votes:
            inferred_type = max(type_votes.items(), key=lambda x: x[1])
            confidence = min(0.9, inferred_type[1] / len(neighbors))

            reasoning.append(f"Inferred as {inferred_type[0]} with {confidence:.1%} confidence")
        else:
            inferred_type = ("unknown", 0.0)
            confidence = 0.0
            reasoning.append("Could not infer type from neighbors")

        return InferenceResult(
            inferred_type=inferred_type[0],
            confidence=confidence,
            reasoning=reasoning,
            based_on=based_on,
            spatial_constraints={
                'volume': volume,
                'surface_area': surface_area,
                'aspect_ratios': aspect_ratios,
                'neighbor_count': len(neighbors)
            }
        )

    def _classify_relationship(
        self,
        center_a: np.ndarray,
        bbox_a: np.ndarray,
        context_b: ComponentContext
    ) -> SpatialRelation:
        """Classify spatial relationship between component A and B"""
        center_b = context_b.center
        bbox_b = context_b.bounding_box

        # Check containment
        if self._bbox_contains(bbox_a, bbox_b):
            return SpatialRelation.CONTAINS
        if self._bbox_contains(bbox_b, bbox_a):
            return SpatialRelation.CONTAINED_BY

        # Check adjacency (bounding boxes overlap)
        if self._bbox_overlaps(bbox_a, bbox_b):
            return SpatialRelation.ADJACENT_TO

        # Direction-based relationship
        dx = center_b[0] - center_a[0]
        dy = center_b[1] - center_a[1]
        dz = center_b[2] - center_a[2]

        threshold = 0.1 * max(
            np.linalg.norm(bbox_a[:, 1] - bbox_a[:, 0]),
            np.linalg.norm(bbox_b[:, 1] - bbox_b[:, 0])
        )

        if abs(dx) > threshold:
            if dx > 0:
                return SpatialRelation.RIGHT_OF
            else:
                return SpatialRelation.LEFT_OF

        if abs(dz) > threshold:
            if dz > 0:
                return SpatialRelation.IN_FRONT_OF
            else:
                return SpatialRelation.BEHIND

        if abs(dy) > threshold:
            if dy > 0:
                return SpatialRelation.ABOVE
            else:
                return SpatialRelation.BELOW

        return SpatialRelation.OVERLAPS

    def _bbox_contains(self, outer: np.ndarray, inner: np.ndarray) -> bool:
        """Check if outer bbox contains inner bbox"""
        return (
            np.all(outer[0, 0] <= inner[0, 0]) and np.all(inner[0, 1] <= outer[0, 1]) and
            np.all(outer[1, 0] <= inner[1, 0]) and np.all(inner[1, 1] <= outer[1, 1]) and
            np.all(outer[2, 0] <= inner[2, 0]) and np.all(inner[2, 1] <= outer[2, 1])
        )

    def _bbox_overlaps(self, bbox_a: np.ndarray, bbox_b: np.ndarray) -> bool:
        """Check if two bounding boxes overlap"""
        return (
            bbox_a[0, 0] <= bbox_b[0, 1] and bbox_a[0, 1] >= bbox_b[0, 0] and
            bbox_a[1, 0] <= bbox_b[1, 1] and bbox_a[1, 1] >= bbox_b[1, 0] and
            bbox_a[2, 0] <= bbox_b[2, 1] and bbox_a[2, 1] >= bbox_b[2, 0]
        )

    def _compute_angle(self, vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        """Compute angle between two vectors in degrees"""
        dot = np.clip(np.dot(vec_a, vec_b), -1, 1)
        return np.degrees(np.arccos(dot))

    def _estimate_volume(self, vertices: np.ndarray) -> float:
        """Estimate volume from vertices (simple bounding box volume)"""
        bbox = np.max(vertices, axis=0) - np.min(vertices, axis=0)
        return float(np.prod(bbox))

    def _estimate_surface_area(self, vertices: np.ndarray, neighbor_ids: List[str]) -> float:
        """Estimate surface area based on neighbors"""
        # Simplified: sum of neighbor bounding box faces
        total = 0.0
        for nid in neighbor_ids:
            if nid in self.components:
                bbox = self.components[nid].bounding_box
                dims = bbox[:, 1] - bbox[:, 0]
                total += 2 * (dims[0] * dims[1] + dims[1] * dims[2] + dims[0] * dims[2])
        return total

    def _compute_aspect_ratios(self, bbox: np.ndarray) -> np.ndarray:
        """Compute aspect ratios from bounding box"""
        extents = bbox[:, 1] - bbox[:, 0]
        L, W, H = sorted(extents, reverse=True)
        return np.array([L / max(W, 1e-6), W / max(H, 1e-6)])

    def validate_relationships(
        self,
        component_id: str
    ) -> ValidationResult:
        """
        Validate spatial relationships for a component.

        Checks if recognized relationships match expected patterns.

        Args:
            component_id: Component to validate

        Returns:
            ValidationResult with violations and suggestions
        """
        if component_id not in self.components:
            return ValidationResult(
                is_valid=False,
                constraint_violations=[f"Component {component_id} not found"],
                suggested_corrections=[],
                confidence=0.0
            )

        component = self.components[component_id]
        violations = []
        suggestions = []

        expected = self.EXPECTED_RELATIONSHIPS.get(component.component_type, {})

        # Check for expected relationships
        for relation, expected_types in expected.items():
            actual_related = component.spatial_relations.get(relation, [])

            # Find missing relationships
            for expected_type in expected_types:
                found = False
                for rel_id in actual_related:
                    if rel_id in self.components:
                        if self.components[rel_id].component_type == expected_type:
                            found = True
                            break

                if not found:
                    violations.append(
                        f"Missing expected {relation.value} relationship with {expected_type}"
                    )
                    suggestions.append(
                        f"Search for {expected_type} component near {component_id}"
                    )

        # Check for unexpected relationships
        for relation, related_ids in component.spatial_relations.items():
            if relation not in expected:
                # Check if any of the related components have this component in their expected list
                for rel_id in related_ids:
                    if rel_id in self.components:
                        neighbor_expected = self.EXPECTED_RELATIONSHIPS.get(
                            self.components[rel_id].component_type, {}
                        )
                        inverse_relation = self._get_inverse_relation(relation)
                        if inverse_relation not in neighbor_expected.get(relation, []):
                            violations.append(
                                f"Unexpected {relation.value} relationship with "
                                f"{self.components[rel_id].component_type}"
                            )

        return ValidationResult(
            is_valid=len(violations) == 0,
            constraint_violations=violations,
            suggested_corrections=suggestions,
            confidence=component.confidence if len(violations) == 0 else 0.5
        )

    def _get_inverse_relation(self, relation: SpatialRelation) -> SpatialRelation:
        """Get inverse of a spatial relation"""
        inverses = {
            SpatialRelation.ABOVE: SpatialRelation.BELOW,
            SpatialRelation.BELOW: SpatialRelation.ABOVE,
            SpatialRelation.LEFT_OF: SpatialRelation.RIGHT_OF,
            SpatialRelation.RIGHT_OF: SpatialRelation.LEFT_OF,
            SpatialRelation.IN_FRONT_OF: SpatialRelation.BEHIND,
            SpatialRelation.BEHIND: SpatialRelation.IN_FRONT_OF,
            SpatialRelation.CONTAINS: SpatialRelation.CONTAINED_BY,
            SpatialRelation.CONTAINED_BY: SpatialRelation.CONTAINS,
        }
        return inverses.get(relation, relation)

    def reconstruct_assembly_hierarchy(
        self,
        root_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Reconstruct assembly hierarchy from components.

        Args:
            root_id: Optional root component ID

        Returns:
            Hierarchy tree as nested dictionary
        """
        if not self.components:
            return {}

        # Build parent-child relationships
        for comp_id, comp in self.components.items():
            comp.children_ids = []

        for comp_id, comp in self.components.items():
            if comp.parent_id and comp.parent_id in self.components:
                self.components[comp.parent_id].children_ids.append(comp_id)

        # Find root(s) - components with no parent
        if root_id:
            roots = [root_id] if root_id in self.components else []
        else:
            roots = [cid for cid, c in self.components.items() if c.parent_id is None]

        def build_tree(comp_id: str) -> Dict[str, Any]:
            comp = self.components[comp_id]
            return {
                'id': comp_id,
                'type': comp.component_type,
                'confidence': comp.confidence,
                'level': comp.assembly_level.name,
                'children': [build_tree(cid) for cid in comp.children_ids]
            }

        if len(roots) == 1:
            return build_tree(roots[0])
        else:
            return {
                'roots': [build_tree(r) for r in roots]
            }

    def find_component_groups(
        self,
        component_type: Optional[str] = None,
        max_distance: float = 100.0
    ) -> List[List[str]]:
        """
        Find groups of nearby components.

        Args:
            component_type: Optional filter by component type
            max_distance: Maximum distance for grouping

        Returns:
            List of component ID groups
        """
        if not self.components:
            return []

        # Filter by type if specified
        filtered = self.components
        if component_type:
            filtered = {
                cid: c for cid, c in self.components.items()
                if c.component_type == component_type
            }

        if not filtered:
            return []

        # Use spatial tree to find clusters
        centers = np.array([c.center for c in filtered.values()])
        tree = cKDTree(centers)

        # Find all pairs within distance
        pairs = tree.query_pairs(r=max_distance)

        # Build connectivity graph and find components
        graph: Dict[int, Set[int]] = defaultdict(set)
        for i, j in pairs:
            graph[i].add(j)
            graph[j].add(i)

        # Find connected components using BFS
        visited = set()
        groups = []

        for start_idx in range(len(filtered)):
            if start_idx in visited:
                continue

            group = []
            queue = [start_idx]

            while queue:
                idx = queue.pop(0)
                if idx in visited:
                    continue
                visited.add(idx)
                group.append(idx)
                queue.extend(graph[idx] - visited)

            groups.append([list(filtered.keys())[i] for i in group])

        return groups

    def compute_spatial_constraints(
        self,
        component_id: str
    ) -> Dict[str, Any]:
        """
        Compute spatial constraints for a component based on neighbors.

        Args:
            component_id: Component to compute constraints for

        Returns:
            Dictionary of spatial constraints
        """
        if component_id not in self.components:
            return {}

        component = self.components[component_id]
        constraints = {
            'min_distance': {},
            'max_distance': {},
            'alignment': {},
            'containment': {}
        }

        for other_id, other in self.components.items():
            if other_id == component_id:
                continue

            dist = np.linalg.norm(component.center - other.center)

            # Update min/max distances by type
            other_type = other.component_type

            if other_type not in constraints['min_distance']:
                constraints['min_distance'][other_type] = dist
            else:
                constraints['min_distance'][other_type] = min(
                    constraints['min_distance'][other_type], dist
                )

            if other_type not in constraints['max_distance']:
                constraints['max_distance'][other_type] = dist
            else:
                constraints['max_distance'][other_type] = max(
                    constraints['max_distance'][other_type], dist
                )

            # Check alignment
            if component.normal is not None and other.normal is not None:
                angle = self._compute_angle(component.normal, other.normal)
                constraints['alignment'][other_id] = angle

            # Check containment
            if self._bbox_contains(component.bounding_box, other.bounding_box):
                constraints['containment'][other_id] = 'contains'
            elif self._bbox_contains(other.bounding_box, component.bounding_box):
                constraints['containment'][other_id] = 'contained_by'

        return constraints

    def get_nearby_components(
        self,
        component_id: str,
        radius: float,
        component_type: Optional[str] = None
    ) -> List[Tuple[str, float]]:
        """
        Find components near a given component.

        Args:
            component_id: Center component
            radius: Search radius
            component_type: Optional type filter

        Returns:
            List of (component_id, distance) tuples
        """
        if component_id not in self.components or self.spatial_tree is None:
            return []

        center = self.components[component_id].center
        distances, indices = self.spatial_tree.query(center, k=20)

        results = []
        for dist, idx in zip(distances, indices):
            if idx >= len(self.components):
                continue

            cid = list(self.components.keys())[idx]
            if cid == component_id:
                continue

            if component_type and self.components[cid].component_type != component_type:
                continue

            results.append((cid, float(dist)))

        return results

    def export_context_graph(self) -> Dict[str, Any]:
        """
        Export context as a graph structure.

        Returns:
            Dictionary representation of context graph
        """
        nodes = []
        edges = []

        for comp_id, comp in self.components.items():
            nodes.append({
                'id': comp_id,
                'type': comp.component_type,
                'confidence': comp.confidence,
                'center': comp.center.tolist(),
                'level': comp.assembly_level.name
            })

            for relation, related_ids in comp.spatial_relations.items():
                for rel_id in related_ids:
                    edges.append({
                        'source': comp_id,
                        'target': rel_id,
                        'relation': relation.value
                    })

        return {
            'nodes': nodes,
            'edges': edges,
            'statistics': {
                'total_components': len(self.components),
                'component_types': self._count_by_type(),
                'relationship_counts': self._count_relations()
            }
        }

    def _count_by_type(self) -> Dict[str, int]:
        """Count components by type"""
        counts = defaultdict(int)
        for comp in self.components.values():
            counts[comp.component_type] += 1
        return dict(counts)

    def _count_relations(self) -> Dict[str, int]:
        """Count relationships by type"""
        counts = defaultdict(int)
        for comp in self.components.values():
            for relation in comp.spatial_relations.keys():
                counts[relation.value] += 1
        return dict(counts)


if __name__ == "__main__":
    print("Context Inference Engine")
    print("=" * 50)

    # Create engine
    engine = ContextInferenceEngine()

    # Simulate adding recognized components
    print("\nAdding simulated components...")

    # Wing skin (large flat panel)
    engine.add_component(
        "skin_001",
        "wing_skin",
        np.random.randn(100, 3) * 10 + np.array([0, 0, 0]),
        np.array([[0, 1, 2]]),
        confidence=0.95
    )

    # Wing ribs near the skin
    for i in range(5):
        engine.add_component(
            f"rib_{i:03d}",
            "wing_rib",
            np.random.randn(50, 3) * 2 + np.array([i * 8, 0, 0.5]),
            np.array([[0, 1, 2]]),
            confidence=0.85
        )

    # Wing spars
    engine.add_component(
        "spar_le",
        "wing_spar",
        np.random.randn(50, 3) * 2 + np.array([-5, 0, 0]),
        np.array([[0, 1, 2]]),
        confidence=0.90
    )
    engine.add_component(
        "spar_te",
        "wing_spar",
        np.random.randn(50, 3) * 2 + np.array([40, 0, 0]),
        np.array([[0, 1, 2]]),
        confidence=0.90
    )

    # Show context graph
    graph = engine.export_context_graph()
    print(f"\nContext graph statistics:")
    print(f"  Total components: {graph['statistics']['total_components']}")
    print(f"  By type: {graph['statistics']['component_types']}")

    # Find nearby components
    print("\nComponents near rib_002:")
    nearby = engine.get_nearby_components("rib_002", radius=20.0)
    for cid, dist in nearby:
        print(f"  {cid}: {dist:.2f} units")

    # Compute spatial constraints for rib
    print("\nSpatial constraints for rib_002:")
    constraints = engine.compute_spatial_constraints("rib_002")
    print(f"  Min distances: {constraints['min_distance']}")
    print(f"  Max distances: {constraints['max_distance']}")

    # Find component groups
    print("\nFinding component groups...")
    groups = engine.find_component_groups(component_type="wing_rib", max_distance=30.0)
    print(f"  Found {len(groups)} group(s)")
    for i, group in enumerate(groups):
        print(f"  Group {i}: {group}")

    # Reconstruct hierarchy
    print("\nAssembly hierarchy:")
    hierarchy = engine.reconstruct_assembly_hierarchy()
    print(f"  Roots: {hierarchy.get('roots', [hierarchy]) if isinstance(hierarchy, dict) and 'roots' in hierarchy else 'N/A'}")

    print("\n" + "=" * 50)
    print("Context inference engine ready")
