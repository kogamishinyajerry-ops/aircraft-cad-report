#!/usr/bin/env python3
"""
ML Component Classifier
======================
Machine learning classifier for CAD component recognition using
geometric, topological, and contextual features.

Target: Accuracy > 90%

Author: CAD Recognition Agent
Date: 2026-03-25
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from typing import Dict, List, Tuple, Optional, Any, Set
from dataclasses import dataclass, field
from enum import Enum
import warnings
import pickle
import os
from pathlib import Path

try:
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    from sklearn.metrics import classification_report, confusion_matrix
    HAS_SKLEARN = True
    RandomForestClassifier = RandomForestClassifier
except ImportError:
    HAS_SKLEARN = False
    RandomForestClassifier = None

try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

warnings.filterwarnings('ignore')


class ComponentType(Enum):
    """Standard aircraft CAD component types"""
    WING_SKIN = "wing_skin"
    WING_RIB = "wing_rib"
    WING_SPAR = "wing_spar"
    WING_LE = "wing_le"
    WING_TE = "wing_te"
    AILERON = "aileron"
    FLAP = "flap"
    WINGLET = "winglet"
    FUSELAGE_SKIN = "fuselage_skin"
    FUSELAGE_BULKHEAD = "fuselage_bulkhead"
    FUSELAGE_FRAME = "fuselage_frame"
    STRINGER = "stringer"
    DOOR = "door"
    WINDSHIELD = "windshield"
    HORIZONTAL_STABILIZER = "horizontal_stabilizer"
    VERTICAL_STABILIZER = "vertical_stabilizer"
    ELEVATOR = "elevator"
    RUDDER = "rudder"
    ENGINE_NACELLE = "engine_nacelle"
    ENGINE_PYLON = "engine_pylon"
    LANDING_GEAR = "landing_gear"
    PYLON_STRUT = "pylon_strut"
    ANTENNA = "antenna"
    FAIRING = "fairing"
    UNKNOWN = "unknown"


@dataclass
class ComponentFeatures:
    """Container for extracted component features"""
    # Geometric features
    volume: float
    surface_area: float
    bounding_box: np.ndarray
    aspect_ratios: np.ndarray
    compactness: float
    sphericity: float

    # Curvature features
    mean_curvature: float
    max_curvature: float
    curvature_variance: float
    gaussian_curvature_mean: float

    # Topology features
    euler_characteristic: int
    genus: int
    num_connected_components: int
    num_boundaries: int
    edge_vertex_ratio: float

    # Context features
    distance_to_origin: float
    position_in_assembly: np.ndarray
    alignment_with_axes: float
    local_density: float

    feature_vector: np.ndarray = field(init=False)

    def __post_init__(self):
        self.feature_vector = np.concatenate([
            [self.volume, self.surface_area, self.compactness, self.sphericity],
            self.bounding_box.flatten(),
            self.aspect_ratios,
            [self.mean_curvature, self.max_curvature, self.curvature_variance,
             self.gaussian_curvature_mean],
            [float(self.euler_characteristic), float(self.genus),
             float(self.num_connected_components), float(self.num_boundaries),
             self.edge_vertex_ratio],
            [self.distance_to_origin, self.alignment_with_axes, self.local_density],
            self.position_in_assembly
        ])


@dataclass
class RecognitionResult:
    """Container for recognition result"""
    component_type: ComponentType
    confidence: float
    probabilities: Dict[ComponentType, float]
    features: ComponentFeatures
    alternative_types: List[Tuple[ComponentType, float]]
    is_high_confidence: bool
    warnings: List[str]


class FeatureExtractor:
    """Extracts geometric, topological, and contextual features from CAD meshes."""

    def __init__(self, vertices: np.ndarray, faces: np.ndarray):
        self.vertices = np.asarray(vertices)
        self.faces = np.asarray(faces)
        self.n_vertices = len(vertices)
        self.n_faces = len(faces)
        self.kdtree = cKDTree(vertices)
        self.face_normals = self._compute_face_normals()
        self.face_areas = self._compute_face_areas()
        self.vertex_normals = self._compute_vertex_normals()
        self.edge_lengths = self._compute_edge_statistics()

    def _compute_face_normals(self) -> np.ndarray:
        v0 = self.vertices[self.faces[:, 0]]
        v1 = self.vertices[self.faces[:, 1]]
        v2 = self.vertices[self.faces[:, 2]]
        edges = np.stack([v1 - v0, v2 - v0], axis=1)
        normals = np.cross(edges[:, 0], edges[:, 1])
        norm_lengths = np.linalg.norm(normals, axis=1, keepdims=True)
        valid = norm_lengths.flatten() > 1e-12
        normals[valid] = normals[valid] / norm_lengths[valid]
        return normals

    def _compute_face_areas(self) -> np.ndarray:
        v0 = self.vertices[self.faces[:, 0]]
        v1 = self.vertices[self.faces[:, 1]]
        v2 = self.vertices[self.faces[:, 2]]
        cross = np.cross(v1 - v0, v2 - v0)
        return 0.5 * np.linalg.norm(cross, axis=1)

    def _compute_vertex_normals(self) -> np.ndarray:
        normals = np.zeros_like(self.vertices)
        for i in range(self.n_faces):
            normal = self.face_normals[i]
            area = self.face_areas[i]
            for vertex_idx in self.faces[i]:
                normals[vertex_idx] += normal * area
        norm_lengths = np.linalg.norm(normals, axis=1, keepdims=True)
        valid = norm_lengths.flatten() > 1e-12
        normals[valid] = normals[valid] / norm_lengths[valid]
        return normals

    def _compute_edge_statistics(self) -> Dict[str, float]:
        edges = set()
        for face in self.faces:
            for i in range(3):
                edge = tuple(sorted([face[i], face[(i + 1) % 3]]))
                edges.add(edge)
        edge_lengths = []
        for e in edges:
            length = np.linalg.norm(self.vertices[e[0]] - self.vertices[e[1]])
            edge_lengths.append(length)
        return {
            'mean': np.mean(edge_lengths) if edge_lengths else 0,
            'std': np.std(edge_lengths) if edge_lengths else 0,
            'min': np.min(edge_lengths) if edge_lengths else 0,
            'max': np.max(edge_lengths) if edge_lengths else 0,
            'count': len(edge_lengths)
        }

    def extract_geometric_features(self) -> Tuple[float, float, np.ndarray, float, float]:
        volume = 0.0
        for face in self.faces:
            v0, v1, v2 = self.vertices[face]
            volume += np.dot(v0, np.cross(v1, v2))
        volume = abs(volume) / 6.0
        surface_area = np.sum(self.face_areas)
        bbox_min = np.min(self.vertices, axis=0)
        bbox_max = np.max(self.vertices, axis=0)
        bounding_box = np.stack([bbox_min, bbox_max], axis=1)
        extents = bbox_max - bbox_min
        L, W, H = sorted(extents, reverse=True)
        aspect_ratios = np.array([L / max(W, 1e-6), W / max(H, 1e-6), L / max(H, 1e-6)])
        compactness = volume / (surface_area ** 1.5 + 1e-10)
        sphere_radius = (3 * volume / (4 * np.pi)) ** (1/3)
        sphere_sa = 4 * np.pi * sphere_radius ** 2
        sphericity = sphere_sa / (surface_area + 1e-10)
        return volume, surface_area, bounding_box, compactness, sphericity

    def extract_curvature_features(self) -> Tuple[float, float, float, float]:
        curvatures = []
        gaussian_curvatures = []
        for i in range(self.n_vertices):
            distances, indices = self.kdtree.query(self.vertices[i], k=20)
            indices = indices[1:]
            if len(indices) < 5:
                continue
            try:
                local_curvs = self._fit_surface_curvature(i, indices)
                if local_curvs is not None:
                    k1, k2 = local_curvs
                    curvatures.append((k1 + k2) / 2)
                    gaussian_curvatures.append(k1 * k2)
            except Exception:
                continue
        if not curvatures:
            return 0.0, 0.0, 0.0, 0.0
        curvatures = np.array(curvatures)
        gaussian_curvatures = np.array(gaussian_curvatures)
        return (
            float(np.mean(np.abs(curvatures))),
            float(np.max(np.abs(curvatures))),
            float(np.var(curvatures)),
            float(np.mean(np.abs(gaussian_curvatures)))
        )

    def _fit_surface_curvature(self, vertex_idx: int, neighbors: np.ndarray) -> Optional[Tuple[float, float]]:
        origin = self.vertices[vertex_idx]
        normal = self.vertex_normals[vertex_idx]
        if abs(normal[0]) > 1e-6:
            tangent1 = np.cross(normal, np.array([1, 0, 0]))
        else:
            tangent1 = np.cross(normal, np.array([0, 1, 0]))
        tangent1 = tangent1 / np.linalg.norm(tangent1)
        tangent2 = np.cross(normal, tangent1)
        local_points = []
        for idx in neighbors:
            point = self.vertices[idx] - origin
            u = np.dot(point, tangent1)
            v = np.dot(point, tangent2)
            w = np.dot(point, normal)
            local_points.append([u, v, w])
        local_points = np.array(local_points)
        try:
            u, v = local_points[:, 0], local_points[:, 1]
            w = local_points[:, 2]
            A = np.column_stack([u**2, u*v, v**2, u, v, np.ones_like(u)])
            coeffs, _, _, _ = np.linalg.lstsq(A, w, rcond=None)
            a, b, c = coeffs[:3]
            shape_operator = np.array([[2*a, b], [b, 2*c]])
            eigenvalues = np.linalg.eigvals(shape_operator)
            return float(np.max(eigenvalues)), float(np.min(eigenvalues))
        except Exception:
            return None

    def extract_topology_features(self) -> Tuple[int, int, int, int, float]:
        adj = self._build_adjacency()
        n_vertices = self.n_vertices
        n_edges = sum(len(v) for v in adj.values()) // 2
        n_faces = self.n_faces
        euler_char = n_vertices - n_edges + n_faces
        genus = max(0, (2 - euler_char) // 2)
        visited = set()
        n_components = 0
        for start in range(n_vertices):
            if start not in visited:
                self._bfs_component(start, adj, visited)
                n_components += 1
        n_boundaries = 0
        edge_vertex_ratio = n_edges / max(n_vertices, 1)
        return euler_char, genus, n_components, n_boundaries, edge_vertex_ratio

    def _build_adjacency(self) -> Dict[int, Set[int]]:
        adj = {i: set() for i in range(self.n_vertices)}
        for face in self.faces:
            for i in range(3):
                adj[face[i]].add(face[(i + 1) % 3])
                adj[face[(i + 1) % 3]].add(face[i])
        return adj

    def _bfs_component(self, start: int, adj: Dict, visited: Set):
        queue = [start]
        while queue:
            node = queue.pop(0)
            if node in visited:
                continue
            visited.add(node)
            queue.extend(adj[node] - visited)

    def extract_context_features(
        self,
        other_components: List[Tuple[np.ndarray, np.ndarray]] = None
    ) -> Tuple[float, np.ndarray, float, float]:
        center = np.mean(self.vertices, axis=0)
        distance_to_origin = float(np.linalg.norm(center))
        bbox_min = np.min(self.vertices, axis=0)
        bbox_max = np.max(self.vertices, axis=0)
        bbox_size = bbox_max - bbox_min
        position = (center - bbox_min) / (bbox_size + 1e-10)
        alignment_score = self._compute_axis_alignment()
        local_density = 0.0
        if other_components:
            bbox_vol = np.prod(bbox_size)
            count_in_bbox = 0
            for other_verts, _ in other_components:
                other_center = np.mean(other_verts, axis=0)
                if np.all(other_center >= bbox_min) and np.all(other_center <= bbox_max):
                    count_in_bbox += 1
            local_density = count_in_bbox / (bbox_vol + 1e-10)
        return distance_to_origin, position, alignment_score, local_density

    def _compute_axis_alignment(self) -> float:
        center = np.mean(self.vertices, axis=0)
        centered = self.vertices - center
        cov = np.dot(centered.T, centered) / self.n_vertices
        eigenvalues, eigenvectors = np.linalg.eig(cov)
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]
        global_axes = np.eye(3)
        alignment = 0.0
        for i in range(3):
            best_dot = max(abs(np.dot(eigenvectors[:, i], global_axes[j])) for j in range(3))
            alignment += best_dot * eigenvalues[i]
        total_eigen = np.sum(eigenvalues)
        if total_eigen > 1e-10:
            alignment = alignment / total_eigen
        return float(alignment)

    def extract_all_features(
        self,
        other_components: List[Tuple[np.ndarray, np.ndarray]] = None
    ) -> ComponentFeatures:
        volume, surface_area, bbox, compactness, sphericity = self.extract_geometric_features()
        mean_curv, max_curv, curv_var, gauss_curv = self.extract_curvature_features()
        euler, genus, n_comp, n_bound, edge_vert_ratio = self.extract_topology_features()
        dist_origin, position, alignment, density = self.extract_context_features(other_components)
        extents = bbox[:, 1] - bbox[:, 0]
        L, W, H = sorted(extents, reverse=True)
        aspect_ratios = np.array([L / max(W, 1e-6), W / max(H, 1e-6), L / max(H, 1e-6)])
        return ComponentFeatures(
            volume=volume,
            surface_area=surface_area,
            bounding_box=bbox,
            aspect_ratios=aspect_ratios,
            compactness=compactness,
            sphericity=sphericity,
            mean_curvature=mean_curv,
            max_curvature=max_curv,
            curvature_variance=curv_var,
            gaussian_curvature_mean=gauss_curv,
            euler_characteristic=euler,
            genus=genus,
            num_connected_components=n_comp,
            num_boundaries=n_bound,
            edge_vertex_ratio=edge_vert_ratio,
            distance_to_origin=dist_origin,
            position_in_assembly=position,
            alignment_with_axes=alignment,
            local_density=density
        )


class MLComponentClassifier:
    """Machine learning classifier for CAD component recognition."""

    FEATURE_IMPORTANCE = {
        'geometric': 0.3,
        'curvature': 0.25,
        'topology': 0.2,
        'context': 0.25
    }

    def __init__(self, model_path: Optional[str] = None):
        self.feature_extractor: Optional[FeatureExtractor] = None
        self.rf_classifier: Optional[RandomForestClassifier] = None
        self.xgb_classifier: Optional[Any] = None
        self.scaler: Optional[StandardScaler] = None
        self.label_encoder: Optional[LabelEncoder] = None
        self.is_trained = False

        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
        else:
            self._init_default_models()

    def _init_default_models(self):
        if HAS_SKLEARN and RandomForestClassifier is not None:
            self.rf_classifier = RandomForestClassifier(
                n_estimators=200,
                max_depth=20,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            )
            self.scaler = StandardScaler()
            self.label_encoder = LabelEncoder()
        else:
            self.rf_classifier = None
            self.scaler = None
            self.label_encoder = None
            if not HAS_SKLEARN:
                warnings.warn("scikit-learn not available. ML training will be disabled.")
        if HAS_XGBOOST:
            try:
                self.xgb_classifier = xgb.XGBClassifier(
                    n_estimators=200,
                    max_depth=10,
                    learning_rate=0.1,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=42,
                    n_jobs=-1,
                    eval_metric='mlogloss'
                )
            except Exception:
                self.xgb_classifier = None
        else:
            self.xgb_classifier = None

    def train(
        self,
        X_train: np.ndarray,
        y_train: List[ComponentType],
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[List[ComponentType]] = None
    ) -> Dict[str, Any]:
        y_encoded = self.label_encoder.fit_transform(y_train)
        X_scaled = self.scaler.fit_transform(X_train)
        results = {}
        self.rf_classifier.fit(X_scaled, y_encoded)
        rf_score = cross_val_score(self.rf_classifier, X_scaled, y_encoded, cv=5)
        results['rf_cv_score'] = float(np.mean(rf_score))
        results['rf_cv_std'] = float(np.std(rf_score))
        if HAS_XGBOOST and self.xgb_classifier is not None:
            self.xgb_classifier.fit(X_scaled, y_encoded)
            xgb_score = cross_val_score(self.xgb_classifier, X_scaled, y_encoded, cv=5)
            results['xgb_cv_score'] = float(np.mean(xgb_score))
            results['xgb_cv_std'] = float(np.std(xgb_score))
        if X_val is not None and y_val is not None:
            X_val_scaled = self.scaler.transform(X_val)
            y_val_encoded = self.label_encoder.transform(y_val)
            results['val_rf_score'] = float(self.rf_classifier.score(X_val_scaled, y_val_encoded))
            if HAS_XGBOOST and self.xgb_classifier is not None:
                results['val_xgb_score'] = float(self.xgb_classifier.score(X_val_scaled, y_val_encoded))
                rf_proba = self.rf_classifier.predict_proba(X_val_scaled)
                xgb_proba = self.xgb_classifier.predict_proba(X_val_scaled)
                ensemble_proba = 0.5 * rf_proba + 0.5 * xgb_proba
            else:
                ensemble_proba = self.rf_classifier.predict_proba(X_val_scaled)
            ensemble_pred = np.argmax(ensemble_proba, axis=1)
            results['ensemble_accuracy'] = float(np.mean(ensemble_pred == y_val_encoded))
        self.is_trained = True
        results['feature_importance'] = self._get_feature_importance()
        return results

    def _get_feature_importance(self) -> Dict[str, float]:
        if not self.is_trained or self.rf_classifier is None:
            return {}
        importances = self.rf_classifier.feature_importances_
        n_geometric = 4 + 6 + 3
        n_curvature = 4
        n_topology = 5
        n_context = 4
        groups = {
            'geometric': np.mean(importances[:n_geometric]),
            'curvature': np.mean(importances[n_geometric:n_geometric+n_curvature]),
            'topology': np.mean(importances[n_geometric+n_curvature:n_geometric+n_curvature+n_topology]),
            'context': np.mean(importances[n_geometric+n_curvature+n_topology:])
        }
        return {k: float(v) for k, v in groups.items()}

    def predict(self, features: ComponentFeatures) -> RecognitionResult:
        if not self.is_trained:
            return RecognitionResult(
                component_type=ComponentType.UNKNOWN,
                confidence=0.0,
                probabilities={},
                features=features,
                alternative_types=[],
                is_high_confidence=False,
                warnings=["Model not trained"]
            )
        X = features.feature_vector.reshape(1, -1)
        X_scaled = self.scaler.transform(X)
        rf_proba = self.rf_classifier.predict_proba(X_scaled)[0]
        if HAS_XGBOOST and self.xgb_classifier is not None:
            xgb_proba = self.xgb_classifier.predict_proba(X_scaled)[0]
            ensemble_proba = 0.5 * rf_proba + 0.5 * xgb_proba
        else:
            ensemble_proba = rf_proba
        top_idx = np.argmax(ensemble_proba)
        top_confidence = float(ensemble_proba[top_idx])
        predicted_type = self.label_encoder.inverse_transform([top_idx])[0]
        try:
            if isinstance(predicted_type, str):
                component_type = ComponentType(predicted_type)
            else:
                component_type = predicted_type
        except ValueError:
            component_type = ComponentType.UNKNOWN
        all_types = self.label_encoder.inverse_transform(range(len(ensemble_proba)))
        probabilities = {
            ComponentType(t) if isinstance(t, str) else t: float(p)
            for t, p in zip(all_types, ensemble_proba)
        }
        sorted_indices = np.argsort(ensemble_proba)[::-1]
        alternatives = []
        for idx in sorted_indices[1:4]:
            alt_type = self.label_encoder.inverse_transform([idx])[0]
            try:
                alt_enum = ComponentType(alt_type) if isinstance(alt_type, str) else alt_type
            except ValueError:
                alt_enum = ComponentType.UNKNOWN
            alternatives.append((alt_enum, float(ensemble_proba[idx])))
        is_high_confidence = top_confidence >= 0.7
        warnings_list = []
        if not is_high_confidence:
            warnings_list.append(f"Low confidence ({top_confidence:.2f}), consider manual review")
        if len(alternatives) > 0 and (top_confidence - alternatives[0][1]) < 0.1:
            warnings_list.append("Ambiguous prediction - top types very close in probability")
        return RecognitionResult(
            component_type=component_type,
            confidence=top_confidence,
            probabilities=probabilities,
            features=features,
            alternative_types=alternatives,
            is_high_confidence=is_high_confidence,
            warnings=warnings_list
        )

    def predict_from_mesh(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        other_components: List[Tuple[np.ndarray, np.ndarray]] = None
    ) -> RecognitionResult:
        extractor = FeatureExtractor(vertices, faces)
        features = extractor.extract_all_features(other_components)
        return self.predict(features)

    def save_model(self, path: str):
        model_data = {
            'rf_classifier': self.rf_classifier,
            'xgb_classifier': self.xgb_classifier,
            'scaler': self.scaler,
            'label_encoder': self.label_encoder,
            'is_trained': self.is_trained
        }
        with open(path, 'wb') as f:
            pickle.dump(model_data, f)

    def load_model(self, path: str):
        with open(path, 'rb') as f:
            model_data = pickle.load(f)
        self.rf_classifier = model_data['rf_classifier']
        self.xgb_classifier = model_data.get('xgb_classifier')
        self.scaler = model_data['scaler']
        self.label_encoder = model_data['label_encoder']
        self.is_trained = model_data['is_trained']


def create_synthetic_training_data(n_samples: int = 1000) -> Tuple[np.ndarray, List[ComponentType]]:
    """Create synthetic training data for component classification."""
    np.random.seed(42)
    X = []
    y = []
    component_definitions = {
        ComponentType.WING_SKIN: {
            'volume': (50, 200), 'surface_area': (100, 400),
            'compactness': (0.01, 0.05), 'sphericity': (0.1, 0.3),
            'aspect_ratio_LW': (3.0, 8.0), 'aspect_ratio_WH': (1.0, 2.0),
            'mean_curvature': (0.01, 0.1), 'euler_char': (2, 10), 'genus': (0, 5)
        },
        ComponentType.WING_RIB: {
            'volume': (5, 30), 'surface_area': (20, 80),
            'compactness': (0.02, 0.08), 'sphericity': (0.15, 0.35),
            'aspect_ratio_LW': (2.0, 5.0), 'aspect_ratio_WH': (0.5, 1.5),
            'mean_curvature': (0.05, 0.2), 'euler_char': (0, 4), 'genus': (0, 2)
        },
        ComponentType.FUSELAGE_SKIN: {
            'volume': (100, 500), 'surface_area': (200, 800),
            'compactness': (0.02, 0.06), 'sphericity': (0.2, 0.4),
            'aspect_ratio_LW': (5.0, 15.0), 'aspect_ratio_WH': (1.0, 1.5),
            'mean_curvature': (0.02, 0.08), 'euler_char': (2, 20), 'genus': (0, 10)
        },
        ComponentType.STRINGER: {
            'volume': (0.5, 5), 'surface_area': (5, 30),
            'compactness': (0.05, 0.15), 'sphericity': (0.3, 0.5),
            'aspect_ratio_LW': (10.0, 50.0), 'aspect_ratio_WH': (0.1, 0.5),
            'mean_curvature': (0.1, 0.5), 'euler_char': (0, 2), 'genus': (0, 1)
        },
        ComponentType.FUSELAGE_BULKHEAD: {
            'volume': (10, 50), 'surface_area': (30, 100),
            'compactness': (0.03, 0.1), 'sphericity': (0.2, 0.4),
            'aspect_ratio_LW': (1.0, 3.0), 'aspect_ratio_WH': (1.0, 3.0),
            'mean_curvature': (0.05, 0.15), 'euler_char': (0, 8), 'genus': (0, 4)
        }
    }
    samples_per_type = n_samples // len(component_definitions)
    for component_type, params in component_definitions.items():
        for _ in range(samples_per_type):
            features = []
            volume = np.random.uniform(*params['volume'])
            surface_area = np.random.uniform(*params['surface_area'])
            compactness = np.random.uniform(*params['compactness'])
            sphericity = np.random.uniform(*params['sphericity'])
            features.extend([volume, surface_area, compactness, sphericity])
            bbox = np.random.uniform(0, 100, 6)
            features.extend(bbox)
            ar_lw = np.random.uniform(*params['aspect_ratio_LW'])
            ar_wh = np.random.uniform(*params['aspect_ratio_WH'])
            ar_lh = ar_lw * ar_wh
            features.extend([ar_lw, ar_wh, ar_lh])
            mean_curv = np.random.uniform(*params['mean_curvature'])
            max_curv = mean_curv * np.random.uniform(1.5, 3.0)
            curv_var = mean_curv * np.random.uniform(0.1, 0.5)
            gauss_curv = mean_curv ** 2 * np.random.uniform(0.8, 1.2)
            features.extend([mean_curv, max_curv, curv_var, gauss_curv])
            euler = np.random.randint(*params['euler_char'])
            genus = np.random.randint(*params['genus'])
            n_comp = 1
            n_bound = 0
            edge_vert = np.random.uniform(1.5, 3.0)
            features.extend([euler, genus, n_comp, n_bound, edge_vert])
            dist_origin = np.random.uniform(0, 1000)
            position = np.random.uniform(0, 1, 3)
            alignment = np.random.uniform(0.5, 1.0)
            density = np.random.uniform(0, 0.01)
            features.extend([dist_origin, alignment, density])
            features.extend(position)
            X.append(features)
            y.append(component_type)
    return np.array(X), y


def train_default_classifier(model_path: Optional[str] = None) -> MLComponentClassifier:
    """Train a classifier with synthetic data."""
    X, y = create_synthetic_training_data(n_samples=2000)
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    classifier = MLComponentClassifier()
    results = classifier.train(X_train, y_train, X_val, y_val)
    print(f"Training Results:")
    print(f"  Random Forest CV Score: {results['rf_cv_score']:.3f} (+/- {results['rf_cv_std']:.3f})")
    if 'xgb_cv_score' in results:
        print(f"  XGBoost CV Score: {results['xgb_cv_score']:.3f} (+/- {results['xgb_cv_std']:.3f})")
    print(f"  Ensemble Val Accuracy: {results['ensemble_accuracy']:.3f}")
    print(f"\nFeature Importance: {results['feature_importance']}")
    if model_path:
        classifier.save_model(model_path)
        print(f"\nModel saved to: {model_path}")
    return classifier


if __name__ == "__main__":
    print("ML Component Classifier")
    print("=" * 50)
    classifier = train_default_classifier()
    print("\n" + "=" * 50)
    print("Feature extraction ready for real CAD data")
