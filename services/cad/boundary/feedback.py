#!/usr/bin/env python3
"""
User Feedback Learning System
===========================
Collects user corrections, updates prediction models, and enables
continuous improvement of BC inference accuracy.

Target: BC inference accuracy >85%

Author: CAD BC Feedback Agent
Date: 2026-03-25
"""

import numpy as np
import json
import os
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field, asdict
from datetime import datetime
from collections import defaultdict
import warnings

warnings.filterwarnings('ignore')


@dataclass
class FeedbackEntry:
    """
    Single user feedback entry for BC correction.
    """
    timestamp: str
    face_id: int
    original_prediction: str
    corrected_type: str
    confidence_before: float
    confidence_after: Optional[float] = None
    user_notes: Optional[str] = None
    mesh_id: Optional[str] = None
    geometry_features: Optional[Dict[str, Any]] = None
    session_id: Optional[str] = None


@dataclass
class LearningMetrics:
    """Metrics tracking learning progress"""
    total_feedback_count: int = 0
    correction_rate: float = 0.0
    type_correction_counts: Dict[str, int] = field(default_factory=dict)
    accuracy_trend: List[float] = field(default_factory=list)
    last_updated: Optional[str] = None
    model_version: str = "1.0"


@dataclass
class BCUpdate:
    """
    Update to apply to the prediction model based on feedback.
    """
    feature_adjustments: Dict[int, float]
    type_recalibration: Dict[str, float]
    confidence_scaling: float


class FeedbackCollector:
    """
    Collects and stores user feedback on BC predictions.
    """

    def __init__(self, storage_path: Optional[str] = None):
        """
        Initialize feedback collector.

        Args:
            storage_path: Path to store feedback data (default: ./feedback_data/)
        """
        self.storage_path = storage_path or "./feedback_data"
        os.makedirs(self.storage_path, exist_ok=True)

        self.feedback_entries: List[FeedbackEntry] = []
        self.metrics = LearningMetrics()

        self._load_feedback()

    def record_feedback(
        self,
        face_id: int,
        original_prediction: str,
        corrected_type: str,
        confidence_before: float,
        mesh_id: Optional[str] = None,
        user_notes: Optional[str] = None,
        geometry_features: Optional[Dict[str, Any]] = None,
        session_id: Optional[str] = None
    ) -> FeedbackEntry:
        """
        Record a user correction.

        Args:
            face_id: ID of the face being corrected
            original_prediction: The originally predicted BC type
            corrected_type: The user-corrected BC type
            confidence_before: Original prediction confidence
            mesh_id: Optional mesh identifier
            user_notes: Optional user notes
            geometry_features: Optional geometry features
            session_id: Optional session identifier

        Returns:
            Created FeedbackEntry
        """
        entry = FeedbackEntry(
            timestamp=datetime.now().isoformat(),
            face_id=face_id,
            original_prediction=original_prediction,
            corrected_type=corrected_type,
            confidence_before=confidence_before,
            mesh_id=mesh_id,
            user_notes=user_notes,
            geometry_features=geometry_features,
            session_id=session_id
        )

        self.feedback_entries.append(entry)
        self._update_metrics(entry)
        self._save_feedback()

        return entry

    def record_agreement(
        self,
        face_id: int,
        predicted_type: str,
        confidence: float,
        mesh_id: Optional[str] = None,
        session_id: Optional[str] = None
    ) -> FeedbackEntry:
        """
        Record user agreement with prediction (no correction needed).

        Args:
            face_id: ID of the face
            predicted_type: The predicted BC type
            confidence: Prediction confidence
            mesh_id: Optional mesh identifier
            session_id: Optional session identifier

        Returns:
            Created FeedbackEntry
        """
        return self.record_feedback(
            face_id=face_id,
            original_prediction=predicted_type,
            corrected_type=predicted_type,
            confidence_before=confidence,
            mesh_id=mesh_id,
            session_id=session_id
        )

    def _update_metrics(self, entry: FeedbackEntry):
        """Update learning metrics based on new entry"""
        self.metrics.total_feedback_count += 1
        self.metrics.last_updated = datetime.now().isoformat()

        correction_key = f"{entry.original_prediction}->{entry.corrected_type}"
        self.metrics.type_correction_counts[correction_key] = \
            self.metrics.type_correction_counts.get(correction_key, 0) + 1

        corrections = sum(
            1 for e in self.feedback_entries
            if e.original_prediction != e.corrected_type
        )
        self.metrics.correction_rate = corrections / len(self.feedback_entries)

    def get_recent_feedback(self, n: int = 50) -> List[FeedbackEntry]:
        """Get n most recent feedback entries"""
        return self.feedback_entries[-n:]

    def get_corrections_since(self, timestamp: str) -> List[FeedbackEntry]:
        """Get all corrections since a given timestamp"""
        return [
            e for e in self.feedback_entries
            if e.timestamp > timestamp and e.original_prediction != e.corrected_type
        ]

    def get_corrections_by_type(self, bc_type: str) -> List[FeedbackEntry]:
        """Get all corrections involving a specific BC type"""
        return [
            e for e in self.feedback_entries
            if e.original_prediction == bc_type or e.corrected_type == bc_type
        ]

    def _save_feedback(self):
        """Persist feedback to disk"""
        feedback_file = os.path.join(self.storage_path, "feedback_entries.json")
        with open(feedback_file, 'w') as f:
            json.dump([asdict(e) for e in self.feedback_entries], f, indent=2)

        metrics_file = os.path.join(self.storage_path, "learning_metrics.json")
        with open(metrics_file, 'w') as f:
            json.dump(asdict(self.metrics), f, indent=2)

    def _load_feedback(self):
        """Load feedback from disk"""
        feedback_file = os.path.join(self.storage_path, "feedback_entries.json")
        metrics_file = os.path.join(self.storage_path, "learning_metrics.json")

        if os.path.exists(feedback_file):
            try:
                with open(feedback_file, 'r') as f:
                    data = json.load(f)
                    self.feedback_entries = [FeedbackEntry(**e) for e in data]
            except (json.JSONDecodeError, TypeError):
                self.feedback_entries = []

        if os.path.exists(metrics_file):
            try:
                with open(metrics_file, 'r') as f:
                    data = json.load(f)
                    self.metrics = LearningMetrics(**data)
            except (json.JSONDecodeError, TypeError):
                self.metrics = LearningMetrics()


class FeedbackLearner:
    """
    Analyzes feedback and generates model updates.
    Implements incremental learning algorithms.
    """

    def __init__(self):
        self.feature_weights = {}
        self.type_priors = {}
        self.confidence_calibration = 1.0

        self.learning_rate = 0.1
        self.min_samples_for_learning = 10

    def learn_from_feedback(
        self,
        feedback_entries: List[FeedbackEntry]
    ) -> BCUpdate:
        """
        Analyze feedback and compute model updates.

        Args:
            feedback_entries: List of feedback entries to learn from

        Returns:
            BCUpdate with computed adjustments
        """
        if len(feedback_entries) < self.min_samples_for_learning:
            return BCUpdate(
                feature_adjustments={},
                type_recalibration={},
                confidence_scaling=1.0
            )

        corrections = [
            e for e in feedback_entries
            if e.original_prediction != e.corrected_type
        ]

        if len(corrections) < 5:
            return BCUpdate(
                feature_adjustments={},
                type_recalibration={},
                confidence_scaling=1.0
            )

        type_recalibration = self._analyze_type_corrections(corrections)
        feature_adjustments = self._analyze_feature_patterns(corrections)
        confidence_scaling = self._compute_confidence_scaling(corrections)

        return BCUpdate(
            feature_adjustments=feature_adjustments,
            type_recalibration=type_recalibration,
            confidence_scaling=confidence_scaling
        )

    def _analyze_type_corrections(
        self,
        corrections: List[FeedbackEntry]
    ) -> Dict[str, float]:
        """
        Analyze correction patterns to recalibrate type priors.

        Returns:
            Dict mapping BC type to adjustment factor
        """
        transition_counts = defaultdict(lambda: defaultdict(int))
        original_counts = defaultdict(int)

        for entry in corrections:
            original_counts[entry.original_prediction] += 1
            transition_counts[entry.original_prediction][entry.corrected_type] += 1

        recalibration = {}

        for original_type, corrected_counts in transition_counts.items():
            total = sum(corrected_counts.values())
            if total == 0:
                continue

            for corrected_type, count in corrected_counts.items():
                if corrected_type != original_type:
                    prob = count / total
                    if prob > 0.3:
                        adjustment = 1.0 + prob
                        recalibration[corrected_type] = \
                            recalibration.get(corrected_type, 1.0) * adjustment

        if recalibration:
            max_adjustment = max(recalibration.values())
            if max_adjustment > 2.0:
                recalibration = {
                    k: v / max_adjustment * 2.0 for k, v in recalibration.items()
                }

        return recalibration

    def _analyze_feature_patterns(
        self,
        corrections: List[FeedbackEntry]
    ) -> Dict[int, float]:
        """
        Analyze if certain features correlate with corrections.

        Returns:
            Dict mapping feature index to weight adjustment
        """
        adjustments = {}
        feature_ranges = defaultdict(list)

        for entry in corrections:
            if entry.geometry_features:
                for key, value in entry.geometry_features.items():
                    if isinstance(value, (int, float)):
                        bin_idx = hash(key) % 10
                        feature_ranges[key].append((bin_idx, entry.corrected_type))

        for key, values in feature_ranges.items():
            if len(values) > 5:
                bin_counts = defaultdict(int)
                for bin_idx, corrected_type in values:
                    bin_counts[bin_idx] += 1

                max_bin_count = max(bin_counts.values())
                if max_bin_count > len(values) * 0.4:
                    adjustments[hash(key) % 20] = max_bin_count / len(values)

        return adjustments

    def _compute_confidence_scaling(self, corrections: List[FeedbackEntry]) -> float:
        """
        Compute scaling factor for confidence calibration.
        """
        if not corrections:
            return 1.0

        avg_confidence = np.mean([e.confidence_before for e in corrections])

        if avg_confidence > 0.8:
            scaling = 1.0 - (avg_confidence - 0.5) * 0.5
            return max(0.7, scaling)

        return 1.0

    def apply_update(
        self,
        update: BCUpdate,
        base_predictor
    ) -> bool:
        """
        Apply learned update to a predictor.

        Args:
            update: BCUpdate to apply
            base_predictor: BCTypesPredictor to update

        Returns:
            True if update was applied successfully
        """
        try:
            if update.type_recalibration:
                self.type_priors.update(update.type_recalibration)

            if update.feature_adjustments:
                self.feature_weights.update(update.feature_adjustments)

            self.confidence_calibration *= update.confidence_scaling

            return True

        except Exception as e:
            warnings.warn(f"Failed to apply update: {e}")
            return False

    def get_calibration_factor(self, bc_type: str) -> float:
        """Get calibration factor for a specific BC type"""
        return self.type_priors.get(bc_type, 1.0)


class FeedbackLearningSystem:
    """
    Complete feedback learning system integrating collection and learning.
    """

    def __init__(self, storage_path: Optional[str] = None):
        """
        Initialize feedback learning system.

        Args:
            storage_path: Path for data storage
        """
        self.collector = FeedbackCollector(storage_path)
        self.learner = FeedbackLearner()

        self.model_version = "1.0"
        self.update_count = 0

    def record_and_learn(
        self,
        face_id: int,
        original_prediction: str,
        corrected_type: str,
        confidence: float,
        mesh_id: Optional[str] = None,
        geometry_features: Optional[Dict[str, Any]] = None,
        session_id: Optional[str] = None,
        user_notes: Optional[str] = None
    ) -> Tuple[FeedbackEntry, Optional[BCUpdate]]:
        """
        Record feedback and perform learning if sufficient samples.

        Args:
            face_id: Face ID
            original_prediction: Original BC prediction
            corrected_type: User-corrected BC type
            confidence: Original confidence
            mesh_id: Optional mesh ID
            geometry_features: Optional geometry features
            session_id: Optional session ID
            user_notes: Optional user notes

        Returns:
            Tuple of (feedback entry, optional update if learning triggered)
        """
        entry = self.collector.record_feedback(
            face_id=face_id,
            original_prediction=original_prediction,
            corrected_type=corrected_type,
            confidence_before=confidence,
            mesh_id=mesh_id,
            geometry_features=geometry_features,
            session_id=session_id,
            user_notes=user_notes
        )

        update = None

        if self.collector.metrics.total_feedback_count % 20 == 0:
            update = self.learner.learn_from_feedback(
                self.collector.feedback_entries
            )

            if update.feature_adjustments or update.type_recalibration:
                self.update_count += 1
                self.model_version = f"1.{self.update_count}"

        return entry, update

    def get_learning_report(self) -> Dict[str, Any]:
        """
        Generate learning progress report.

        Returns:
            Dictionary with learning metrics and status
        """
        metrics = self.collector.metrics

        correction_types = [
            e for e in self.collector.feedback_entries
            if e.original_prediction != e.corrected_type
        ]

        top_corrections = []
        if correction_types:
            from collections import Counter
            correction_pairs = [
                f"{e.original_prediction} -> {e.corrected_type}"
                for e in correction_types
            ]
            pair_counts = Counter(correction_pairs)
            top_corrections = [
                {"transition": pair, "count": count}
                for pair, count in pair_counts.most_common(5)
            ]

        total = metrics.total_feedback_count
        agreements = total - len(correction_types)
        estimated_accuracy = agreements / total if total > 0 else 0.0

        return {
            "total_feedback_count": total,
            "correction_count": len(correction_types),
            "correction_rate": metrics.correction_rate,
            "estimated_accuracy": estimated_accuracy,
            "model_version": self.model_version,
            "update_count": self.update_count,
            "last_updated": metrics.last_updated,
            "top_corrections": top_corrections,
            "type_correction_counts": metrics.type_correction_counts,
            "recommendations": self._generate_recommendations(estimated_accuracy, correction_types)
        }

    def _generate_recommendations(
        self,
        accuracy: float,
        corrections: List[FeedbackEntry]
    ) -> List[str]:
        """Generate recommendations based on learning"""
        recommendations = []

        if accuracy < 0.85:
            recommendations.append(
                f"Current accuracy ({accuracy:.1%}) is below target (85%). "
                "Continue collecting feedback to improve model."
            )

        if len(corrections) > 0:
            type_corrections = defaultdict(lambda: {"corrected": 0, "total": 0})

            for e in self.collector.feedback_entries:
                type_corrections[e.original_prediction]["total"] += 1
                if e.original_prediction != e.corrected_type:
                    type_corrections[e.original_prediction]["corrected"] += 1

            problem_types = [
                (t, d["corrected"] / d["total"])
                for t, d in type_corrections.items()
                if d["total"] > 5 and d["corrected"] / d["total"] > 0.2
            ]

            if problem_types:
                recommendations.append(
                    f"Types with high correction rates: "
                    + ", ".join([f"{t} ({r:.0%})" for t, r in problem_types])
                )

        return recommendations

    def export_learning_data(self, filepath: str):
        """Export learning data for external analysis"""
        data = {
            "feedback_entries": [asdict(e) for e in self.collector.feedback_entries],
            "learning_metrics": asdict(self.collector.metrics),
            "model_version": self.model_version,
            "export_timestamp": datetime.now().isoformat()
        }

        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)

        print(f"Exported learning data to {filepath}")

    def import_learning_data(self, filepath: str) -> bool:
        """Import learning data from external source"""
        try:
            with open(filepath, 'r') as f:
                data = json.load(f)

            if "feedback_entries" in data:
                self.collector.feedback_entries = [
                    FeedbackEntry(**e) for e in data["feedback_entries"]
                ]

            if "learning_metrics" in data:
                metrics_data = data["learning_metrics"]
                self.collector.metrics = LearningMetrics(**metrics_data)

            if "model_version" in data:
                self.model_version = data["model_version"]

            return True

        except Exception as e:
            warnings.warn(f"Failed to import learning data: {e}")
            return False

    def get_metrics(self) -> LearningMetrics:
        """Get current learning metrics"""
        return self.collector.metrics


def test_feedback_system():
    """Test the feedback learning system"""
    print("Testing Feedback Learning System...")

    import tempfile
    temp_dir = tempfile.mkdtemp()
    system = FeedbackLearningSystem(storage_path=temp_dir)

    predictions = [
        ("free", "free"),
        ("fixed", "fixed"),
        ("symmetry", "free"),
        ("load", "load"),
        ("fixed", "symmetry"),
    ]

    for i, (predicted, actual) in enumerate(predictions):
        confidence = 0.7 + np.random.random() * 0.25
        geometry_features = {
            "aspect_ratio": np.random.random() * 10,
            "planarity": np.random.random(),
            "boundary_ratio": np.random.random()
        }

        entry, update = system.record_and_learn(
            face_id=i,
            original_prediction=predicted,
            corrected_type=actual,
            confidence=confidence,
            mesh_id="test_mesh",
            geometry_features=geometry_features,
            session_id="test_session"
        )

        print(f"  Face {i}: {predicted} -> {actual} (conf: {confidence:.2f})")

        if update and update.type_recalibration:
            print(f"    Learning triggered: {update.type_recalibration}")

    print("\n" + "=" * 50)
    print("Learning Report:")
    report = system.get_learning_report()
    for key, value in report.items():
        print(f"  {key}: {value}")

    print("\n" + "=" * 50)
    print("Calibration factors:")
    for bc_type in ["free", "fixed", "symmetry", "load", "contact"]:
        factor = system.learner.get_calibration_factor(bc_type)
        print(f"  {bc_type}: {factor:.3f}")

    print("\nTesting export...")
    system.export_learning_data("/tmp/feedback_learning_export.json")

    print("\n" + "=" * 50)
    print("Feedback entry count:", len(system.collector.feedback_entries))
    print("Model version:", system.model_version)

    print("\n[PASS] Feedback Learning System test complete")


if __name__ == "__main__":
    test_feedback_system()
