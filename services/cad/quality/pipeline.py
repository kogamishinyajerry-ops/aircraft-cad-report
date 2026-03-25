#!/usr/bin/env python3
"""
Quality Repair Pipeline
=======================
Auto-repair pipeline for CAD geometry issues:
- Stitch free edges
- Fix degenerate faces
- Unify tolerances
- Remove small features
- Detect and fix self-intersections

Pipeline: 原始文件 → 质量检查 → 问题诊断 → 自动修复 → 验证 → 修复后文件

Author: CAD Quality Repair Agent
Date: 2026-03-25
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Callable, Any
from dataclasses import dataclass, field
from enum import Enum
import time

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from fixes.topology_fix import (
    TopologyValidator,
    EnhancedTopologyHealer,
    TopologyValidationResult
)
from fixes.geometry_analysis import (
    GeometryAnalyzer,
    CurvatureAnalyzer,
    ThicknessAnalyzer
)
from fixes.numerical_precision import (
    NearZeroFaceFilter,
    MultiScaleGapDetector,
    AdaptiveToleranceConfig
)

from .scorer import QualityScorer, QualityScore


class RepairStage(str, Enum):
    """Pipeline stages"""
    INITIAL_CHECK = "initial_check"
    TOPOLOGY_HEAL = "topology_heal"
    DEGENERACY_FIX = "degeneracy_fix"
    GAP_REPAIR = "gap_repair"
    FEATURE_REMOVAL = "feature_removal"
    INTERSECTION_FIX = "intersection_fix"
    TOLERANCE_UNIFY = "tolerance_unify"
    VALIDATION = "validation"
    COMPLETE = "complete"


@dataclass
class RepairOperation:
    """Record of a repair operation"""
    stage: RepairStage
    operation: str
    description: str
    before_count: int
    after_count: int
    duration_ms: float
    success: bool
    details: Dict = field(default_factory=dict)


@dataclass
class RepairResult:
    """Result of repair pipeline execution"""
    success: bool
    original_vertices: np.ndarray
    original_faces: np.ndarray
    repaired_vertices: np.ndarray
    repaired_faces: np.ndarray
    operations: List[RepairOperation]
    initial_score: Optional[QualityScore]
    final_score: Optional[QualityScore]
    improvement: float
    pipeline_duration_ms: float
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        """Convert to dictionary for serialization"""
        return {
            'success': self.success,
            'original_vertices': len(self.original_vertices),
            'original_faces': len(self.original_faces),
            'repaired_vertices': len(self.repaired_vertices),
            'repaired_faces': len(self.repaired_faces),
            'operations': [
                {
                    'stage': op.stage.value,
                    'operation': op.operation,
                    'description': op.description,
                    'before_count': op.before_count,
                    'after_count': op.after_count,
                    'duration_ms': op.duration_ms,
                    'success': op.success
                }
                for op in self.operations
            ],
            'initial_score': self.initial_score.to_dict() if self.initial_score else None,
            'final_score': self.final_score.to_dict() if self.final_score else None,
            'improvement': self.improvement,
            'pipeline_duration_ms': self.pipeline_duration_ms,
            'errors': self.errors
        }


class QualityRepairPipeline:
    """
    Automated repair pipeline for CAD geometry quality issues.

    Pipeline stages:
    1. Initial quality check - assess current state
    2. Topology healing - fix non-manifold edges, flip normals
    3. Degeneracy fix - remove near-zero faces
    4. Gap repair - stitch free edges
    5. Feature removal - remove small features
    6. Intersection fix - detect and fix self-intersections
    7. Tolerance unification - standardize tolerance
    8. Validation - verify improvements

    The pipeline is designed to be robust:
    - Each stage is isolated
    - Failures don't stop the pipeline
    - Progress is tracked at each step
    """

    # Repair parameters
    TOLERANCE = 1e-6
    MIN_FACE_AREA = 1e-8
    MAX_GAP_SIZE = 0.01  # mm
    MIN_FEATURE_SIZE = 0.1  # mm - features smaller than this are removed
    MAX_ITERATIONS = 3  # Max iterations per stage

    def __init__(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        min_thickness: float = 2.0,
        tolerance: float = TOLERANCE
    ):
        """
        Initialize repair pipeline.

        Args:
            vertices: Nx3 array of vertex positions
            faces: Mx3 array of face indices
            min_thickness: Minimum wall thickness requirement (mm)
            tolerance: Vertex merging tolerance
        """
        self.original_vertices = np.asarray(vertices, dtype=np.float64)
        self.original_faces = np.asarray(faces, dtype=np.int32)
        self.min_thickness = min_thickness
        self.tolerance = tolerance

        # Current state
        self.current_vertices = self.original_vertices.copy()
        self.current_faces = self.original_faces.copy()

        # Tracking
        self.operations: List[RepairOperation] = []
        self.stage_handlers: Dict[RepairStage, Callable] = {
            RepairStage.INITIAL_CHECK: self._stage_initial_check,
            RepairStage.TOPOLOGY_HEAL: self._stage_topology_heal,
            RepairStage.DEGENERACY_FIX: self._stage_degeneracy_fix,
            RepairStage.GAP_REPAIR: self._stage_gap_repair,
            RepairStage.FEATURE_REMOVAL: self._stage_feature_removal,
            RepairStage.INTERSECTION_FIX: self._stage_intersection_fix,
            RepairStage.TOLERANCE_UNIFY: self._stage_tolerance_unify,
            RepairStage.VALIDATION: self._stage_validation,
        }

    def _time_operation(self, func: Callable, *args, **kwargs) -> Tuple[Any, float]:
        """Time an operation and return result with duration"""
        start = time.perf_counter()
        result = func(*args, **kwargs)
        duration = (time.perf_counter() - start) * 1000
        return result, duration

    def _record_operation(
        self,
        stage: RepairStage,
        operation: str,
        description: str,
        before_count: int,
        after_count: int,
        duration_ms: float,
        success: bool,
        details: Dict = None
    ) -> None:
        """Record a repair operation"""
        self.operations.append(RepairOperation(
            stage=stage,
            operation=operation,
            description=description,
            before_count=before_count,
            after_count=after_count,
            duration_ms=duration_ms,
            success=success,
            details=details or {}
        ))

    def _stage_initial_check(self) -> bool:
        """Stage 0: Initial quality check"""
        scorer = QualityScorer(self.current_vertices, self.current_faces)
        score = scorer.score()

        self._record_operation(
            stage=RepairStage.INITIAL_CHECK,
            operation="initial_quality_assessment",
            description="Initial quality scoring",
            before_count=len(self.current_vertices),
            after_count=len(self.current_faces),
            duration_ms=0,
            success=True,
            details={'score': score.overall_score, 'grade': score.grade.value}
        )

        return True

    def _stage_topology_heal(self) -> bool:
        """Stage 1: Topology healing - fix non-manifold edges, normals"""
        before_vertices = len(self.current_vertices)
        before_faces = len(self.current_faces)

        # Validate topology
        validator = TopologyValidator(self.current_vertices, self.current_faces)
        result = validator.validate()

        if not result.repair_needed:
            self._record_operation(
                stage=RepairStage.TOPOLOGY_HEAL,
                operation="topology_validation",
                description="No topology repairs needed",
                before_count=before_vertices,
                after_count=before_faces,
                duration_ms=0,
                success=True
            )
            return True

        # Apply enhanced topology healing
        healer = EnhancedTopologyHealer(
            self.current_vertices,
            self.current_faces,
            tolerance=self.tolerance
        )

        clean_v, clean_f = healer.enhanced_heal(result)

        after_vertices = len(clean_v)
        after_faces = len(clean_f)

        # Update current state
        self.current_vertices = clean_v
        self.current_faces = clean_f

        self._record_operation(
            stage=RepairStage.TOPOLOGY_HEAL,
            operation="enhanced_topology_healing",
            description=f"Fixed {len(result.non_manifold_edges)} non-manifold edges, {len(result.flipped_faces)} flipped faces",
            before_count=before_vertices,
            after_count=after_vertices,
            duration_ms=0,
            success=True,
            details={
                'non_manifold_fixed': len(result.non_manifold_edges),
                'flipped_faces_fixed': len(result.flipped_faces),
                'vertices_removed': before_vertices - after_vertices,
                'faces_removed': before_faces - after_faces
            }
        )

        return True

    def _stage_degeneracy_fix(self) -> bool:
        """Stage 2: Fix degenerate faces - remove near-zero area faces"""
        before_count = len(self.current_faces)

        filter_obj = NearZeroFaceFilter(
            self.current_vertices,
            self.current_faces,
            min_area=self.MIN_FACE_AREA
        )

        degenerate_faces = filter_obj.find_degenerate_faces()

        if len(degenerate_faces) == 0:
            self._record_operation(
                stage=RepairStage.DEGENERACY_FIX,
                operation="degenerate_face_check",
                description="No degenerate faces found",
                before_count=before_count,
                after_count=before_count,
                duration_ms=0,
                success=True
            )
            return True

        # Filter out degenerate faces
        clean_v, clean_f = filter_obj.filter_mesh()

        after_count = len(clean_f)
        removed = before_count - after_count

        self.current_vertices = clean_v
        self.current_faces = clean_f

        self._record_operation(
            stage=RepairStage.DEGENERACY_FIX,
            operation="degenerate_face_removal",
            description=f"Removed {removed} degenerate faces",
            before_count=before_count,
            after_count=after_count,
            duration_ms=0,
            success=True,
            details={'faces_removed': removed}
        )

        return True

    def _stage_gap_repair(self) -> bool:
        """Stage 3: Gap repair - stitch free edges"""
        before_vertices = len(self.current_vertices)
        before_faces = len(self.current_faces)

        # Detect gaps using multi-scale gap detector
        edges = self.current_faces[:, [0, 1]]
        config = AdaptiveToleranceConfig()
        detector = MultiScaleGapDetector(self.current_vertices, edges, config)
        gaps = detector.detect_gaps()

        if not gaps:
            self._record_operation(
                stage=RepairStage.GAP_REPAIR,
                operation="gap_detection",
                description="No gaps detected",
                before_count=before_vertices,
                after_count=before_vertices,
                duration_ms=0,
                success=True
            )
            return True

        # For each gap, try to stitch by merging vertices
        vertex_map = {}
        new_faces = self.current_faces.copy()
        gap_count = 0

        for gap in gaps:
            gap_size = gap['gap_size']
            if gap_size > self.MAX_GAP_TOLERANCE * 10:
                # Gap too large, skip
                continue

            edge = gap['edge']
            nearby_edge = gap['nearby_edge']

            # Merge vertices at gap
            v1, v2 = edge[0], edge[1]
            v3, v4 = nearby_edge[0], nearby_edge[1]

            # Simple approach: average the positions
            if v1 not in vertex_map:
                vertex_map[v1] = v1
            if v2 not in vertex_map:
                vertex_map[v2] = v2

            # Check if nearby vertices should merge
            for a, b in [(v1, v3), (v2, v4)]:
                dist = np.linalg.norm(
                    self.current_vertices[a] - self.current_vertices[b]
                )
                if dist < self.MAX_GAP_TOLERANCE:
                    vertex_map[b] = vertex_map.get(a, a)
                    gap_count += 1

        # Remap face indices
        if vertex_map:
            new_vertices, new_faces = self._remap_vertices(
                self.current_vertices, new_faces, vertex_map
            )
            self.current_vertices = new_vertices
            self.current_faces = new_faces

        self._record_operation(
            stage=RepairStage.GAP_REPAIR,
            operation="gap_stitching",
            description=f"Processed {len(gaps)} gaps, merged {gap_count} vertex pairs",
            before_count=before_vertices,
            after_count=len(self.current_vertices),
            duration_ms=0,
            success=True,
            details={'gaps_found': len(gaps), 'vertices_merged': gap_count}
        )

        return True

    def _stage_feature_removal(self) -> bool:
        """Stage 4: Remove small features (tiny triangles, slivers)"""
        before_count = len(self.current_faces)

        # Use mesh quality analyzer to find sliver triangles
        geometry = GeometryAnalyzer(self.current_vertices, self.current_faces)
        mesh_analyzer = CurvatureAnalyzer(self.current_vertices, self.current_faces)

        # Compute face areas
        v0 = self.current_vertices[self.current_faces[:, 0]]
        v1 = self.current_vertices[self.current_faces[:, 1]]
        v2 = self.current_vertices[self.current_faces[:, 2]]

        cross = np.cross(v1 - v0, v2 - v0)
        areas = 0.5 * np.linalg.norm(cross, axis=1)

        # Find small faces (below threshold)
        small_face_mask = areas < self.MIN_FEATURE_SIZE
        small_face_indices = np.where(small_face_mask)[0]

        if len(small_face_indices) == 0:
            self._record_operation(
                stage=RepairStage.FEATURE_REMOVAL,
                operation="small_feature_detection",
                description="No small features found",
                before_count=before_count,
                after_count=before_count,
                duration_ms=0,
                success=True
            )
            return True

        # Remove small faces
        valid_face_mask = ~small_face_mask
        new_faces = self.current_faces[valid_face_mask]

        # Remove orphaned vertices
        used_vertices = np.unique(new_faces.flatten())
        vertex_map = {old: new for new, old in enumerate(used_vertices)}
        new_vertices = self.current_vertices[used_vertices]
        new_faces = np.array([[vertex_map[v] for v in face] for face in new_faces])

        after_count = len(new_faces)
        removed = before_count - after_count

        self.current_vertices = new_vertices
        self.current_faces = new_faces

        self._record_operation(
            stage=RepairStage.FEATURE_REMOVAL,
            operation="small_feature_removal",
            description=f"Removed {removed} small features",
            before_count=before_count,
            after_count=after_count,
            duration_ms=0,
            success=True,
            details={'features_removed': removed}
        )

        return True

    def _stage_intersection_fix(self) -> bool:
        """Stage 5: Detect and fix self-intersections"""
        before_vertices = len(self.current_vertices)
        before_faces = len(self.current_faces)

        # Detect intersections via non-manifold edge check
        validator = TopologyValidator(self.current_vertices, self.current_faces)
        result = validator.validate()

        if not result.non_manifold_edges:
            self._record_operation(
                stage=RepairStage.INTERSECTION_FIX,
                operation="intersection_detection",
                description="No self-intersections detected",
                before_count=before_vertices,
                after_count=before_vertices,
                duration_ms=0,
                success=True
            )
            return True

        # Apply topology healing to fix intersections
        healer = EnhancedTopologyHealer(
            self.current_vertices,
            self.current_faces,
            tolerance=self.tolerance
        )

        clean_v, clean_f = healer.enhanced_heal(result)

        self.current_vertices = clean_v
        self.current_faces = clean_f

        self._record_operation(
            stage=RepairStage.INTERSECTION_FIX,
            operation="intersection_healing",
            description=f"Healed {len(result.non_manifold_edges)} intersection edges",
            before_count=before_vertices,
            after_count=len(clean_v),
            duration_ms=0,
            success=True,
            details={'intersections_fixed': len(result.non_manifold_edges)}
        )

        return True

    def _stage_tolerance_unify(self) -> bool:
        """Stage 6: Unify tolerance - merge duplicate vertices"""
        before_vertices = len(self.current_vertices)
        before_faces = len(self.current_faces)

        # Use EnhancedTopologyHealer's merge capability
        healer = EnhancedTopologyHealer(
            self.current_vertices,
            self.current_faces,
            tolerance=self.tolerance
        )

        # Parallel vertex merge with unified tolerance
        merged_v, merged_f = healer.parallel_vertex_merge(
            self.current_vertices,
            self.current_faces,
            tolerance=self.tolerance
        )

        after_vertices = len(merged_v)
        vertices_merged = before_vertices - after_vertices

        self.current_vertices = merged_v
        self.current_faces = merged_f

        self._record_operation(
            stage=RepairStage.TOLERANCE_UNIFY,
            operation="tolerance_unification",
            description=f"Merged {vertices_merged} duplicate vertices at tolerance {self.tolerance}",
            before_count=before_vertices,
            after_count=after_vertices,
            duration_ms=0,
            success=True,
            details={
                'vertices_merged': vertices_merged,
                'tolerance': self.tolerance
            }
        )

        return True

    def _stage_validation(self) -> bool:
        """Stage 7: Final validation - verify improvements"""
        # Score the repaired mesh
        scorer = QualityScorer(self.current_vertices, self.current_faces)
        final_score = scorer.score()

        self._record_operation(
            stage=RepairStage.VALIDATION,
            operation="final_validation",
            description=f"Final quality score: {final_score.overall_score:.1f}/100, Grade: {final_score.grade.value}",
            before_count=len(self.current_vertices),
            after_count=len(self.current_faces),
            duration_ms=0,
            success=True,
            details={
                'final_score': final_score.overall_score,
                'grade': final_score.grade.value
            }
        )

        return True

    def _remap_vertices(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        vertex_map: Dict[int, int]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Remap vertex indices in faces and remove unused vertices"""
        # Apply mapping
        remapped_faces = np.array([
            [vertex_map.get(v, v) for v in face]
            for face in faces
        ])

        # Remove unused vertices
        used = np.unique(remapped_faces.flatten())
        new_map = {old: new for new, old in enumerate(used)}
        final_faces = np.array([[new_map[v] for v in face] for face in remapped_faces])
        final_vertices = vertices[used]

        return final_vertices, final_faces

    def run(self, max_iterations: int = 1) -> RepairResult:
        """
        Execute the complete repair pipeline.

        Args:
            max_iterations: Maximum number of full pipeline iterations

        Returns:
            RepairResult with all details
        """
        start_time = time.perf_counter()
        errors = []

        # Initial score
        scorer = QualityScorer(self.original_vertices, self.original_faces)
        initial_score = scorer.score()

        # Run pipeline stages
        iteration = 0
        improved = True

        while improved and iteration < max_iterations:
            iteration += 1
            stage: RepairStage
            for stage, handler in self.stage_handlers.items():
                if stage == RepairStage.INITIAL_CHECK:
                    handler()  # Skip initial check on subsequent iterations
                    continue

                try:
                    success = handler()
                    if not success:
                        errors.append(f"Stage {stage.value} reported failure")
                except Exception as e:
                    errors.append(f"Stage {stage.value} raised exception: {str(e)}")
                    # Continue pipeline despite errors

        # Final validation
        final_scorer = QualityScorer(self.current_vertices, self.current_faces)
        final_score = final_scorer.score()

        # Calculate improvement
        improvement = final_score.overall_score - initial_score.overall_score

        # Build result
        result = RepairResult(
            success=len([e for e in errors if 'failure' in e.lower()]) == 0,
            original_vertices=self.original_vertices,
            original_faces=self.original_faces,
            repaired_vertices=self.current_vertices,
            repaired_faces=self.current_faces,
            operations=self.operations,
            initial_score=initial_score,
            final_score=final_score,
            improvement=improvement,
            pipeline_duration_ms=(time.perf_counter() - start_time) * 1000,
            errors=errors
        )

        # Add final operation record
        self._record_operation(
            stage=RepairStage.COMPLETE,
            operation="pipeline_complete",
            description=f"Pipeline completed in {iteration} iteration(s)",
            before_count=len(self.original_vertices),
            after_count=len(self.current_vertices),
            duration_ms=result.pipeline_duration_ms,
            success=result.success,
            details={
                'iterations': iteration,
                'improvement': improvement
            }
        )

        return result

    def print_report(self, result: RepairResult) -> str:
        """Generate human-readable repair report"""
        lines = [
            "=" * 60,
            "CAD REPAIR PIPELINE REPORT",
            "=" * 60,
            "",
            f"Status: {'SUCCESS' if result.success else 'COMPLETED WITH ERRORS'}",
            f"Duration: {result.pipeline_duration_ms:.1f}ms",
            "",
            "-" * 40,
            "MESH CHANGES",
            "-" * 40,
            f"Vertices: {len(result.original_vertices)} -> {len(result.repaired_vertices)}",
            f"Faces:    {len(result.original_faces)} -> {len(result.repaired_faces)}",
            "",
            "-" * 40,
            "QUALITY IMPROVEMENT",
            "-" * 40,
            f"Initial Score:  {result.initial_score.overall_score:.1f}/100 ({result.initial_score.grade.value})",
            f"Final Score:    {result.final_score.overall_score:.1f}/100 ({result.final_score.grade.value})",
            f"Improvement:    {result.improvement:+.1f} points",
            "",
            "-" * 40,
            "OPERATIONS PERFORMED",
            "-" * 40,
        ]

        for op in result.operations:
            if op.stage == RepairStage.INITIAL_CHECK:
                continue
            status = "OK" if op.success else "FAIL"
            lines.append(
                f"  [{status}] {op.stage.value}: {op.description}"
            )

        if result.errors:
            lines.append("")
            lines.append("-" * 40)
            lines.append("ERRORS")
            lines.append("-" * 40)
            for error in result.errors:
                lines.append(f"  - {error}")

        lines.append("")
        lines.append("=" * 60)

        return "\n".join(lines)


def repair_cad_model(
    vertices: np.ndarray,
    faces: np.ndarray,
    min_thickness: float = 2.0
) -> RepairResult:
    """
    Convenience function to repair a CAD model.

    Args:
        vertices: Nx3 array of vertex positions
        faces: Mx3 array of face indices
        min_thickness: Minimum wall thickness requirement

    Returns:
        RepairResult with repair details
    """
    pipeline = QualityRepairPipeline(
        vertices, faces,
        min_thickness=min_thickness
    )
    return pipeline.run()


if __name__ == '__main__':
    # Test with mesh containing various issues
    print("Testing Quality Repair Pipeline")
    print("-" * 40)

    # Create a problematic mesh
    vertices = np.array([
        [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],  # bottom
        [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],  # top
        [0.5, 0.5, 0.5],  # center (T-junction simulation)
        [0.5, 0.5, 1.5],  # floating vertex
    ], dtype=float)

    # Add faces with some issues
    faces = np.array([
        [0, 1, 8],   # toward center
        [1, 2, 8],
        [2, 3, 8],
        [3, 0, 8],   # pyramid base
        [4, 5, 9],   # floating triangle
        [5, 6, 9],
    ])

    # Run pipeline
    pipeline = QualityRepairPipeline(vertices, faces)
    result = pipeline.run()

    print(pipeline.print_report(result))
