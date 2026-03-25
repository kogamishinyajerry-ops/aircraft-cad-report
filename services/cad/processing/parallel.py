#!/usr/bin/env python3
"""
Parallel Processing for CAD Geometry Analysis
=============================================
Implements face/edge analysis parallelization using multiprocessing
and concurrent.futures for large assembly support (10K+ faces).

Author: CAD Performance Optimization Agent
Date: 2026-03-25
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Callable, Union
from dataclasses import dataclass
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import multiprocessing as mp
from multiprocessing import Pool, Manager
import threading
import queue
import time
import os


@dataclass
class ParallelConfig:
    """Configuration for parallel processing"""
    max_workers: int = None  # None = auto (cpu_count)
    chunk_size: int = 1000
    use_processes: bool = True  # False = threads (better for GIL-bound tasks)
    prefetch_factor: int = 2
    memory_limit_gb: float = 8.0


@dataclass
class ParallelStats:
    """Statistics from parallel processing"""
    total_items: int
    processed_items: int
    failed_items: int
    total_time: float
    parallel_time: float
    speedup: float
    efficiency: float  # speedup / num_workers


class ParallelGeometryProcessor:
    """
    Parallel geometry processor for CAD meshes.
    Supports both process-based and thread-based parallelism.
    """

    def __init__(self, config: Optional[ParallelConfig] = None):
        self.config = config or ParallelConfig()
        if self.config.max_workers is None:
            self.config.max_workers = mp.cpu_count()
        self._results_lock = threading.Lock()
        self._progress_lock = threading.Lock()
        self._cancel_flag = threading.Event()

    def cancel(self):
        """Request cancellation of ongoing work"""
        self._cancel_flag.set()

    def process_faces_parallel(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        face_processor: Callable[[int, np.ndarray, np.ndarray, Tuple], Any],
        processor_args: Tuple = (),
        progress_callback: Optional[Callable[[int, int], None]] = None
    ) -> Dict[int, Any]:
        """
        Process faces in parallel.

        Args:
            vertices: Nx3 vertex array
            faces: Mx3 face array
            face_processor: Function(vertex_idx, vertices, face_data, processor_args) -> result
            processor_args: Additional arguments to pass to processor
            progress_callback: Optional callback(completed, total)

        Returns:
            Dictionary mapping face_idx to result
        """
        n_faces = len(faces)
        results = {}

        if n_faces == 0:
            return results

        # For small meshes, process sequentially
        if n_faces < self.config.chunk_size:
            for i in range(n_faces):
                if self._cancel_flag.is_set():
                    break
                results[i] = face_processor(i, vertices, faces[i], processor_args)
                if progress_callback:
                    progress_callback(i + 1, n_faces)
            return results

        # Create face chunks for parallel processing
        face_chunks = self._create_face_chunks(faces, self.config.chunk_size)

        # Process based on configuration
        if self.config.use_processes:
            results = self._process_with_processes(
                vertices, faces, face_chunks, face_processor, processor_args, progress_callback
            )
        else:
            results = self._process_with_threads(
                vertices, faces, face_chunks, face_processor, processor_args, progress_callback
            )

        return results

    def _process_with_processes(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        face_chunks: List[Tuple[int, np.ndarray]],
        face_processor: Callable,
        processor_args: Tuple,
        progress_callback: Optional[Callable[[int, int], None]]
    ) -> Dict[int, Any]:
        """Process using multiprocessing Pool"""
        results = {}
        completed = 0
        total = len(face_chunks)

        # Prepare shared data
        vertices_list = [vertices]  # Use list to avoid pickling issues
        processor_func = face_processor  # Local reference for pickling

        def process_chunk(args):
            chunk_idx, chunk_faces = args
            chunk_results = {}
            for face_idx, face_data in zip(chunk_idx, chunk_faces):
                if self._cancel_flag.is_set():
                    break
                chunk_results[face_idx] = processor_func(
                    face_idx, vertices_list[0], face_data, processor_args
                )
            return chunk_results

        with Pool(processes=self.config.max_workers) as pool:
            for chunk_results in pool.imap(process_chunk, face_chunks, self.config.prefetch_factor):
                results.update(chunk_results)
                completed += 1
                if progress_callback:
                    with self._progress_lock:
                        progress_callback(completed, total)

        return results

    def _process_with_threads(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        face_chunks: List[Tuple[int, np.ndarray]],
        face_processor: Callable,
        processor_args: Tuple,
        progress_callback: Optional[Callable[[int, int], None]]
    ) -> Dict[int, Any]:
        """Process using ThreadPoolExecutor"""
        results = {}
        completed = 0
        total = len(face_chunks)

        def process_chunk(chunk_idx, chunk_faces):
            chunk_results = {}
            for face_idx, face_data in zip(chunk_idx, chunk_faces):
                if self._cancel_flag.is_set():
                    break
                chunk_results[face_idx] = face_processor(
                    face_idx, vertices, face_data, processor_args
                )
            return chunk_results

        with ThreadPoolExecutor(max_workers=self.config.max_workers) as executor:
            futures = {
                executor.submit(process_chunk, chunk_idx, chunk_faces): i
                for i, (chunk_idx, chunk_faces) in enumerate(face_chunks)
            }

            for future in as_completed(futures):
                chunk_results = future.result()
                with self._results_lock:
                    results.update(chunk_results)
                completed += 1
                if progress_callback:
                    with self._progress_lock:
                        progress_callback(completed, total)

        return results

    def _create_face_chunks(
        self,
        faces: np.ndarray,
        chunk_size: int
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Split faces into chunks for parallel processing"""
        n_faces = len(faces)
        chunks = []

        for start in range(0, n_faces, chunk_size):
            end = min(start + chunk_size, n_faces)
            chunk_indices = np.arange(start, end)
            chunk_faces = faces[start:end]
            chunks.append((chunk_indices, chunk_faces))

        return chunks

    def analyze_faces_parallel(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        analysis_func: Callable[[np.ndarray, np.ndarray], Dict],
        progress_callback: Optional[Callable[[float, str], None]] = None
    ) -> Dict[str, Any]:
        """
        Parallel face analysis with aggregation.

        Args:
            vertices: Nx3 vertex array
            faces: Mx3 face array
            analysis_func: Function(vertices, face_indices) -> dict of per-face results
            progress_callback: Optional callback

        Returns:
            Aggregated analysis results
        """
        n_faces = len(faces)

        # Create face batches
        batch_size = max(100, n_faces // (self.config.max_workers * 4))
        face_batches = self._create_face_chunks(faces, batch_size)

        if progress_callback:
            progress_callback(0.0, "Starting parallel analysis...")

        # Process batches in parallel
        batch_results = []
        completed_batches = 0

        def analyze_batch(batch_faces: np.ndarray) -> List[Dict]:
            return [analysis_func(vertices, face) for face in batch_faces]

        if self.config.use_processes:
            with ProcessPoolExecutor(max_workers=self.config.max_workers) as executor:
                futures = {
                    executor.submit(analyze_batch, batch_faces): i
                    for i, (_, batch_faces) in enumerate(face_batches)
                }

                for future in as_completed(futures):
                    batch_results.append(future.result())
                    completed_batches += 1
                    if progress_callback:
                        progress_callback(
                            completed_batches / len(face_batches),
                            f"Analyzed batch {completed_batches}/{len(face_batches)}"
                        )
        else:
            with ThreadPoolExecutor(max_workers=self.config.max_workers) as executor:
                futures = {
                    executor.submit(analyze_batch, batch_faces): i
                    for i, (_, batch_faces) in enumerate(face_batches)
                }

                for future in as_completed(futures):
                    batch_results.append(future.result())
                    completed_batches += 1
                    if progress_callback:
                        progress_callback(
                            completed_batches / len(face_batches),
                            f"Analyzed batch {completed_batches}/{len(face_batches)}"
                        )

        # Flatten and aggregate results
        all_results = [result for batch in batch_results for result in batch]

        if progress_callback:
            progress_callback(1.0, "Aggregation complete")

        return self._aggregate_face_results(all_results)

    def _aggregate_face_results(self, per_face_results: List[Dict]) -> Dict[str, Any]:
        """Aggregate per-face results into summary statistics"""
        if not per_face_results:
            return {}

        # Collect all keys
        all_keys = set()
        for result in per_face_results:
            all_keys.update(result.keys())

        aggregated = {}
        for key in all_keys:
            values = [r[key] for r in per_face_results if key in r]

            # Check if numeric
            if all(isinstance(v, (int, float)) for v in values):
                aggregated[key] = {
                    'mean': float(np.mean(values)),
                    'std': float(np.std(values)),
                    'min': float(np.min(values)),
                    'max': float(np.max(values)),
                    'sum': float(np.sum(values))
                }
            else:
                # For non-numeric, just collect unique values
                aggregated[key] = list(set(values))

        aggregated['total_faces_analyzed'] = len(per_face_results)

        return aggregated


class EdgeAnalyzer:
    """
    Parallel edge analysis for large meshes.
    Analyzes edge connectivity, length distribution, and topology.
    """

    def __init__(self, config: Optional[ParallelConfig] = None):
        self.config = config or ParallelConfig()

    def compute_edge_lengths_parallel(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        progress_callback: Optional[Callable[[float, str], None]] = None
    ) -> np.ndarray:
        """
        Compute all edge lengths in parallel.

        Returns:
            Array of edge lengths
        """
        # Build edge index
        edges, edge_faces = self._build_edge_index(faces)

        if progress_callback:
            progress_callback(0.1, "Computing edge lengths...")

        # Compute lengths in parallel
        n_edges = len(edges)
        chunk_size = max(1000, n_edges // self.config.max_workers)

        edge_lengths = np.zeros(n_edges, dtype=np.float32)

        def compute_chunk_lengths(chunk_edges):
            lengths = np.zeros(len(chunk_edges), dtype=np.float32)
            for i, (v1, v2) in enumerate(chunk_edges):
                diff = vertices[v1] - vertices[v2]
                lengths[i] = np.sqrt(np.dot(diff, diff))
            return lengths

        chunks = [
            edges[i:i+chunk_size]
            for i in range(0, n_edges, chunk_size)
        ]

        if self.config.use_processes:
            with ProcessPoolExecutor(max_workers=self.config.max_workers) as executor:
                results = list(executor.map(compute_chunk_lengths, chunks))
        else:
            with ThreadPoolExecutor(max_workers=self.config.max_workers) as executor:
                results = list(executor.map(compute_chunk_lengths, chunks))

        offset = 0
        for chunk_lengths in results:
            n = len(chunk_lengths)
            edge_lengths[offset:offset+n] = chunk_lengths
            offset += n

        if progress_callback:
            progress_callback(1.0, "Edge length computation complete")

        return edge_lengths

    def _build_edge_index(
        self,
        faces: np.ndarray
    ) -> Tuple[np.ndarray, Dict[Tuple[int, int], List[int]]]:
        """
        Build edge index from faces.
        Returns edges and mapping to incident faces.
        """
        edges = {}
        edge_faces = {}

        for face_idx, face in enumerate(faces):
            n = len(face)
            for i in range(n):
                v1, v2 = face[i], face[(i + 1) % n]
                edge = (min(v1, v2), max(v1, v2))

                if edge not in edges:
                    edges[edge] = len(edges)
                    edge_faces[edge] = []
                edge_faces[edge].append(face_idx)

        edges_array = np.array(list(edges.keys()), dtype=np.int32)
        edge_faces_dict = {edges[k]: v for k, v in edge_faces.items()}

        return edges_array, edge_faces_dict


class MeshQualityParallelAnalyzer:
    """
    Parallel mesh quality analysis for large meshes.
    Computes aspect ratios, angles, Jacobian, etc. in parallel.
    """

    def __init__(self, config: Optional[ParallelConfig] = None):
        self.config = config or ParallelConfig()
        self.processor = ParallelGeometryProcessor(self.config)

    def compute_quality_metrics_parallel(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        max_aspect_ratio: float = 10.0,
        min_angle: float = 10.0,
        progress_callback: Optional[Callable[[float, str], None]] = None
    ) -> Dict[str, Any]:
        """
        Compute mesh quality metrics in parallel.

        Args:
            vertices: Nx3 vertex array
            faces: Mx3 face array
            max_aspect_ratio: Maximum allowable aspect ratio
            min_angle: Minimum allowable interior angle (degrees)
            progress_callback: Optional callback

        Returns:
            Dictionary with quality metrics
        """
        if progress_callback:
            progress_callback(0.0, "Computing quality metrics...")

        # Define per-face quality computation
        def compute_face_quality(face_idx: int, vertices: np.ndarray, face: np.ndarray, args: Tuple) -> Dict:
            v0, v1, v2 = vertices[face[0]], vertices[face[1]], vertices[face[2]]

            # Edge lengths
            e0 = np.linalg.norm(v1 - v0)
            e1 = np.linalg.norm(v2 - v1)
            e2 = np.linalg.norm(v0 - v2)
            edges = np.array([e0, e1, e2])

            # Aspect ratio
            aspect_ratio = np.max(edges) / (np.min(edges) + 1e-10)

            # Interior angles
            angle0 = np.arccos(np.clip((e1**2 + e2**2 - e0**2) / (2 * e1 * e2 + 1e-10), -1, 1))
            angle1 = np.arccos(np.clip((e0**2 + e2**2 - e1**2) / (2 * e0 * e2 + 1e-10), -1, 1))
            angle2 = np.pi - angle0 - angle1
            min_angle_rad = np.min([angle0, angle1, angle2])
            min_angle_deg = np.degrees(min_angle_rad)

            # Jacobian ratio (simplified)
            area = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0))
            jacobian = 4 * area * np.sqrt(3) / (e0 * e1 * e2 + 1e-10)

            return {
                'aspect_ratio': aspect_ratio,
                'min_angle_deg': min_angle_deg,
                'jacobian': jacobian,
                'is_sliver': aspect_ratio > max_aspect_ratio or min_angle_deg < min_angle or jacobian < 0.1
            }

        # Process faces in parallel
        results = self.processor.process_faces_parallel(
            vertices, faces,
            compute_face_quality,
            processor_args=(),
            progress_callback=lambda c, t: progress_callback(c / t * 0.8, f"Processed {c}/{t} faces") if progress_callback else None
        )

        if progress_callback:
            progress_callback(0.9, "Aggregating results...")

        # Aggregate results
        aspect_ratios = [r['aspect_ratio'] for r in results.values()]
        min_angles = [r['min_angle_deg'] for r in results.values()]
        jacobians = [r['jacobian'] for r in results.values()]
        sliver_count = sum(1 for r in results.values() if r['is_sliver'])

        quality_score = (
            np.mean([a < max_aspect_ratio for a in aspect_ratios]) * 40 +
            np.mean([ma > min_angle for ma in min_angles]) * 40 +
            np.mean([j > 0.1 for j in jacobians]) * 20
        )

        if progress_callback:
            progress_callback(1.0, "Quality analysis complete")

        return {
            'aspect_ratios': aspect_ratios,
            'min_angles': min_angles,
            'jacobian_ratios': jacobians,
            'sliver_triangle_count': sliver_count,
            'quality_score': quality_score,
            'mean_aspect_ratio': float(np.mean(aspect_ratios)),
            'mean_min_angle': float(np.mean(min_angles)),
            'mean_jacobian': float(np.mean(jacobians))
        }


def parallel_speedup_test(
    vertices: np.ndarray,
    faces: np.ndarray,
    processor_func: Callable,
    max_workers_list: List[int] = None
) -> List[ParallelStats]:
    """
    Benchmark parallel processing speedup.

    Args:
        vertices: Nx3 vertex array
        faces: Mx3 face array
        processor_func: Function to benchmark
        max_workers_list: List of worker counts to test

    Returns:
        List of ParallelStats for each worker count
    """
    if max_workers_list is None:
        cpu_count = mp.cpu_count()
        max_workers_list = [1, 2, 4, max(4, cpu_count // 2), cpu_count]

    results = []

    for workers in max_workers_list:
        config = ParallelConfig(max_workers=workers, use_processes=True)
        processor = ParallelGeometryProcessor(config)

        start = time.time()
        serial_time = time.time()

        # Serial baseline
        for i in range(len(faces)):
            processor_func(i, vertices, faces[i], ())

        serial_time = time.time() - start

        # Parallel
        start = time.time()
        processor.process_faces_parallel(vertices, faces, processor_func)
        parallel_time = time.time() - start

        speedup = serial_time / parallel_time if parallel_time > 0 else 1.0
        efficiency = speedup / workers

        results.append(ParallelStats(
            total_items=len(faces),
            processed_items=len(faces),
            failed_items=0,
            total_time=parallel_time,
            parallel_time=parallel_time,
            speedup=speedup,
            efficiency=efficiency
        ))

    return results


if __name__ == "__main__":
    # Example usage
    print("CAD Geometry Parallel Processing Module")
    print("=" * 50)

    # Create test mesh (sphere)
    theta = np.linspace(0, 2*np.pi, 100)
    phi = np.linspace(0, np.pi, 50)
    theta, phi = np.meshgrid(theta, phi)

    x = np.cos(theta) * np.sin(phi)
    y = np.sin(theta) * np.sin(phi)
    z = np.cos(phi)

    vertices = np.column_stack([x.ravel(), y.ravel(), z.ravel()])

    # Create triangulation
    faces = []
    n_theta, n_phi = 100, 50
    for i in range(n_phi - 1):
        for j in range(n_theta - 1):
            v0 = i * n_theta + j
            v1 = v0 + 1
            v2 = (i + 1) * n_theta + j
            v3 = v2 + 1
            faces.append([v0, v1, v2])
            faces.append([v1, v3, v2])

    faces = np.array(faces)

    print(f"Test mesh: {len(vertices)} vertices, {len(faces)} faces")

    # Test parallel processing
    config = ParallelConfig(max_workers=4, use_processes=False)
    processor = ParallelGeometryProcessor(config)

    def sample_processor(face_idx, vertices, face, args):
        v0, v1, v2 = vertices[face[0]], vertices[face[1]], vertices[face[2]]
        area = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0))
        return area

    results = processor.process_faces_parallel(
        vertices, faces, sample_processor,
        progress_callback=lambda c, t: print(f"\rProgress: {c}/{t}", end="")
    )

    print(f"\nProcessed {len(results)} faces")

    # Test quality analysis
    analyzer = MeshQualityParallelAnalyzer(config)
    quality = analyzer.compute_quality_metrics_parallel(
        vertices, faces,
        progress_callback=lambda p, s: print(f"\r{s}: {p*100:.1f}%", end="")
    )

    print(f"\nQuality Score: {quality['quality_score']:.1f}/100")
    print(f"Sliver Triangles: {quality['sliver_triangle_count']}")

    print("\nParallel processing implementation complete")
