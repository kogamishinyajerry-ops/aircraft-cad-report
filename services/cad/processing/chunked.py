#!/usr/bin/env python3
"""
Chunked Processing Architecture for CAD Geometry
==================================================
Implements spatial partitioning (KD-tree/Octree), incremental loading,
and memory management for handling large assemblies (10K+ faces).

Author: CAD Performance Optimization Agent
Date: 2026-03-25
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Callable
from dataclasses import dataclass, field
from enum import Enum
from scipy.spatial import cKDTree
import threading
import queue
import time


class SpatialPartitionType(Enum):
    KD_TREE = "kd_tree"
    OCTREE = "octree"
    BVH = "bvh"


@dataclass
class ChunkStats:
    """Statistics for a processing chunk"""
    chunk_id: int
    num_vertices: int
    num_faces: int
    bounding_box: Tuple[np.ndarray, np.ndarray]  # (min, max)
    processing_time: float = 0.0
    memory_estimate_mb: float = 0.0


@dataclass
class Chunk:
    """A spatial chunk of geometry data"""
    chunk_id: int
    vertices: np.ndarray
    faces: np.ndarray
    bounding_box: Tuple[np.ndarray, np.ndarray]
    neighbors: List[int] = field(default_factory=list)
    center: np.ndarray = None

    def __post_init__(self):
        if self.center is None:
            self.center = (self.bounding_box[0] + self.bounding_box[1]) / 2


@dataclass
class ChunkedProcessingConfig:
    """Configuration for chunked processing"""
    max_chunk_faces: int = 5000
    max_chunks: int = 100
    spatial_partition: SpatialPartitionType = SpatialPartitionType.KD_TREE
    enable_incremental_loading: bool = True
    memory_budget_mb: float = 2048.0
    overlap_margin: float = 0.1  # 10% overlap for boundary handling
    min_chunk_faces: int = 500


class OctreeNode:
    """Octree node for 3D spatial partitioning"""

    def __init__(
        self,
        bounds: Tuple[np.ndarray, np.ndarray],
        depth: int = 0,
        max_depth: int = 8,
        max_faces: int = 1000
    ):
        self.bounds = bounds  # ((xmin, ymin, zmin), (xmax, ymax, zmax))
        self.depth = depth
        self.max_depth = max_depth
        self.max_faces = max_faces
        self.children: Optional[List['OctreeNode']] = None
        self.faces: Optional[np.ndarray] = None
        self.centroids: Optional[np.ndarray] = None

    def subdivide(self, vertices: np.ndarray, faces: np.ndarray) -> bool:
        """
        Subdivide this node if it contains too many faces.
        Returns True if subdivided.
        """
        if self.faces is None or len(self.faces) <= self.max_faces:
            return False

        if self.depth >= self.max_depth:
            return False

        # Compute face centroids
        v0 = vertices[faces[:, 0]]
        v1 = vertices[faces[:, 1]]
        v2 = vertices[vertices[:, 2]]
        self.centroids = (v0 + v1 + v2) / 3.0

        # Create 8 children
        self.children = []
        min_corner, max_corner = self.bounds
        mid = (min_corner + max_corner) / 2

        for i in range(2):
            for j in range(2):
                for k in range(2):
                    child_min = np.array([
                        min_corner[0] if i == 0 else mid[0],
                        min_corner[1] if j == 0 else mid[1],
                        min_corner[2] if k == 0 else mid[2]
                    ])
                    child_max = np.array([
                        mid[0] if i == 0 else max_corner[0],
                        mid[1] if j == 0 else max_corner[1],
                        mid[2] if k == 0 else max_corner[2]
                    ])
                    self.children.append(
                        OctreeNode((child_min, child_max), self.depth + 1,
                                  self.max_depth, self.max_faces)
                    )

        # Assign faces to children
        for idx in self.faces:
            centroid = self.centroids[idx]
            for child in self.children:
                if self._point_in_bounds(centroid, child.bounds):
                    if child.faces is None:
                        child.faces = []
                    child.faces.append(idx)
                    break

        # Convert to arrays
        for child in self.children:
            if child.faces is not None:
                child.faces = np.array(child.faces)

        # Clear parent data to save memory
        self.centroids = None
        self.faces = None

        return True

    @staticmethod
    def _point_in_bounds(point: np.ndarray, bounds: Tuple[np.ndarray, np.ndarray]) -> bool:
        """Check if point is within bounds"""
        min_corner, max_corner = bounds
        return np.all(point >= min_corner) and np.all(point <= max_corner)

    def get_all_face_indices(self) -> List[int]:
        """Get all face indices in this node (recursively)"""
        if self.children is None:
            return self.faces.tolist() if self.faces is not None else []
        else:
            indices = []
            for child in self.children:
                indices.extend(child.get_all_face_indices())
            return indices


class KDTreeSpatialIndex:
    """KD-tree based spatial index for chunk management"""

    def __init__(self, chunk_centers: np.ndarray, chunk_ids: List[int]):
        """
        Initialize with chunk centers.

        Args:
            chunk_centers: Nx3 array of chunk center points
            chunk_ids: List of corresponding chunk IDs
        """
        self.chunk_ids = chunk_ids
        self.kdtree = cKDTree(chunk_centers)

    def find_nearest_chunks(self, point: np.ndarray, k: int = 1) -> List[int]:
        """Find k nearest chunks to a point"""
        distances, indices = self.kdtree.query(point, k=min(k, len(self.chunk_ids)))
        if k == 1:
            return [self.chunk_ids[indices]]
        return [self.chunk_ids[i] for i in indices]

    def find_chunks_in_radius(self, point: np.ndarray, radius: float) -> List[int]:
        """Find all chunks within radius of point"""
        indices = self.kdtree.query_ball_point(point, radius)
        return [self.chunk_ids[i] for i in indices]


class ChunkManager:
    """
    Manages spatial chunks for large geometry processing.
    Handles creation, LOD (level of detail), and incremental loading.
    """

    def __init__(self, config: Optional[ChunkedProcessingConfig] = None):
        self.config = config or ChunkedProcessingConfig()
        self.chunks: Dict[int, Chunk] = {}
        self.chunk_index: Optional[KDTreeSpatialIndex] = None
        self.octree: Optional[OctreeNode] = None
        self._chunk_counter = 0
        self._lock = threading.Lock()

    def create_chunks(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        progress_callback: Optional[Callable[[int, int], None]] = None
    ) -> List[Chunk]:
        """
        Create spatial chunks from geometry.

        Args:
            vertices: Nx3 vertex array
            faces: Mx3 face array
            progress_callback: Optional callback(completed, total)

        Returns:
            List of created chunks
        """
        n_faces = len(faces)

        # Compute bounding box
        bbox_min = np.min(vertices, axis=0)
        bbox_max = np.max(vertices, axis=0)

        # Determine chunk size based on face count
        if self.config.spatial_partition == SpatialPartitionType.OCTREE:
            return self._create_octree_chunks(vertices, faces, bbox_min, bbox_max, progress_callback)
        else:
            return self._create_kdtree_chunks(vertices, faces, bbox_min, bbox_max, progress_callback)

    def _create_kdtree_chunks(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        bbox_min: np.ndarray,
        bbox_max: np.ndarray,
        progress_callback: Optional[Callable[[int, int], None]]
    ) -> List[Chunk]:
        """Create chunks using KD-tree based partitioning"""
        n_faces = len(faces)

        # Compute face centroids
        centroids = np.mean(vertices[faces], axis=1)

        # Build face-level KD-tree
        face_tree = cKDTree(centroids)

        # Determine chunk count
        target_chunks = min(
            self.config.max_chunks,
            max(1, n_faces // self.config.min_chunk_faces)
        )

        # Query chunk assignments using clustering
        chunk_size = max(self.config.min_chunk_faces, n_faces // target_chunks)

        # Use KD-tree to find chunk centers
        n_chunks = min(target_chunks, n_faces)
        _, chunk_center_indices = face_tree.query(
            centroids[:min(n_chunks, len(centroids))],
            k=1
        )

        # Assign faces to nearest chunk center
        face_chunk_assignments = np.zeros(n_faces, dtype=int)
        for i in range(n_faces):
            distances = np.linalg.norm(
                centroids[i] - centroids[chunk_center_indices],
                axis=1
            )
            face_chunk_assignments[i] = np.argmin(distances)

        # Create chunks
        chunks = []
        chunk_data: Dict[int, Tuple[List[int], np.ndarray]] = {}

        for face_idx in range(n_faces):
            chunk_id = face_chunk_assignments[face_idx]
            if chunk_id not in chunk_data:
                chunk_data[chunk_id] = ([], centroids[chunk_center_indices[chunk_id]])
            chunk_data[chunk_id][0].append(face_idx)

        for chunk_id, (face_indices, center) in chunk_data.items():
            if len(face_indices) < self.config.min_chunk_faces:
                continue

            chunk_faces = faces[face_indices]
            chunk_vertices = vertices

            # Compute chunk bounding box
            chunk_verts = vertices[chunk_faces]
            chunk_bbox_min = np.min(chunk_verts.reshape(-1, 3), axis=0)
            chunk_bbox_max = np.max(chunk_verts.reshape(-1, 3), axis=0)

            chunk = Chunk(
                chunk_id=self._next_chunk_id(),
                vertices=chunk_vertices,
                faces=chunk_faces,
                bounding_box=(chunk_bbox_min, chunk_bbox_max),
                center=center
            )
            chunks.append(chunk)
            self.chunks[chunk.chunk_id] = chunk

            if progress_callback:
                progress_callback(len(chunks), len(chunk_data))

        # Build spatial index
        self._build_chunk_index()

        # Find neighbors
        self._find_chunk_neighbors()

        return chunks

    def _create_octree_chunks(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        bbox_min: np.ndarray,
        bbox_max: np.ndarray,
        progress_callback: Optional[Callable[[int, int], None]]
    ) -> List[Chunk]:
        """Create chunks using Octree partitioning"""
        # Build octree
        self.octree = OctreeNode(
            (bbox_min, bbox_max),
            max_faces=self.config.max_chunk_faces
        )

        # Assign all faces to root
        self.octree.faces = np.arange(len(faces))

        # Subdivide recursively
        queue = [self.octree]
        while queue:
            node = queue.pop(0)
            if node.subdivide(vertices, faces):
                queue.extend(node.children)

        # Extract chunks from octree leaves
        chunks = []
        queue = [self.octree]
        while queue:
            node = queue.pop(0)
            if node.children is None:
                if node.faces is not None and len(node.faces) >= self.config.min_chunk_faces:
                    chunk_faces = faces[node.faces]
                    chunk_verts = vertices[chunk_faces]
                    chunk_bbox_min = np.min(chunk_verts.reshape(-1, 3), axis=0)
                    chunk_bbox_max = np.max(chunk_verts.reshape(-1, 3), axis=0)

                    center = (chunk_bbox_min + chunk_bbox_max) / 2

                    chunk = Chunk(
                        chunk_id=self._next_chunk_id(),
                        vertices=vertices,
                        faces=chunk_faces,
                        bounding_box=(chunk_bbox_min, chunk_bbox_max),
                        center=center
                    )
                    chunks.append(chunk)
                    self.chunks[chunk.chunk_id] = chunk
            else:
                queue.extend(node.children)

            if progress_callback:
                progress_callback(len(chunks), 100)  # Approximate

        # Build spatial index
        self._build_chunk_index()
        self._find_chunk_neighbors()

        return chunks

    def _build_chunk_index(self):
        """Build spatial index for chunk lookup"""
        if not self.chunks:
            return

        centers = np.array([chunk.center for chunk in self.chunks.values()])
        ids = [chunk.chunk_id for chunk in self.chunks.values()]
        self.chunk_index = KDTreeSpatialIndex(centers, ids)

    def _find_chunk_neighbors(self):
        """Find neighboring chunks for boundary operations"""
        if not self.chunks or self.chunk_index is None:
            return

        for chunk in self.chunks.values():
            # Find chunks within overlap margin
            radius = np.linalg.norm(chunk.bounding_box[1] - chunk.bounding_box[0]) * self.config.overlap_margin
            neighbor_ids = self.chunk_index.find_chunks_in_radius(chunk.center, radius * 2)
            chunk.neighbors = [nid for nid in neighbor_ids if nid != chunk.chunk_id]

    def _next_chunk_id(self) -> int:
        """Get next unique chunk ID"""
        with self._lock:
            self._chunk_counter += 1
            return self._chunk_counter

    def get_chunk(self, chunk_id: int) -> Optional[Chunk]:
        """Get chunk by ID"""
        return self.chunks.get(chunk_id)

    def get_chunks_in_region(
        self,
        center: np.ndarray,
        radius: float
    ) -> List[Chunk]:
        """Get all chunks within radius of a point"""
        if self.chunk_index is None:
            return []

        chunk_ids = self.chunk_index.find_chunks_in_radius(center, radius)
        return [self.chunks[cid] for cid in chunk_ids if cid in self.chunks]

    def get_chunk_stats(self) -> List[ChunkStats]:
        """Get statistics for all chunks"""
        stats = []
        for chunk in self.chunks.values():
            verts_mb = chunk.vertices.nbytes / (1024 * 1024)
            faces_mb = chunk.faces.nbytes / (1024 * 1024)
            stats.append(ChunkStats(
                chunk_id=chunk.chunk_id,
                num_vertices=len(chunk.vertices),
                num_faces=len(chunk.faces),
                bounding_box=chunk.bounding_box,
                memory_estimate_mb=verts_mb + faces_mb
            ))
        return stats


class IncrementalLoader:
    """
    Handles incremental loading of chunks for memory-constrained environments.
    Implements streaming and on-demand loading strategies.
    """

    def __init__(self, chunk_manager: ChunkManager, memory_budget_mb: float = 2048):
        self.chunk_manager = chunk_manager
        self.memory_budget_mb = memory_budget_mb
        self.loaded_chunks: set = set()
        self.access_order: List[int] = []
        self._lock = threading.Lock()

    def load_chunks(self, chunk_ids: List[int]) -> Dict[int, Chunk]:
        """
        Load specified chunks, evicting others if needed.

        Args:
            chunk_ids: List of chunk IDs to load

        Returns:
            Dictionary of loaded chunks
        """
        with self._lock:
            loaded = {}

            # Estimate memory needed
            total_memory = 0
            for cid in chunk_ids:
                chunk = self.chunk_manager.get_chunk(cid)
                if chunk:
                    est = (chunk.vertices.nbytes + chunk.faces.nbytes) / (1024 * 1024)
                    total_memory += est

            # Evict if needed
            while total_memory > self.memory_budget_mb and self.access_order:
                evicted_id = self.access_order.pop(0)
                if evicted_id in self.loaded_chunks and evicted_id not in chunk_ids:
                    self.loaded_chunks.remove(evicted_id)

            # Load requested chunks
            for cid in chunk_ids:
                chunk = self.chunk_manager.get_chunk(cid)
                if chunk:
                    loaded[cid] = chunk
                    self.loaded_chunks.add(cid)
                    if cid not in self.access_order:
                        self.access_order.append(cid)

            return loaded

    def get_loaded_chunk_ids(self) -> List[int]:
        """Get IDs of currently loaded chunks"""
        return list(self.loaded_chunks)


class ChunkedProcessor:
    """
    Main processor for chunked geometry analysis.
    Enables processing of large meshes by operating on spatial chunks.
    """

    def __init__(self, config: Optional[ChunkedProcessingConfig] = None):
        self.config = config or ChunkedProcessingConfig()
        self.chunk_manager = ChunkManager(self.config)
        self.loader = None
        self.processors: Dict[str, Callable] = {}

    def register_processor(self, name: str, processor: Callable):
        """
        Register a processor function for chunks.

        Args:
            name: Processor name
            processor: Function(chunk: Chunk) -> result
        """
        self.processors[name] = processor

    def process_mesh(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        processor_name: str,
        progress_callback: Optional[Callable[[float, str], None]] = None
    ) -> Dict[int, Any]:
        """
        Process mesh using registered processor on chunks.

        Args:
            vertices: Nx3 vertex array
            faces: Mx3 face array
            processor_name: Name of registered processor
            progress_callback: Optional callback(progress, status)

        Returns:
            Dictionary mapping chunk_id to processor result
        """
        if processor_name not in self.processors:
            raise ValueError(f"Unknown processor: {processor_name}")

        processor = self.processors[processor_name]

        # Create chunks
        if progress_callback:
            progress_callback(0.0, "Creating spatial chunks...")

        chunks = self.chunk_manager.create_chunks(
            vertices, faces,
            lambda c, t: progress_callback(c / t * 0.2, f"Created {c} chunks")
        )

        if not chunks:
            return {}

        # Initialize loader if not exists
        if self.loader is None:
            self.loader = IncrementalLoader(
                self.chunk_manager,
                self.config.memory_budget_mb
            )

        # Process chunks
        results = {}
        total_chunks = len(chunks)

        for i, chunk in enumerate(chunks):
            if progress_callback:
                progress = 0.2 + (i / total_chunks) * 0.8
                progress_callback(progress, f"Processing chunk {i+1}/{total_chunks}")

            start_time = time.time()

            # Load chunk (handles memory management)
            self.loader.load_chunks([chunk.chunk_id])

            # Process
            result = processor(chunk)

            results[chunk.chunk_id] = {
                'result': result,
                'processing_time': time.time() - start_time,
                'chunk_stats': ChunkStats(
                    chunk_id=chunk.chunk_id,
                    num_vertices=len(chunk.vertices),
                    num_faces=len(chunk.faces),
                    bounding_box=chunk.bounding_box
                )
            }

        if progress_callback:
            progress_callback(1.0, "Processing complete")

        return results

    def process_chunks_parallel(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        processor_name: str,
        max_workers: int = 4,
        progress_callback: Optional[Callable[[float, str], None]] = None
    ) -> Dict[int, Any]:
        """
        Process chunks in parallel using threading.

        Args:
            vertices: Nx3 vertex array
            faces: Mx3 face array
            processor_name: Name of registered processor
            max_workers: Maximum number of worker threads
            progress_callback: Optional callback

        Returns:
            Dictionary mapping chunk_id to processor result
        """
        from concurrent.futures import ThreadPoolExecutor, as_completed

        if processor_name not in self.processors:
            raise ValueError(f"Unknown processor: {processor_name}")

        processor = self.processors[processor_name]

        # Create chunks
        chunks = self.chunk_manager.create_chunks(vertices, faces)

        if not chunks:
            return {}

        results = {}
        total_chunks = len(chunks)
        completed = 0

        def process_chunk_wrapper(chunk: Chunk):
            start_time = time.time()
            result = processor(chunk)
            return chunk.chunk_id, {
                'result': result,
                'processing_time': time.time() - start_time
            }

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(process_chunk_wrapper, chunk): chunk
                for chunk in chunks
            }

            for future in as_completed(futures):
                chunk_id, result = future.result()
                results[chunk_id] = result
                completed += 1

                if progress_callback:
                    progress_callback(
                        completed / total_chunks,
                        f"Processed {completed}/{total_chunks} chunks"
                    )

        return results


def create_chunked_processor(config: Optional[ChunkedProcessingConfig] = None) -> ChunkedProcessor:
    """Factory function to create a configured ChunkedProcessor"""
    return ChunkedProcessor(config)
