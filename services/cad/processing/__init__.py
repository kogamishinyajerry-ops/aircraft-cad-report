"""
CAD Processing Module
====================
Provides performance optimization for CAD geometry processing:
- Chunked processing with spatial partitioning
- Parallel face/edge analysis
"""

from .chunked import (
    ChunkedProcessor,
    ChunkManager,
    ChunkedProcessingConfig,
    Chunk,
    ChunkStats,
    SpatialPartitionType,
    OctreeNode,
    KDTreeSpatialIndex,
    IncrementalLoader,
    create_chunked_processor
)

from .parallel import (
    ParallelGeometryProcessor,
    ParallelConfig,
    ParallelStats,
    EdgeAnalyzer,
    MeshQualityParallelAnalyzer,
    parallel_speedup_test
)

__all__ = [
    'ChunkedProcessor',
    'ChunkManager',
    'ChunkedProcessingConfig',
    'Chunk',
    'ChunkStats',
    'SpatialPartitionType',
    'OctreeNode',
    'KDTreeSpatialIndex',
    'IncrementalLoader',
    'create_chunked_processor',
    'ParallelGeometryProcessor',
    'ParallelConfig',
    'ParallelStats',
    'EdgeAnalyzer',
    'MeshQualityParallelAnalyzer',
    'parallel_speedup_test'
]
