#!/usr/bin/env python3
"""
Performance Benchmark for CAD Geometry Processing Optimization
============================================================
Tests the chunked processing, parallel analysis, and caching systems.

Author: CAD Performance Optimization Agent
Date: 2026-03-25
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import time
import tracemalloc
import pickle

# Import our modules
from services.cad.processing.chunked import (
    ChunkedProcessor, ChunkedProcessingConfig, SpatialPartitionType
)
from services.cad.processing.parallel import (
    ParallelGeometryProcessor, ParallelConfig, MeshQualityParallelAnalyzer
)
from services.cad.cache.manager import (
    CacheManager, CacheConfig, CachedGeometryAnalyzer
)


def create_test_mesh(n_theta: int = 50, n_phi: int = 25) -> tuple:
    """Create a test sphere mesh"""
    theta = np.linspace(0, 2*np.pi, n_theta)
    phi = np.linspace(0, np.pi, n_phi)
    theta, phi = np.meshgrid(theta, phi)

    x = np.cos(theta) * np.sin(phi)
    y = np.sin(theta) * np.sin(phi)
    z = np.cos(phi)

    vertices = np.column_stack([x.ravel(), y.ravel(), z.ravel()])

    # Create triangulation
    faces = []
    for i in range(n_phi - 1):
        for j in range(n_theta - 1):
            v0 = i * n_theta + j
            v1 = v0 + 1
            v2 = (i + 1) * n_theta + j
            v3 = v2 + 1
            faces.append([v0, v1, v2])
            faces.append([v1, v3, v2])

    faces = np.array(faces)
    return vertices, faces


def create_large_test_mesh() -> tuple:
    """Create a larger test mesh for benchmarking"""
    return create_test_mesh(n_theta=100, n_phi=50)


def benchmark_chunked_processing():
    """Benchmark chunked processing"""
    print("\n" + "=" * 60)
    print("BENCHMARK: Chunked Processing")
    print("=" * 60)

    vertices, faces = create_large_test_mesh()
    print(f"Mesh: {len(vertices)} vertices, {len(faces)} faces")

    # Configure
    config = ChunkedProcessingConfig(
        max_chunk_faces=500,
        spatial_partition=SpatialPartitionType.KD_TREE,
        memory_budget_mb=512
    )

    # Create processor
    processor = ChunkedProcessor(config)

    # Register a simple processor
    def area_processor(chunk):
        v0 = chunk.vertices[chunk.faces[:, 0]]
        v1 = chunk.vertices[chunk.faces[:, 1]]
        v2 = chunk.vertices[chunk.faces[:, 2]]
        cross = np.cross(v1 - v0, v2 - v0)
        areas = 0.5 * np.linalg.norm(cross, axis=1)
        return {
            'mean_area': float(np.mean(areas)),
            'min_area': float(np.min(areas)),
            'max_area': float(np.max(areas))
        }

    processor.register_processor('area', area_processor)

    # Process
    print("\nProcessing with chunking...")
    tracemalloc.start()
    start_time = time.time()

    results = processor.process_mesh(
        vertices, faces, 'area',
        progress_callback=lambda p, s: print(f"  {s}: {p*100:.1f}%")
    )

    elapsed = time.time() - start_time
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    print(f"\nResults:")
    print(f"  Time: {elapsed:.3f}s")
    print(f"  Peak Memory: {peak / 1024 / 1024:.2f} MB")
    print(f"  Chunks Created: {len(results)}")

    chunk_stats = processor.chunk_manager.get_chunk_stats()
    if chunk_stats:
        total_faces = sum(s.num_faces for s in chunk_stats)
        print(f"  Total Faces Processed: {total_faces}")

    return results


def benchmark_parallel_processing():
    """Benchmark parallel processing"""
    print("\n" + "=" * 60)
    print("BENCHMARK: Parallel Processing")
    print("=" * 60)

    vertices, faces = create_large_test_mesh()
    print(f"Mesh: {len(vertices)} vertices, {len(faces)} faces")

    # Configure
    config = ParallelConfig(
        max_workers=4,
        chunk_size=500,
        use_processes=False  # Use threads for this test
    )

    # Create processor
    processor = ParallelGeometryProcessor(config)

    # Define face processor
    def face_area_processor(face_idx, vertices, face, args):
        v0, v1, v2 = vertices[face[0]], vertices[face[1]], vertices[face[2]]
        cross = np.cross(v1 - v0, v2 - v0)
        return 0.5 * np.linalg.norm(cross)

    # Process
    print("\nProcessing in parallel...")
    tracemalloc.start()
    start_time = time.time()

    results = processor.process_faces_parallel(
        vertices, faces, face_area_processor,
        progress_callback=lambda c, t: print(f"  Progress: {c}/{t}", end="\r")
    )

    elapsed = time.time() - start_time
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    print(f"\n\nResults:")
    print(f"  Time: {elapsed:.3f}s")
    print(f"  Peak Memory: {peak / 1024 / 1024:.2f} MB")
    print(f"  Faces Processed: {len(results)}")
    print(f"  Throughput: {len(results) / elapsed:.0f} faces/sec")


def benchmark_mesh_quality_parallel():
    """Benchmark parallel mesh quality analysis"""
    print("\n" + "=" * 60)
    print("BENCHMARK: Parallel Mesh Quality Analysis")
    print("=" * 60)

    vertices, faces = create_large_test_mesh()
    print(f"Mesh: {len(vertices)} vertices, {len(faces)} faces")

    # Configure
    config = ParallelConfig(
        max_workers=4,
        use_processes=False
    )

    # Analyze
    analyzer = MeshQualityParallelAnalyzer(config)

    print("\nAnalyzing mesh quality...")
    tracemalloc.start()
    start_time = time.time()

    quality = analyzer.compute_quality_metrics_parallel(
        vertices, faces,
        max_aspect_ratio=10.0,
        min_angle=10.0,
        progress_callback=lambda p, s: print(f"  {s}: {p*100:.1f}%", end="\r")
    )

    elapsed = time.time() - start_time
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    print(f"\n\nResults:")
    print(f"  Time: {elapsed:.3f}s")
    print(f"  Peak Memory: {peak / 1024 / 1024:.2f} MB")
    print(f"  Quality Score: {quality['quality_score']:.1f}/100")
    print(f"  Mean Aspect Ratio: {quality['mean_aspect_ratio']:.2f}")
    print(f"  Mean Min Angle: {quality['mean_min_angle']:.2f} deg")
    print(f"  Sliver Triangles: {quality['sliver_triangle_count']}")


def benchmark_caching():
    """Benchmark caching system"""
    print("\n" + "=" * 60)
    print("BENCHMARK: Smart Cache (L1/L2/L3)")
    print("=" * 60)

    # Configure cache
    config = CacheConfig(
        l1_ttl_seconds=60,
        l2_enabled=False,  # Disable Redis for testing
        l3_cache_dir="/tmp/cad_cache_test"
    )

    cache = CacheManager(config)

    # Create test data
    vertices, faces = create_test_mesh(n_theta=50, n_phi=25)
    test_data = {'vertices': vertices, 'faces': faces, 'result': 42}

    print(f"Test data size: {len(pickle.dumps(test_data)) / 1024:.1f} KB")

    # Test 1: Cache miss then hit
    print("\nTest 1: Cache miss/hit")
    cache_key = cache.get_cache_key("test", vertices.shape, faces.shape)

    # Miss
    tracemalloc.start()
    start = time.time()
    result = cache.get(cache_key, compute_fn=lambda: "COMPUTED_VALUE")
    miss_time = time.time() - start
    miss_mem = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    print(f"  First access (miss): {miss_time*1000:.2f}ms")

    # Hit
    tracemalloc.start()
    start = time.time()
    result = cache.get(cache_key)
    hit_time = time.time() - start
    hit_mem = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    print(f"  Second access (hit): {hit_time*1000:.2f}ms")

    speedup = miss_time / hit_time if hit_time > 0 else 1
    print(f"  Speedup: {speedup:.1f}x")

    # Test 2: L1/L2/L3 hit rates
    print("\nTest 2: Cache hit rates")
    cache.clear()  # Fresh start

    # Generate many unique accesses
    for i in range(100):
        key = cache.get_cache_key(f"unique_{i}", i)
        cache.get(key, compute_fn=lambda i=i: i)

    # Access some again (L1 hits)
    for i in range(50):
        key = cache.get_cache_key(f"unique_{i}", i)
        cache.get(key)

    stats = cache.get_stats()
    print(f"  L1 Hit Rate: {stats.l1_hit_rate:.1%}")
    print(f"  Overall Hit Rate: {stats.hit_rate:.1%}")

    # Test 3: Cached geometry analyzer
    print("\nTest 3: Cached Geometry Analyzer")
    cached_analyzer = CachedGeometryAnalyzer(cache)

    def analyze(vertices, faces, **kwargs):
        # Simulate expensive analysis
        time.sleep(0.01)
        return {'status': 'analyzed', 'faces': len(faces)}

    tracemalloc.start()
    start = time.time()
    result1 = cached_analyzer.cached_analyze('test', vertices, faces, analyze, param=1)
    first_time = time.time() - start
    tracemalloc.stop()

    tracemalloc.start()
    start = time.time()
    result2 = cached_analyzer.cached_analyze('test', vertices, faces, analyze, param=1)
    second_time = time.time() - start
    tracemalloc.stop()

    print(f"  First analysis: {first_time*1000:.2f}ms (computed)")
    print(f"  Second analysis: {second_time*1000:.2f}ms (cached)")

    # Cleanup
    cache.clear()
    if os.path.exists("/tmp/cad_cache_test"):
        shutil.rmtree("/tmp/cad_cache_test")


def main():
    """Run all benchmarks"""
    print("=" * 60)
    print("CAD GEOMETRY PROCESSING PERFORMANCE BENCHMARK")
    print("=" * 60)

    try:
        benchmark_chunked_processing()
    except Exception as e:
        print(f"Chunked processing benchmark failed: {e}")
        import traceback
        traceback.print_exc()

    try:
        benchmark_parallel_processing()
    except Exception as e:
        print(f"Parallel processing benchmark failed: {e}")
        import traceback
        traceback.print_exc()

    try:
        benchmark_mesh_quality_parallel()
    except Exception as e:
        print(f"Mesh quality benchmark failed: {e}")
        import traceback
        traceback.print_exc()

    try:
        benchmark_caching()
    except Exception as e:
        print(f"Caching benchmark failed: {e}")
        import traceback
        traceback.print_exc()

    print("\n" + "=" * 60)
    print("BENCHMARK COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    import shutil
    main()
