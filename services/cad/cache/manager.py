#!/usr/bin/env python3
"""
Smart Cache Manager for CAD Geometry Processing
================================================
Implements L1 (memory), L2 (Redis), L3 (disk) caching hierarchy:
- L1: In-memory cache (1 hour TTL)
- L2: Redis cache (24 hour TTL)
- L3: Disk cache (7 day TTL)

Note: Uses pickle for serialization of numpy arrays and complex geometry
data structures. This is an internal system with trusted geometry data.

Author: CAD Performance Optimization Agent
Date: 2026-03-25
"""

import hashlib
import json
import os
import pickle
import shutil
import threading
import time
import zlib
from dataclasses import dataclass, field
from typing import Any, Optional, Callable, Dict, List, Tuple
from enum import Enum
import numpy as np


class CacheLevel(Enum):
    L1_MEMORY = "l1_memory"
    L2_REDIS = "l2_redis"
    L3_DISK = "l3_disk"


@dataclass
class CacheConfig:
    """Configuration for cache hierarchy"""
    l1_ttl_seconds: int = 3600  # 1 hour
    l2_ttl_seconds: int = 86400  # 24 hours
    l3_ttl_seconds: int = 604800  # 7 days
    l1_max_size_mb: float = 512.0  # 512 MB
    l2_enabled: bool = True
    l2_host: str = "localhost"
    l2_port: int = 6379
    l2_db: int = 0
    l2_password: Optional[str] = None
    l3_cache_dir: str = "/tmp/cad_geometry_cache"
    l3_max_size_gb: float = 10.0
    enable_compression: bool = True
    compression_threshold_bytes: int = 1024


@dataclass
class CacheEntry:
    """Represents a cached item"""
    key: str
    value: Any
    created_at: float
    last_accessed: float
    access_count: int
    size_bytes: int
    cache_level: CacheLevel


@dataclass
class CacheStats:
    """Cache statistics"""
    l1_hits: int = 0
    l1_misses: int = 0
    l2_hits: int = 0
    l2_misses: int = 0
    l3_hits: int = 0
    l3_misses: int = 0
    l1_size_bytes: int = 0
    l2_size_bytes: int = 0
    l3_size_bytes: int = 0
    evictions: int = 0
    total_get_time: float = 0.0
    total_set_time: float = 0.0

    @property
    def hit_rate(self) -> float:
        total = self.l1_hits + self.l2_hits + self.l3_hits + self.l1_misses + self.l2_misses + self.l3_misses
        if total == 0:
            return 0.0
        return (self.l1_hits + self.l2_hits + self.l3_hits) / total

    @property
    def l1_hit_rate(self) -> float:
        total = self.l1_hits + self.l1_misses
        if total == 0:
            return 0.0
        return self.l1_hits / total


class L1MemoryCache:
    """L1 in-memory cache with LRU eviction"""

    def __init__(self, config: CacheConfig):
        self.config = config
        self._cache: Dict[str, CacheEntry] = {}
        self._lock = threading.RLock()
        self._current_size = 0
        self._access_order: List[str] = []

    def get(self, key: str) -> Optional[Any]:
        """Get item from cache"""
        with self._lock:
            entry = self._cache.get(key)
            if entry is None:
                return None

            # Check TTL
            if time.time() - entry.created_at > self.config.l1_ttl_seconds:
                self._remove(key)
                return None

            # Update access time and order
            entry.last_accessed = time.time()
            entry.access_count += 1

            # Move to end of access order (LRU)
            if key in self._access_order:
                self._access_order.remove(key)
            self._access_order.append(key)

            return entry.value

    def set(self, key: str, value: Any, size_bytes: int) -> bool:
        """Set item in cache"""
        with self._lock:
            # Check if already exists
            if key in self._cache:
                self._remove(key)

            # Evict if needed
            while self._current_size + size_bytes > self.config.l1_max_size_mb * 1024 * 1024:
                if not self._access_order:
                    return False
                self._remove(self._access_order[0])

            # Add entry
            entry = CacheEntry(
                key=key,
                value=value,
                created_at=time.time(),
                last_accessed=time.time(),
                access_count=1,
                size_bytes=size_bytes,
                cache_level=CacheLevel.L1_MEMORY
            )
            self._cache[key] = entry
            self._access_order.append(key)
            self._current_size += size_bytes

            return True

    def _remove(self, key: str):
        """Remove entry from cache"""
        if key in self._cache:
            entry = self._cache.pop(key)
            self._current_size -= entry.size_bytes
            if key in self._access_order:
                self._access_order.remove(key)

    def clear(self):
        """Clear all entries"""
        with self._lock:
            self._cache.clear()
            self._access_order.clear()
            self._current_size = 0

    def get_size(self) -> int:
        """Get current cache size in bytes"""
        with self._lock:
            return self._current_size

    def get_stats(self) -> Tuple[int, int]:
        """Return (size, item_count)"""
        with self._lock:
            return self._current_size, len(self._cache)


class L2RedisCache:
    """L2 Redis cache"""

    def __init__(self, config: CacheConfig):
        self.config = config
        self._client = None
        self._enabled = config.l2_enabled

        if self._enabled:
            try:
                import redis
                self._client = redis.Redis(
                    host=config.l2_host,
                    port=config.l2_port,
                    db=config.l2_db,
                    password=config.l2_password,
                    decode_responses=False,
                    socket_connect_timeout=5,
                    socket_timeout=5
                )
                # Test connection
                self._client.ping()
            except Exception as e:
                print(f"Redis connection failed: {e}, L2 cache disabled")
                self._enabled = False
                self._client = None

    def get(self, key: str) -> Optional[Any]:
        """Get item from Redis"""
        if not self._enabled or self._client is None:
            return None

        try:
            data = self._client.get(key)
            if data is None:
                return None

            # Check TTL
            ttl = self._client.ttl(key)
            if ttl < 0:
                return None

            return pickle.loads(data)
        except Exception:
            return None

    def set(self, key: str, value: Any, ttl_seconds: int = None) -> bool:
        """Set item in Redis"""
        if not self._enabled or self._client is None:
            return False

        if ttl_seconds is None:
            ttl_seconds = self.config.l2_ttl_seconds

        try:
            data = pickle.dumps(value)
            self._client.setex(key, ttl_seconds, data)
            return True
        except Exception:
            return False

    def delete(self, key: str) -> bool:
        """Delete item from Redis"""
        if not self._enabled or self._client is None:
            return False

        try:
            self._client.delete(key)
            return True
        except Exception:
            return False

    def clear(self):
        """Clear all keys"""
        if not self._enabled or self._client is None:
            return

        try:
            self._client.flushdb()
        except Exception:
            pass

    def is_enabled(self) -> bool:
        """Check if Redis is enabled"""
        return self._enabled


class L3DiskCache:
    """L3 disk cache with 7-day TTL"""

    def __init__(self, config: CacheConfig):
        self.config = config
        self._cache_dir = config.l3_cache_dir
        self._lock = threading.Lock()

        # Create cache directory
        os.makedirs(self._cache_dir, exist_ok=True)

        # Ensure directory exists and is writable
        if not os.access(self._cache_dir, os.W_OK):
            print(f"Warning: Cache directory {self._cache_dir} is not writable")

    def _get_file_path(self, key: str) -> str:
        """Get file path for key"""
        # Use subdirectory based on key hash to avoid too many files in one dir
        key_hash = hashlib.md5(key.encode()).hexdigest()
        subdir = os.path.join(self._cache_dir, key_hash[:2])
        os.makedirs(subdir, exist_ok=True)
        return os.path.join(subdir, f"{key_hash}.cache")

    def _get_meta_path(self, key: str) -> str:
        """Get metadata file path for key"""
        file_path = self._get_file_path(key)
        return file_path + ".meta"

    def get(self, key: str) -> Optional[Any]:
        """Get item from disk cache"""
        file_path = self._get_file_path(key)
        meta_path = self._get_meta_path(key)

        if not os.path.exists(file_path):
            return None

        try:
            # Check metadata for TTL
            if os.path.exists(meta_path):
                with open(meta_path, 'r') as f:
                    meta = json.load(f)
                created_at = meta.get('created_at', 0)
                if time.time() - created_at > self.config.l3_ttl_seconds:
                    # Expired
                    self._remove(key)
                    return None

            # Load value
            with open(file_path, 'rb') as f:
                data = f.read()

            # Decompress if needed
            if data.startswith(b'COMP:'):
                data = zlib.decompress(data[5:])

            return pickle.loads(data)
        except Exception:
            return None

    def set(self, key: str, value: Any) -> bool:
        """Set item in disk cache"""
        file_path = self._get_file_path(key)
        meta_path = self._get_meta_path(key)

        try:
            # Serialize value
            data = pickle.dumps(value)

            # Compress if large enough
            if self.config.enable_compression and len(data) > self.config.compression_threshold_bytes:
                data = b'COMP:' + zlib.compress(data)

            # Check size limit
            total_size = self._get_total_size()
            if total_size + len(data) > self.config.l3_max_size_gb * 1024 * 1024 * 1024:
                self._evict_oldest()

            # Write data
            with open(file_path, 'wb') as f:
                f.write(data)

            # Write metadata
            meta = {
                'created_at': time.time(),
                'size': len(data),
                'key': key
            }
            with open(meta_path, 'w') as f:
                json.dump(meta, f)

            return True
        except Exception:
            return False

    def _remove(self, key: str):
        """Remove item from disk cache"""
        file_path = self._get_file_path(key)
        meta_path = self._get_meta_path(key)

        try:
            if os.path.exists(file_path):
                os.remove(file_path)
            if os.path.exists(meta_path):
                os.remove(meta_path)
        except Exception:
            pass

    def _get_total_size(self) -> int:
        """Get total cache size in bytes"""
        total = 0
        for root, dirs, files in os.walk(self._cache_dir):
            for f in files:
                if f.endswith('.cache'):
                    total += os.path.getsize(os.path.join(root, f))
        return total

    def _evict_oldest(self):
        """Evict oldest entries to make space"""
        entries = []

        for root, dirs, files in os.walk(self._cache_dir):
            for f in files:
                if f.endswith('.meta'):
                    meta_path = os.path.join(root, f)
                    try:
                        with open(meta_path, 'r') as mf:
                            meta = json.load(mf)
                        cache_path = meta_path[:-5]  # Remove .meta
                        if os.path.exists(cache_path):
                            entries.append((meta.get('created_at', 0), cache_path, meta_path))
                    except Exception:
                        pass

        # Sort by creation time and remove oldest
        entries.sort()
        for _, cache_path, meta_path in entries[:100]:  # Remove up to 100 entries
            try:
                if os.path.exists(cache_path):
                    os.remove(cache_path)
                if os.path.exists(meta_path):
                    os.remove(meta_path)
            except Exception:
                pass

    def clear(self):
        """Clear all entries"""
        try:
            shutil.rmtree(self._cache_dir)
            os.makedirs(self._cache_dir, exist_ok=True)
        except Exception:
            pass

    def get_size(self) -> int:
        """Get current cache size in bytes"""
        return self._get_total_size()


class CacheManager:
    """
    Multi-level cache manager implementing L1/L2/L3 hierarchy.
    Provides transparent access to cached data with automatic
    promotion and demotion between cache levels.
    """

    def __init__(self, config: Optional[CacheConfig] = None):
        self.config = config or CacheConfig()
        self._l1 = L1MemoryCache(self.config)
        self._l2 = L2RedisCache(self.config)
        self._l3 = L3DiskCache(self.config)
        self._stats = CacheStats()
        self._lock = threading.Lock()

    def get(self, key: str, compute_fn: Optional[Callable[[], Any]] = None) -> Any:
        """
        Get item from cache, optionally computing if not present.

        Args:
            key: Cache key
            compute_fn: Optional function to compute value if not cached

        Returns:
            Cached or computed value
        """
        start_time = time.time()

        # L1 lookup
        value = self._l1.get(key)
        if value is not None:
            self._stats.l1_hits += 1
            self._stats.total_get_time += time.time() - start_time
            return value

        self._stats.l1_misses += 1

        # L2 lookup
        value = self._l2.get(key)
        if value is not None:
            self._stats.l2_hits += 1
            # Promote to L1
            self._put_internal(key, value, promote=True)
            self._stats.total_get_time += time.time() - start_time
            return value

        self._stats.l2_misses += 1

        # L3 lookup
        value = self._l3.get(key)
        if value is not None:
            self._stats.l3_hits += 1
            # Promote to L1 and L2
            self._put_internal(key, value, promote=True)
            self._stats.total_get_time += time.time() - start_time
            return value

        self._stats.l3_misses += 1

        # Compute if provided
        if compute_fn is not None:
            value = compute_fn()
            self.set(key, value)

        self._stats.total_get_time += time.time() - start_time
        return value

    def set(self, key: str, value: Any):
        """Set value in all cache levels"""
        self._put_internal(key, value, promote=False)

    def _put_internal(self, key: str, value: Any, promote: bool):
        """Internal put with promotion handling"""
        start_time = time.time()

        # Calculate size
        try:
            size = len(pickle.dumps(value))
        except Exception:
            size = 1024  # Default estimate

        # L1 always gets it
        self._l1.set(key, value, size)

        # L2 if enabled
        if self._l2.is_enabled() and not promote:
            self._l2.set(key, value)

        # L3 if not promotion (avoid redundant writes during promotion)
        if not promote:
            self._l3.set(key, value)

        self._stats.total_set_time += time.time() - start_time

    def invalidate(self, key: str):
        """Invalidate key in all cache levels"""
        self._l1._cache.pop(key, None)
        self._l2.delete(key)
        self._l3._remove(key)

    def clear(self, level: Optional[CacheLevel] = None):
        """
        Clear cache at specified level or all levels.

        Args:
            level: CacheLevel to clear, or None for all
        """
        if level is None or level == CacheLevel.L1_MEMORY:
            self._l1.clear()
        if level is None or level == CacheLevel.L2_REDIS:
            self._l2.clear()
        if level is None or level == CacheLevel.L3_DISK:
            self._l3.clear()

    def get_stats(self) -> CacheStats:
        """Get cache statistics"""
        l1_size, l1_count = self._l1.get_stats()
        return CacheStats(
            l1_hits=self._stats.l1_hits,
            l1_misses=self._stats.l1_misses,
            l2_hits=self._stats.l2_hits,
            l2_misses=self._stats.l2_misses,
            l3_hits=self._stats.l3_hits,
            l3_misses=self._stats.l3_misses,
            l1_size_bytes=l1_size,
            l2_size_bytes=0,  # Redis doesn't provide easy size info
            l3_size_bytes=self._l3.get_size(),
            evictions=self._stats.evictions,
            total_get_time=self._stats.total_get_time,
            total_set_time=self._stats.total_set_time
        )

    def get_cache_key(self, *args, **kwargs) -> str:
        """
        Generate a cache key from arguments.
        Uses MD5 hash of serialized arguments.
        """
        key_data = json.dumps({'args': args, 'kwargs': kwargs}, sort_keys=True, default=str)
        return hashlib.md5(key_data.encode()).hexdigest()


class CachedGeometryAnalyzer:
    """
    Wrapper for geometry analysis with caching support.
    Automatically caches analysis results at multiple levels.
    """

    def __init__(self, cache_manager: Optional[CacheManager] = None):
        self.cache = cache_manager or CacheManager()

    def cached_analyze(
        self,
        analysis_type: str,
        vertices: np.ndarray,
        faces: np.ndarray,
        analyze_fn: Callable,
        **kwargs
    ) -> Any:
        """
        Perform cached geometry analysis.

        Args:
            analysis_type: Type of analysis (e.g., 'curvature', 'thickness')
            vertices: Nx3 vertex array
            faces: Mx3 face array
            analyze_fn: Function to perform analysis if not cached
            **kwargs: Additional arguments for analysis

        Returns:
            Analysis results
        """
        # Generate cache key
        key_data = {
            'type': analysis_type,
            'v_shape': vertices.shape,
            'f_shape': faces.shape,
            'v_hash': hashlib.md5(vertices.tobytes()).hexdigest()[:16],
            'f_hash': hashlib.md5(faces.tobytes()).hexdigest()[:16],
            'kwargs': kwargs
        }
        cache_key = hashlib.md5(json.dumps(key_data, sort_keys=True).encode()).hexdigest()

        def compute():
            return analyze_fn(vertices, faces, **kwargs)

        return self.cache.get(cache_key, compute_fn=compute)


# Global cache manager instance
_global_cache: Optional[CacheManager] = None
_cache_lock = threading.Lock()


def get_global_cache() -> CacheManager:
    """Get or create global cache manager"""
    global _global_cache
    with _cache_lock:
        if _global_cache is None:
            _global_cache = CacheManager()
        return _global_cache


def configure_global_cache(config: CacheConfig):
    """Configure global cache manager"""
    global _global_cache
    with _cache_lock:
        _global_cache = CacheManager(config)


if __name__ == "__main__":
    print("CAD Geometry Smart Cache Manager")
    print("=" * 50)

    # Create cache manager
    config = CacheConfig(
        l1_ttl_seconds=60,  # 1 minute for testing
        l2_enabled=False,  # Disable Redis for testing
        l3_cache_dir="/tmp/cad_cache_test"
    )
    cache = CacheManager(config)

    # Test basic operations
    print("\nTesting cache operations...")

    # Set and get
    test_value = {"data": [1, 2, 3], "value": 42.0}
    cache.set("test_key", test_value)
    result = cache.get("test_key")
    print(f"Retrieved: {result}")

    # Compute on miss
    def compute_value():
        print("  [Computing value...]")
        return {"computed": True, "value": 12345}

    result = cache.get("missing_key", compute_fn=compute_value)
    print(f"Computed: {result}")

    # Retrieve again (should be cached)
    result = cache.get("missing_key")
    print(f"Cached: {result}")

    # Get stats
    stats = cache.get_stats()
    print(f"\nCache Stats:")
    print(f"  L1 Hit Rate: {stats.l1_hit_rate:.2%}")
    print(f"  Overall Hit Rate: {stats.hit_rate:.2%}")
    print(f"  L1 Size: {stats.l1_size_bytes / 1024:.2f} KB")
    print(f"  L3 Size: {stats.l3_size_bytes / 1024:.2f} KB")

    # Clear cache
    cache.clear()
    print("\nCache cleared")

    print("\nSmart cache implementation complete")
