"""
CAD Cache Module
================
Provides multi-level caching (L1/L2/L3) for CAD geometry processing:
- L1: In-memory cache (1 hour TTL)
- L2: Redis cache (24 hour TTL)
- L3: Disk cache (7 day TTL)
"""

from .manager import (
    CacheManager,
    CacheConfig,
    CacheEntry,
    CacheStats,
    CacheLevel,
    L1MemoryCache,
    L2RedisCache,
    L3DiskCache,
    CachedGeometryAnalyzer,
    get_global_cache,
    configure_global_cache
)

__all__ = [
    'CacheManager',
    'CacheConfig',
    'CacheEntry',
    'CacheStats',
    'CacheLevel',
    'L1MemoryCache',
    'L2RedisCache',
    'L3DiskCache',
    'CachedGeometryAnalyzer',
    'get_global_cache',
    'configure_global_cache'
]
