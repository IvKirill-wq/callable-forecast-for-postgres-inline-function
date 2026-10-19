"""Ядро прогнозирования: чистый Python, без зависимостей от Postgres."""

from .profiler import Profile, profile

__all__ = ["Profile", "profile"]
