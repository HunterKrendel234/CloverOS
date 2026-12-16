"""Keep the historical import path bound to the same generated service types."""

from clover import srv as _services

__all__ = list(_services.__all__)
globals().update({name: getattr(_services, name) for name in __all__})
