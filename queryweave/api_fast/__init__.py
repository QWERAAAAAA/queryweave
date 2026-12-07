"""FastAPI surface for the customer-service desk.

One stack, two shapes of the same turn: a blocking POST for scripts and curl,
an SSE POST for the console. Everything else is a read-only view over the audit
trail — the desk has no operator console, so the trace *is* the interface.
"""

from .app import app, create_app

__all__ = ["app", "create_app"]
