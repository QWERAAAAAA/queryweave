"""Customer-service business domain for the nanobot agent.

Layering:

- ``models`` / ``db``      Postgres business + audit + eval store
- ``embedding``            deterministic local vectors (offline reproducible)
- ``retrieval``            vector + full-text + RRF fusion
- ``policy``               refund / return decision rules
- ``tools``                agent-callable tools (registered via ToolRegistry)
- ``audit``                per-turn replayable trace
- ``workflow``             intent router + task graph
- ``api_fast``             FastAPI app (REST + SSE) + read-only console
- ``eval``                 50-case golden set, ablations, metrics
"""

from .db import init_schema, ping, session_scope

__all__ = ["init_schema", "ping", "session_scope"]
