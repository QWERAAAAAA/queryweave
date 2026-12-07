"""``python -m nanobot.api_fast`` — desk API, console and WebUI on one port."""

from __future__ import annotations

import os

import uvicorn


def main() -> None:
    uvicorn.run(
        "queryweave.api_fast.app:app",
        host=os.environ.get("NANOBOT_CS_HOST", "127.0.0.1"),
        port=int(os.environ.get("NANOBOT_CS_PORT", "8791")),
        log_level=os.environ.get("NANOBOT_CS_LOG_LEVEL", "info"),
    )


if __name__ == "__main__":
    main()
