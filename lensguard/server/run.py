"""Launch the Studio: pick a free port, print the real one, hold the foreground.

Three small honesty rules live here, each cheap and each the difference between a tool that
feels trustworthy and one that does not:

* **Bind `127.0.0.1`, never `0.0.0.0`.** A local tool that quietly listens on every
  interface has made a decision on the user's behalf that they did not ask for.
* **Print the port actually bound**, not the one requested. If 8420 was taken and we moved
  to 8421, a message saying 8420 sends someone to a dead tab.
* **Hold the foreground.** The server running where it can be seen and stopped with
  Ctrl-C is more honest than a daemon someone has to remember to kill.
"""

from __future__ import annotations

import socket
import threading
import webbrowser
from pathlib import Path
from typing import Literal

DEFAULT_PORT = 8420
HOST = "127.0.0.1"


def free_port(preferred: int = DEFAULT_PORT, attempts: int = 20) -> int:
    """The first free port at or above `preferred`."""
    for candidate in range(preferred, preferred + attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((HOST, candidate))
            except OSError:
                continue
            return candidate
    raise RuntimeError(
        f"no free port between {preferred} and {preferred + attempts - 1}"
    )


def serve(
    project_root: Path,
    *,
    port: int | None = None,
    open_browser: bool = True,
    screen: Literal["label", "report"] = "report",
) -> None:
    import uvicorn  # noqa: PLC0415 — deferred so `--help` does not pay for it

    from lensguard.server.app import create_app

    bound = free_port(port or DEFAULT_PORT)
    url = f"http://{HOST}:{bound}"

    if open_browser:
        # After a short delay so the browser does not arrive before the server does.
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    print(f"\n  Studio running at {url}")
    print(f"  Project: {project_root.resolve()}")
    print("  Ctrl-C to stop.\n")

    app = create_app(project_root, screen=screen)
    uvicorn.run(app, host=HOST, port=bound, log_level="warning")
