"""Runtime check of the BrowserGym environment: start its server and reset once.

A version skew between the OpenEnv core and the environment imports cleanly and
fails only at the first `reset`, so run this after setup and after any change to
the OpenEnv clone. The MiniWoB pages must be served at MINIWOB_URL.
"""

import json
import multiprocessing as mp
import os
import sys
import time
import urllib.request

REPO_ENVS_PATH = "/workspace/OpenEnv/envs"
MODULE = "browsergym_env.server.app"
PORT = 8202
SERVER_ENV = {
    "BROWSERGYM_BENCHMARK": "miniwob",
    "BROWSERGYM_TASK_NAME": "click-option",
    "BROWSERGYM_HEADLESS": "true",
    # MiniWoB's HTML is served from the miniwob-plusplus clone; browsergym raises
    # at reset without this.
    "MINIWOB_URL": os.environ.get("MINIWOB_URL", "http://localhost:8080/miniwob/"),
}


def serve():
    os.environ.update(SERVER_ENV, MAX_CONCURRENT_ENVS="4")
    sys.path.insert(0, REPO_ENVS_PATH)
    import importlib

    import uvicorn

    uvicorn.run(
        importlib.import_module(MODULE).app,
        host="127.0.0.1",
        port=PORT,
        log_level="error",
    )


def wait_until_healthy(timeout=60) -> None:
    for _ in range(timeout):
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{PORT}/health", timeout=2
            ) as response:
                if response.status == 200:
                    return
        except OSError:
            pass
        time.sleep(1)
    raise SystemExit("browsergym SERVER FAILED TO START")


def main() -> None:
    server = mp.Process(target=serve, daemon=True)
    server.start()
    try:
        wait_until_healthy()
        request = urllib.request.Request(
            f"http://127.0.0.1:{PORT}/reset",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            result = json.loads(response.read())
        observation = result.get("observation", result)
        print(f"browsergym OK  observation keys: {sorted(observation)}")
    finally:
        server.terminate()
        server.join(timeout=10)


if __name__ == "__main__":
    main()
