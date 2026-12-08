import os
import socket
import subprocess
import sys
import time
from pathlib import Path

from training.config_schema import DEFAULT_BATCH_SIZE, DEFAULT_N_ROLLOUTS

# setup.sh moves the OpenEnv clone onto this commit. It lives inside pipeline/ so
# it travels with the rsync that pushes the pipeline to the box, which is the only
# thing that reliably reaches the box checkout.
_PIN_FILE = Path(__file__).resolve().parents[1] / "OPENENV_COMMIT"

# Where setup.sh puts the clone. One definition, so the server and the run stamp
# cannot disagree about which clone the run used.
DEFAULT_REPO_ENVS_PATH = "/workspace/OpenEnv/envs"


def openenv_pin() -> str:
    """The OpenEnv commit this checkout expects the env-server clone to be at."""
    return _PIN_FILE.read_text().strip()


def clone_head(repo_envs_path) -> str:
    """HEAD of the git clone holding `repo_envs_path` (git walks up from a subdir)."""
    return subprocess.run(
        ["git", "-C", str(repo_envs_path), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def verify_openenv_pin(repo_envs_path) -> str:
    """Refuse to serve a run from a clone that is not at the pin.

    setup.sh pins the clone, but nothing kept it there: a `git pull` in
    /workspace/OpenEnv changes the env servers and their wire contract under a
    run, and the run still produces plausible numbers. Checking at launch is the
    only place that sees the clone the run will actually talk to.
    """
    pin = openenv_pin()
    try:
        head = clone_head(repo_envs_path)
    except (OSError, subprocess.CalledProcessError) as e:
        raise RuntimeError(
            f"cannot read the OpenEnv clone HEAD at {repo_envs_path!r} to check it "
            f"against the pin {pin}; run ./setup.sh on this box ({e})"
        ) from e
    if head != pin:
        raise RuntimeError(
            f"OpenEnv clone at {repo_envs_path!r} is at {head}, not the pinned "
            f"{pin}. Run ./setup.sh to move it back, or update "
            f"pipeline/OPENENV_COMMIT if the move was deliberate."
        )
    return head


class EnvServerProcess:
    """Launch an OpenEnv env server as a local subprocess (no Docker) and tear
    it down. One server serves every rollout-slot client, so MAX_CONCURRENT_ENVS
    must be >= the trainer's generation_batch_size.

    Used as a context manager around trainer.train():
        with EnvServerProcess(...) as srv:
            runner.train(..., environment_factory=make_factory(srv.base_url))
    """

    def __init__(
        self,
        *,
        env_module,
        port,
        repo_envs_path,
        max_concurrent,
        host="127.0.0.1",
        python=None,
        server_env=None,
    ):
        self.env_module = env_module  # e.g. "reasoning_gym_env.server.app"
        self.port = int(port)
        self.repo_envs_path = repo_envs_path  # dir containing the env package
        self.max_concurrent = int(max_concurrent)
        self.host = host
        self.python = python or sys.executable
        self.server_env = dict(server_env or {})  # extra per-domain process env vars
        self._proc = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def command(self) -> list[str]:
        return [
            self.python,
            "-m",
            "training.env_server",
            "--env-module",
            self.env_module,
            "--host",
            self.host,
            "--port",
            str(self.port),
        ]

    def _env(self) -> dict:
        env = dict(os.environ)
        env["MAX_CONCURRENT_ENVS"] = str(self.max_concurrent)
        # The child imports both the pinned environment app and this pipeline's
        # shared server entry point, even though its cwd is the OpenEnv envs tree.
        env["PYTHONPATH"] = os.pathsep.join(
            (
                self.repo_envs_path,
                str(Path(__file__).resolve().parents[1]),
                env.get("PYTHONPATH", ""),
            )
        )
        # Per-domain server vars last, so a domain can override (e.g. set its game id).
        env.update(self.server_env)
        return env

    def start(self) -> "EnvServerProcess":
        # Refuse to start onto an occupied port. A leftover server from another
        # env keeps the port, the new one exits on bind, and the socket
        # probe succeeds against the *wrong* server. Training then runs to
        # completion against it: a browsergym run whose actions all hit a stale
        # reasoning_gym server scored 0 with tools/failure_frequency 1.0 and no
        # traceback anywhere. Loud here beats a plausible-looking null.
        if self.is_ready():
            raise RuntimeError(
                f"port {self.port} is already in use; a stale env server would "
                f"silently serve this run. Kill it before launching "
                f"({' '.join(self.command())})"
            )
        verify_openenv_pin(self.repo_envs_path)
        self._proc = subprocess.Popen(
            self.command(),
            cwd=self.repo_envs_path,
            env=self._env(),
            # Inherit the runner's output; an unread PIPE can block the server
            # once its logs fill the OS buffer and also hides failure evidence.
            stderr=subprocess.STDOUT,
        )
        return self

    def is_ready(self) -> bool:
        # Readiness = the server's TCP port accepts connections. uvicorn binds
        # and listens only after "Application startup complete", so an accepted
        # connection means the app is serving. A socket probe (vs an HTTP GET)
        # avoids any URL-scheme handling and needs no extra dependency.
        try:
            with socket.create_connection((self.host, self.port), timeout=2):
                return True
        except OSError:
            return False

    def wait_until_ready(
        self,
        timeout=60.0,
        interval=1.0,
        _ready=None,
        _sleep=time.sleep,
        _now=time.monotonic,
    ) -> bool:
        ready = _ready or self.is_ready
        deadline = _now() + timeout
        while _now() < deadline:
            if ready():
                return True
            # Surface an early crash instead of waiting out the whole timeout.
            if self._proc is not None and self._proc.poll() is not None:
                raise RuntimeError(
                    f"env server exited early (code {self._proc.returncode}); "
                    f"command: {' '.join(self.command())}"
                )
            _sleep(interval)
        raise TimeoutError(f"env server not ready within {timeout}s at {self.base_url}")

    def stop(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._proc = None

    def __enter__(self) -> "EnvServerProcess":
        try:
            self.start()
            self.wait_until_ready()
        except BaseException:
            self.stop()
            raise
        return self

    def __exit__(self, *exc) -> None:
        self.stop()


def build_env_server(config, domain, python=None) -> EnvServerProcess:
    """Construct (unstarted) the env server for an agentic config.

    Sizes MAX_CONCURRENT_ENVS to the trainer's generation_batch_size
    (batch_size * n_rollouts) so every rollout-slot client gets its own session,
    with a floor of the server's own default (8). Repo path and port come from
    training.env_server (defaults target the L4 box clone). A worker can
    override the port with OPENENV_SERVER_PORT when sharing the host.
    """
    t = config.get("training", {}) or {}
    es = t.get("env_server", {}) or {}
    port = int(os.environ.get("OPENENV_SERVER_PORT", es.get("port", 8000)))
    if not 1 <= port <= 65535:
        raise ValueError(f"OpenEnv server port must be between 1 and 65535, got {port}")
    env_config = t.get("env_config", {}) or {}
    # Same defaults as grpo_runner._grpo_config, imported from one place: the
    # trainer opens batch_size * n_rollouts env sessions, and a server sized
    # from a different default dies with SessionCapacityError on the first
    # rollout slot past its cap.
    n_envs = int(t.get("batch_size", DEFAULT_BATCH_SIZE)) * int(
        t.get("n_rollouts", DEFAULT_N_ROLLOUTS)
    )
    return EnvServerProcess(
        env_module=domain.server_module,
        # One shared entry point binds the configured port for every domain.
        port=port,
        repo_envs_path=es.get("repo_path", DEFAULT_REPO_ENVS_PATH),
        max_concurrent=max(8, n_envs),
        server_env=domain.server_env(env_config),
        python=python,
    )


def main(argv=None) -> None:
    """Serve a pinned environment app; retain request deadlines during long compute.

    Model generation can delay the client's Python keepalive loop. A delayed
    Pong must not destroy its episode. OpenEnv's connect/message timeouts still
    bound active requests; tool-body failures abort training and evaluation.
    """
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-module", required=True)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args(argv)
    uvicorn.run(
        f"{args.env_module}:app", host=args.host, port=args.port, ws_ping_timeout=None
    )


if __name__ == "__main__":
    main()
