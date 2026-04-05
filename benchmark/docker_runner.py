"""Local Docker execution engine — replaces Modal for TBLite tasks.

Lifecycle per task:
  1. docker run  — start container with task image, mount shared volume
  2. exec_bash   — agent calls this repeatedly (ReAct tool calls)
  3. run_grader  — after agent finishes, copy test_script in and exec it
  4. cleanup     — always stop + remove container

Concurrency: each task gets its own container; callers run them in parallel
via asyncio.gather with a semaphore (parallel_workers from benchmark.yaml).

Architecture note (DGX Spark / aarch64):
  TBLite pre-built images on DockerHub are linux/amd64 (built for Modal/x86).
  On aarch64 hosts we force --platform linux/amd64 so Docker uses QEMU binfmt
  emulation.  This adds ~2-5× overhead but keeps tasks runnable.

  Prerequisites on the host (one-time, done by setup.sh):
    docker run --privileged --rm tonistiigi/binfmt --install amd64
"""
from __future__ import annotations

import asyncio
import io
import platform
import tarfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import docker
import docker.errors
import yaml


# Detect if we're on an ARM host (DGX Spark uses aarch64 / Grace CPU).
# If so, TBLite pre-built images need cross-arch emulation.
_HOST_ARCH = platform.machine().lower()  # e.g. "aarch64", "x86_64"
_NEED_QEMU = _HOST_ARCH in ("aarch64", "arm64")


def load_config() -> dict:
    cfg = yaml.safe_load(Path("configs/benchmark.yaml").read_text())["docker"]
    # On aarch64 use the larger QEMU-aware values
    if _NEED_QEMU:
        cfg["timeout_seconds"] = cfg.get("timeout_seconds_qemu", cfg["timeout_seconds"])
        cfg["parallel_workers"] = cfg.get("parallel_workers_qemu", cfg["parallel_workers"])
    return cfg


@dataclass
class ExecResult:
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False

    @property
    def output(self) -> str:
        combined = (self.stdout + "\n" + self.stderr).strip()
        return combined if combined else "(no output)"

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out


@dataclass
class GradeResult:
    passed: bool
    exit_code: int
    output: str
    elapsed_s: float


@dataclass
class TaskContainer:
    """A running Docker container for one TBLite task."""

    container_id: str
    container: Any  # docker.models.containers.Container
    task_id: str
    image: str
    _client: Any = field(repr=False, default=None)

    def _put_file(self, content: str, container_path: str) -> None:
        """Write a string as a file inside the container via tar stream."""
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            encoded = content.encode()
            info = tarfile.TarInfo(name=Path(container_path).name)
            info.size = len(encoded)
            tar.addfile(info, io.BytesIO(encoded))
        buf.seek(0)
        self.container.put_archive(str(Path(container_path).parent), buf)

    async def exec_bash(
        self, command: str, timeout_s: int | None = None
    ) -> ExecResult:
        """Run a bash command inside the container asynchronously."""
        cfg = load_config()
        timeout_s = timeout_s or cfg["timeout_seconds"]

        loop = asyncio.get_event_loop()
        try:
            result = await asyncio.wait_for(
                loop.run_in_executor(
                    None,
                    lambda: self.container.exec_run(
                        ["bash", "-c", command],
                        stdout=True,
                        stderr=True,
                        demux=True,
                    ),
                ),
                timeout=timeout_s,
            )
        except asyncio.TimeoutError:
            return ExecResult(
                exit_code=124,
                stdout="",
                stderr=f"Command timed out after {timeout_s}s",
                timed_out=True,
            )

        exit_code = result.exit_code
        raw_out, raw_err = result.output
        stdout = (raw_out or b"").decode(errors="replace")
        stderr = (raw_err or b"").decode(errors="replace")
        return ExecResult(exit_code=exit_code, stdout=stdout, stderr=stderr)

    def _put_tar_b64(self, b64_data: str, dest_path: str) -> None:
        """Decode a base64 gzipped tar and extract it into the container at dest_path."""
        import base64
        raw = base64.b64decode(b64_data)
        buf = io.BytesIO(raw)
        self.container.put_archive(dest_path, buf)

    async def setup_task(self, task: dict) -> None:
        """Extract tests_tar into /tests/ so the grader can find test files."""
        tests_tar = task.get("tests_tar", "")
        if tests_tar:
            loop = asyncio.get_event_loop()
            # Ensure /tests/ exists
            await self.exec_bash("mkdir -p /tests")
            await loop.run_in_executor(
                None, lambda: self._put_tar_b64(tests_tar, "/tests")
            )

    @staticmethod
    def _patch_test_sh(test_sh: str) -> str:
        """On aarch64, uv venv segfaults under QEMU (AVX instructions).
        Replace the uv-based test runner with system pip + python3 -m pytest.
        The test_sh boilerplate is consistent across all TBLite tasks.
        """
        if not _NEED_QEMU:
            return test_sh

        import re

        patched = test_sh

        # 1. Remove the entire curl+uv install block.
        #    TBLite images ship Python 3.13 + pip 25 already — no install needed.
        patched = re.sub(
            r"(# Install curl\s*\napt-get update\s*\napt-get install -y curl\s*\n\s*\n)?"
            r"# Install uv\s*\ncurl.*?install\.sh.*?\n"
            r"\s*\nsource \$HOME/\.local/bin/env\s*\n",
            "# (uv skipped — pip already present in image)\n\n",
            patched, flags=re.DOTALL
        )

        # 2. Remove uv venv creation + activation
        patched = re.sub(r"uv venv [^\n]+\n", "", patched)
        patched = re.sub(r"source [^\n]*\.tbench-testing[^\n]*\n", "", patched)

        # 3. Replace uv pip install → pip install (no-deps: packages pre-warmed)
        patched = re.sub(r"\buv pip install\b", "python3 -m pip install -q --no-deps", patched)

        # 4. Replace uv run pytest → python3 -m pytest, capture exit code
        patched = re.sub(r"\buv run pytest\b", "python3 -m pytest", patched)

        # 5. Ensure /logs/verifier/ exists and fix exit code
        #    The original script ends with `echo` which always exits 0.
        #    We need the script to exit with pytest's actual exit code.
        patched = patched.replace(
            "#!/bin/bash",
            "#!/bin/bash\nmkdir -p /logs/verifier",
        )
        # Wrap pytest call to capture its exit code explicitly
        patched = re.sub(
            r"(python3 -m pytest [^\n]+)\n",
            r"\1\n_PYTEST_EXIT=$?\n",
            patched
        )
        # Replace the if/else reward block to use captured exit code
        patched = re.sub(
            r"if \[ \$\? -eq 0 \]; then",
            "if [ $_PYTEST_EXIT -eq 0 ]; then",
            patched
        )
        # Append explicit exit at end of script
        patched = patched.rstrip() + "\nexit $_PYTEST_EXIT\n"

        return patched

    async def run_grader(self, task: dict) -> GradeResult:
        """Extract tests_tar and run test_sh; return pass/fail."""
        t0 = time.monotonic()

        # Extract test files into /tests/
        await self.setup_task(task)

        # Patch test_sh for aarch64 QEMU compat (replaces uv with pip)
        test_sh = self._patch_test_sh(task.get("test_sh", ""))
        self._put_file(test_sh, "/tmp/test_suite.sh")

        # Use task-specific timeout if available
        timeout = int(task.get("agent_timeout_sec") or self.cfg["timeout_seconds"])
        result = await self.exec_bash("bash /tmp/test_suite.sh", timeout_s=timeout)
        elapsed = time.monotonic() - t0

        # Primary: script exit code (fixed to reflect pytest exit)
        passed = result.ok
        # Secondary: check /logs/verifier/reward.txt if it exists
        reward_check = await self.exec_bash(
            "cat /logs/verifier/reward.txt 2>/dev/null || echo 'no_reward_file'"
        )
        reward_content = reward_check.stdout.strip()
        if reward_content not in ("", "no_reward_file"):
            passed = reward_content.strip() == "1"

        return GradeResult(
            passed=passed,
            exit_code=result.exit_code,
            output=result.output[:4096],
            elapsed_s=elapsed,
        )

    def stop(self) -> None:
        try:
            self.container.stop(timeout=5)
            self.container.remove(force=True)
        except docker.errors.NotFound:
            pass
        except Exception:
            pass


class DockerRunner:
    """Manages container lifecycle for TBLite task evaluation."""

    WARMED_TAG = "hermis-warmed"

    def __init__(self, cfg: dict | None = None) -> None:
        self.cfg = cfg or load_config()
        self._client = docker.from_env()

    def _warmed_image_name(self, task: dict) -> str:
        return f"{self.WARMED_TAG}/{task['id']}:latest"

    def prewarm_task(self, task: dict) -> str:
        """
        Pre-install test dependencies into the image and commit as a warmed variant.
        Returns the warmed image name.
        Run once per task; subsequent runs skip this step.
        """
        warmed = self._warmed_image_name(task)
        try:
            self._client.images.get(warmed)
            return warmed  # already warmed
        except docker.errors.ImageNotFound:
            pass

        print(f"  Pre-warming {task['id']} (installing test deps)...")
        self._pull_if_missing(task.get("docker_image", "ubuntu:22.04"))

        run_kwargs: dict[str, Any] = dict(
            command=["sleep", "infinity"],
            detach=True,
            remove=False,
            network_mode="bridge",
        )
        if _NEED_QEMU:
            run_kwargs["platform"] = "linux/amd64"

        container = self._client.containers.run(task["docker_image"], **run_kwargs)
        try:
            # Install test deps WITH full transitive deps (no --no-deps here).
            # Parse uv pip install lines from original test_sh and convert to pip.
            import re as _re
            original_sh = task.get("test_sh", "")
            pip_pkgs = _re.findall(r'uv pip install\s+"([^"]+)"', original_sh)
            if not pip_pkgs:
                pip_pkgs = _re.findall(r'uv pip install\s+([^\s\n]+)', original_sh)
            if pip_pkgs:
                install_cmd = "python3 -m pip install -q " + " ".join(f'"{p}"' for p in pip_pkgs)
                print(f"    installing: {' '.join(pip_pkgs)}")
                result = container.exec_run(
                    ["bash", "-c", install_cmd],
                    stdout=True, stderr=True
                )
                print(f"    pip exit={result.exit_code}")
            container.commit(
                repository=f"{self.WARMED_TAG}/{task['id']}",
                tag="latest",
            )
            print(f"    committed → {warmed}")
        finally:
            container.stop(timeout=5)
            container.remove(force=True)

        return warmed

    def prewarm_all(self, tasks: list[dict], workers: int = 2) -> None:
        """Pre-warm all task images sequentially (run before eval/rollout)."""
        from concurrent.futures import ThreadPoolExecutor
        print(f"Pre-warming {len(tasks)} task images ({workers} parallel)...")
        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(self.prewarm_task, tasks))
        print("Pre-warming complete.")

    def _pull_if_missing(self, image: str) -> None:
        # On aarch64 we need the amd64 variant — always pull with platform so
        # Docker fetches the right manifest even if a local arm64 layer exists.
        if _NEED_QEMU:
            print(f"  Pulling {image} (linux/amd64 via QEMU)...")
            self._client.images.pull(image, platform="linux/amd64")
        else:
            try:
                self._client.images.get(image)
            except docker.errors.ImageNotFound:
                print(f"  Pulling {image}...")
                self._client.images.pull(image)

    def start_container(self, task: dict) -> TaskContainer:
        """Start a Docker container for the given task. Blocking."""
        # Use pre-warmed image if available (much faster — packages pre-installed)
        warmed = self._warmed_image_name(task)
        try:
            self._client.images.get(warmed)
            image = warmed
        except docker.errors.ImageNotFound:
            image = task.get("docker_image", "ubuntu:22.04")
            self._pull_if_missing(image)

        run_kwargs: dict[str, Any] = dict(
            command=["sleep", "infinity"],  # keep alive during ReAct loop
            detach=True,
            remove=False,
            mem_limit=self.cfg["mem_limit"],
            cpu_period=self.cfg["cpu_period"],
            cpu_quota=self.cfg["cpu_quota"],
            network_mode="bridge",
            labels={"hermis_task_id": task["id"]},
            volumes={
                # Shared pip cache — packages download once, reused across containers
                "hermis_pip_cache": {"bind": "/root/.cache/pip", "mode": "rw"},
            },
        )
        if _NEED_QEMU:
            # Force x86 emulation on aarch64 host
            run_kwargs["platform"] = "linux/amd64"

        container = self._client.containers.run(image, **run_kwargs)
        return TaskContainer(
            container_id=container.id,
            container=container,
            task_id=task["id"],
            image=image,
            _client=self._client,
        )

    async def run_task(
        self,
        task: dict,
        agent_fn,  # async callable(task_container, instruction) -> trajectory list
        semaphore: asyncio.Semaphore | None = None,
    ) -> dict:
        """
        Full task lifecycle:
          start → agent_fn → grader → stop

        Returns a result dict with keys:
          task_id, passed, grade, trajectory, elapsed_s
        """
        sem = semaphore or asyncio.Semaphore(1)
        async with sem:
            t0 = time.monotonic()
            tc = await asyncio.get_event_loop().run_in_executor(
                None, self.start_container, task
            )
            trajectory = []
            grade = GradeResult(passed=False, exit_code=-1, output="", elapsed_s=0.0)
            try:
                trajectory = await agent_fn(tc, task["instruction"])
                grade = await tc.run_grader(task)
            except Exception as exc:
                trajectory.append({"role": "error", "content": str(exc)})
            finally:
                await asyncio.get_event_loop().run_in_executor(None, tc.stop)

            return {
                "task_id": task["id"],
                "passed": grade.passed,
                "grade": {
                    "exit_code": grade.exit_code,
                    "output": grade.output,
                    "elapsed_s": grade.elapsed_s,
                },
                "trajectory": trajectory,
                "elapsed_s": time.monotonic() - t0,
            }

    async def run_tasks_parallel(
        self,
        tasks: list[dict],
        agent_fn,
        workers: int | None = None,
    ) -> list[dict]:
        """Run multiple tasks with bounded parallelism."""
        n = workers or self.cfg["parallel_workers"]
        sem = asyncio.Semaphore(n)
        coros = [self.run_task(t, agent_fn, sem) for t in tasks]
        return await asyncio.gather(*coros)

    def cleanup_stale(self) -> int:
        """Remove any orphaned hermis containers (e.g. from a crashed run)."""
        removed = 0
        for c in self._client.containers.list(
            filters={"label": "hermis_task_id", "status": "running"}
        ):
            c.stop(timeout=2)
            c.remove(force=True)
            removed += 1
        return removed
