"""vLLM server lifecycle manager.

Responsibilities:
  1. Start vLLM server (subprocess) with --enable-lora
  2. Wait for health check to pass
  3. Pause/resume vLLM around training (free ~20GB GPU memory)
  4. Hot-swap LoRA adapter between cycles via vLLM's /v1/load_lora_adapter API

Memory strategy on DGX Spark 128GB:
  - vLLM serving: ~20GB (gpu_memory_utilization=0.50 of ~40GB allocated)
  - During training: SIGSTOP vLLM process → OS swaps GPU pages → Unsloth gets ~35GB
  - After training: SIGCONT → vLLM resumes from where it left off

  Alternative to SIGSTOP: kill + restart with new adapter. We try SIGSTOP first
  (faster, ~5s vs ~30s restart). If GPU memory is insufficient during training,
  orchestrator calls kill_and_restart() instead.
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import yaml


def load_config() -> dict:
    return yaml.safe_load(Path("configs/model.yaml").read_text())


class VLLMManager:
    """Manages the vLLM server subprocess."""

    def __init__(self, cfg: dict | None = None) -> None:
        self.cfg = cfg or load_config()
        self._process: subprocess.Popen | None = None
        self._current_adapter: str | None = None
        self._base_url = (
            f"http://{self.cfg['vllm_host']}:{self.cfg['vllm_port']}/v1"
        )

    # ------------------------------------------------------------------ #
    # Start / Stop                                                          #
    # ------------------------------------------------------------------ #

    def start(self, lora_adapter: str | None = None) -> None:
        """Start vLLM server. Blocks until healthy (up to 120s)."""
        if self._process and self._process.poll() is None:
            print("[vLLM] Already running")
            return

        cmd = [
            sys.executable, "-m", "vllm.entrypoints.openai.api_server",
            "--model", self.cfg["model_name"],
            "--port", str(self.cfg["vllm_port"]),
            "--host", self.cfg["vllm_host"],
            "--gpu-memory-utilization", str(self.cfg["gpu_memory_utilization"]),
            "--max-model-len", str(self.cfg["max_model_len"]),
            "--dtype", self.cfg["dtype"],
            "--quantization", self.cfg["quantization"],
            "--enable-lora",
            "--max-lora-rank", str(self.cfg["max_lora_rank"]),
            "--trust-remote-code",
        ]
        if lora_adapter:
            cmd += ["--lora-modules", f"active_adapter={lora_adapter}"]
            self._current_adapter = lora_adapter

        log_path = Path("logs/vllm.log")
        log_path.parent.mkdir(exist_ok=True)
        log_file = open(log_path, "w")

        print(f"[vLLM] Starting: {' '.join(cmd[:6])} ...")
        self._process = subprocess.Popen(
            cmd,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            preexec_fn=os.setsid,  # new process group for clean kill
        )

        self._wait_healthy(timeout=120)
        print(f"[vLLM] Ready on port {self.cfg['vllm_port']}")

    def stop(self) -> None:
        """Terminate vLLM server."""
        if self._process and self._process.poll() is None:
            os.killpg(os.getpgid(self._process.pid), signal.SIGTERM)
            try:
                self._process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(os.getpgid(self._process.pid), signal.SIGKILL)
            print("[vLLM] Stopped")
        self._process = None

    # ------------------------------------------------------------------ #
    # Pause / Resume (SIGSTOP/SIGCONT to free GPU memory during training)  #
    # ------------------------------------------------------------------ #

    def pause(self) -> None:
        """Suspend vLLM with SIGSTOP (process group)."""
        if self._process and self._process.poll() is None:
            os.killpg(os.getpgid(self._process.pid), signal.SIGSTOP)
            print("[vLLM] Paused (SIGSTOP)")

    def resume(self) -> None:
        """Resume vLLM with SIGCONT."""
        if self._process and self._process.poll() is None:
            os.killpg(os.getpgid(self._process.pid), signal.SIGCONT)
            # Give it a moment to reacquire GPU context
            time.sleep(3)
            print("[vLLM] Resumed (SIGCONT)")

    # ------------------------------------------------------------------ #
    # LoRA hot-swap                                                         #
    # ------------------------------------------------------------------ #

    def load_adapter(self, adapter_path: str, adapter_name: str = "active_adapter") -> bool:
        """
        Load a new LoRA adapter via vLLM's dynamic adapter API.
        Returns True on success.
        """
        url = f"{self._base_url}/load_lora_adapter"
        payload = {"lora_name": adapter_name, "lora_path": str(Path(adapter_path).resolve())}
        try:
            resp = httpx.post(url, json=payload, timeout=30.0)
            if resp.status_code == 200:
                self._current_adapter = adapter_path
                print(f"[vLLM] Loaded adapter: {adapter_path}")
                return True
            print(f"[vLLM] Adapter load failed: {resp.status_code} {resp.text}")
            return False
        except Exception as exc:
            print(f"[vLLM] Adapter load error: {exc}")
            return False

    def unload_adapter(self, adapter_name: str = "active_adapter") -> bool:
        url = f"{self._base_url}/unload_lora_adapter"
        try:
            resp = httpx.post(url, json={"lora_name": adapter_name}, timeout=10.0)
            return resp.status_code == 200
        except Exception:
            return False

    def swap_adapter(self, new_adapter_path: str) -> bool:
        """Unload current adapter, load new one."""
        self.unload_adapter()
        return self.load_adapter(new_adapter_path)

    # ------------------------------------------------------------------ #
    # Kill + restart (fallback if SIGSTOP doesn't free enough VRAM)        #
    # ------------------------------------------------------------------ #

    def kill_and_restart(self, lora_adapter: str | None = None) -> None:
        """Stop vLLM, run training (caller's responsibility), then restart."""
        self.stop()
        # Caller trains here
        # Then caller calls start() again
        print("[vLLM] Killed. Call start() after training completes.")

    def restart_with_adapter(self, adapter_path: str) -> None:
        """Full restart with a new adapter."""
        self.stop()
        self.start(lora_adapter=adapter_path)

    # ------------------------------------------------------------------ #
    # Health                                                                #
    # ------------------------------------------------------------------ #

    def is_healthy(self) -> bool:
        try:
            resp = httpx.get(f"{self._base_url}/models", timeout=5.0)
            return resp.status_code == 200
        except Exception:
            return False

    def _wait_healthy(self, timeout: int = 120) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self._process and self._process.poll() is not None:
                raise RuntimeError("[vLLM] Process exited prematurely. Check logs/vllm.log")
            if self.is_healthy():
                return
            time.sleep(3)
        raise TimeoutError(f"[vLLM] Did not become healthy within {timeout}s")

    @property
    def current_adapter(self) -> str | None:
        return self._current_adapter
