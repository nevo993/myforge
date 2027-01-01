"""Signed heartbeat client for the AWQ Command Center quick tunnel."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from modules import script_callbacks


CONFIG_FILE = Path(__file__).resolve().parents[1] / "awq_monitor_config.json"
CONTROL_FILE = Path(__file__).resolve().parents[1] / "awq_remote_control.json"
SESSION_ID = uuid.uuid4().hex
STARTED_AT = time.monotonic()
_start_lock = threading.Lock()
_started = False


def _load_config() -> dict[str, Any]:
    config = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    environment_overrides = {
        "discovery_url": os.environ.get("AWQ_MONITOR_DISCOVERY_URL"),
        "discovery_token": os.environ.get("AWQ_MONITOR_DISCOVERY_TOKEN"),
        "machine_id": os.environ.get("AWQ_MONITOR_MACHINE_ID"),
        "token": os.environ.get("AWQ_MONITOR_TOKEN"),
    }
    for key, value in environment_overrides.items():
        if value:
            config[key] = value
    for required in ("discovery_url", "discovery_token", "machine_id", "token"):
        if not config.get(required):
            raise ValueError(f"Missing monitor setting: {required}")
    return config


def _discover_endpoint(config: dict[str, Any]) -> tuple[str | None, str]:
    request = urllib.request.Request(
        str(config["discovery_url"]),
        headers={"User-Agent": "AWQ-Monitor/2.0", "Cache-Control": "no-cache"},
        method="GET",
    )
    timeout = max(5, int(config.get("request_timeout_seconds", 20)))
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw_lines = response.read(128 * 1024).decode("utf-8").splitlines()
    except (urllib.error.URLError, TimeoutError, OSError, UnicodeDecodeError) as error:
        return None, str(error)[:200]

    for raw_line in reversed(raw_lines):
        try:
            broker_message = json.loads(raw_line)
            if broker_message.get("event") != "message":
                continue
            envelope = json.loads(str(broker_message.get("message", "")))
            signature = str(envelope.pop("signature", ""))
            canonical = json.dumps(
                envelope,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            expected = hmac.new(
                str(config["discovery_token"]).encode("utf-8"),
                canonical,
                hashlib.sha256,
            ).hexdigest()
            timestamp = int(envelope.get("timestamp", 0))
            endpoint = str(envelope.get("endpoint", ""))
            parsed = urllib.parse.urlsplit(endpoint)
            hostname = (parsed.hostname or "").lower()
            if not hmac.compare_digest(signature, expected):
                continue
            if abs(int(time.time()) - timestamp) > 12 * 60 * 60:
                continue
            if (
                parsed.scheme != "https"
                or not hostname.endswith(".trycloudflare.com")
                or parsed.path != "/heartbeat"
                or parsed.port not in (None, 443)
            ):
                continue
            return endpoint, "ok"
        except (AttributeError, TypeError, ValueError, json.JSONDecodeError):
            continue
    return None, "no valid Command Center address in discovery channel"


def _share_url(demo: Any) -> str | None:
    value = getattr(demo, "share_url", None)
    if isinstance(value, str) and value.startswith("https://"):
        return value
    try:
        from modules import shared

        value = getattr(getattr(shared, "demo", None), "share_url", None)
    except Exception:
        value = None
    return value if isinstance(value, str) and value.startswith("https://") else None


def _backend_paused() -> bool:
    try:
        value = json.loads(CONTROL_FILE.read_text(encoding="utf-8"))
        return bool(value.get("paused", False)) if isinstance(value, dict) else False
    except (OSError, json.JSONDecodeError):
        return False


def _generation_active() -> bool:
    try:
        from modules import shared

        state = shared.state
        return bool(getattr(state, "job", "")) or int(getattr(state, "job_count", 0)) != 0
    except Exception:
        return False


def _write_backend_pause(paused: bool) -> None:
    value = {
        "paused": paused,
        "updated_at": int(time.time()),
        "source": "command-center",
    }
    temporary = CONTROL_FILE.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, CONTROL_FILE)


def _execute_command(command: dict[str, Any]) -> dict[str, Any]:
    command_id = str(command.get("id", ""))
    name = str(command.get("command", ""))
    try:
        if name == "pause_backend":
            _write_backend_pause(True)
            detail = "Backend queue paused after current image"
        elif name == "resume_backend":
            _write_backend_pause(False)
            detail = "Backend queue resumed"
        elif name == "interrupt_generation":
            from modules import shared

            shared.state.interrupt()
            detail = "Current generation interrupted"
        else:
            raise ValueError("Unsupported command")
        print(f"[AWQ Monitor] Command: {name} — {detail}", flush=True)
        return {"id": command_id, "ok": True, "detail": detail}
    except Exception as error:
        detail = str(error)[:200]
        print(f"[AWQ Monitor] Command failed: {name} ({detail})", flush=True)
        return {"id": command_id, "ok": False, "detail": detail}


def _response_command(raw: bytes, token: str) -> dict[str, Any] | None:
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(value, dict):
        return None
    signature = str(value.pop("signature", ""))
    canonical = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    expected = hmac.new(token.encode("utf-8"), canonical, hashlib.sha256).hexdigest()
    try:
        response_age = abs(int(time.time()) - int(value.get("timestamp", 0)))
    except (TypeError, ValueError):
        return None
    if response_age > 180 or not hmac.compare_digest(signature, expected):
        print("[AWQ Monitor] Rejected an unsigned or stale command response", flush=True)
        return None
    command = value.get("command")
    return command if isinstance(command, dict) else None


def _heartbeat(
    config: dict[str, Any],
    demo: Any,
    endpoint: str,
    command_ack: dict[str, Any] | None = None,
) -> tuple[bool, str, dict[str, Any] | None]:
    timestamp = int(time.time())
    machine_id = str(config["machine_id"])
    payload = {
        "machine_id": machine_id,
        "label": str(config.get("label", machine_id)),
        "timestamp": timestamp,
        "session_id": SESSION_ID,
        "uptime_seconds": int(time.monotonic() - STARTED_AT),
        "public_url": _share_url(demo),
        "backend_paused": _backend_paused(),
        "generation_active": _generation_active(),
        "command_ack": command_ack,
    }
    raw_body = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    timestamp_text = str(timestamp)
    signature = hmac.new(
        str(config["token"]).encode("utf-8"),
        timestamp_text.encode("ascii") + b"." + raw_body,
        hashlib.sha256,
    ).hexdigest()
    headers = {
        "Content-Type": "application/json",
        "X-AWQ-Machine": machine_id,
        "X-AWQ-Timestamp": timestamp_text,
        "X-AWQ-Signature": signature,
    }
    timeout = max(5, int(config.get("request_timeout_seconds", 20)))

    request = urllib.request.Request(
        endpoint,
        data=raw_body,
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read(4096)
            return (
                200 <= response.status < 300,
                f"HTTP {response.status}",
                _response_command(body, str(config["token"])),
            )
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        return False, str(error), None


def _monitor_loop(config: dict[str, Any], demo: Any) -> None:
    interval = max(15, int(config.get("heartbeat_seconds", 60)))
    last_result: bool | None = None
    command_ack: dict[str, Any] | None = None
    last_command_id: str | None = None
    last_command_ack: dict[str, Any] | None = None
    endpoint: str | None = None
    while True:
        if endpoint is None:
            endpoint, detail = _discover_endpoint(config)
            if endpoint is None:
                if last_result is not False:
                    print(
                        f"[AWQ Monitor] {config['label']}: discovery failed ({detail})",
                        flush=True,
                    )
                last_result = False
                time.sleep(interval)
                continue
            print(
                f"[AWQ Monitor] {config['label']}: Command Center discovered automatically",
                flush=True,
            )

        success, detail, command = _heartbeat(config, demo, endpoint, command_ack)
        if success and last_result is not True:
            print(
                f"[AWQ Monitor] {config['label']}: connected to Command Center",
                flush=True,
            )
        elif not success and last_result is not False:
            print(
                f"[AWQ Monitor] {config['label']}: heartbeat failed ({detail})",
                flush=True,
            )
        last_result = success
        if not success:
            # The local Command Center gets a new random quick-tunnel URL after
            # every restart. Re-read discovery before the next heartbeat.
            endpoint = None
        if success:
            command_ack = None
            if command:
                command_id = str(command.get("id", ""))
                if command_id and command_id == last_command_id and last_command_ack:
                    command_ack = last_command_ack
                else:
                    command_ack = _execute_command(command)
                    last_command_id = command_id
                    last_command_ack = command_ack
        time.sleep(1 if command_ack else interval)


def start_monitor(demo: Any, _app: Any) -> None:
    global _started

    with _start_lock:
        if _started:
            return
        _started = True
    try:
        config = _load_config()
    except Exception as error:
        print(f"[AWQ Monitor] Disabled: {error}", flush=True)
        return
    threading.Thread(
        target=_monitor_loop,
        args=(config, demo),
        name=f"awq-monitor-{config['machine_id']}",
        daemon=True,
    ).start()


script_callbacks.on_app_started(start_monitor)
