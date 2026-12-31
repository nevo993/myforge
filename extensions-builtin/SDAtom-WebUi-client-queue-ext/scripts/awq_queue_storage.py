import json
import os
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import Any, Dict, List

from fastapi import Body, FastAPI, HTTPException
from modules import script_callbacks


QUEUE_FILE = Path(__file__).resolve().parents[1] / "awq_queue.json"
CONTROL_FILE = Path(__file__).resolve().parents[1] / "awq_remote_control.json"
MAX_QUEUE_FILE_SIZE = 16 * 1024 * 1024
_queue_file_lock = threading.Lock()
_autorunner_guard = threading.Lock()
_autorunner_running = False
_browser_sessions: Dict[str, float] = {}
_browser_sessions_lock = threading.Lock()
_browser_queue_sequences: Dict[str, int] = {}
BROWSER_HEARTBEAT_TIMEOUT = 90.0
BROWSER_CLOSE_GRACE = 3.0


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _as_int(value: Any) -> int:
    return int(float(value))


def _as_float(value: Any) -> float:
    return float(value)


def _set_if_present(
    output: Dict[str, Any],
    source: Dict[str, Any],
    source_key: str,
    target_key: str,
    converter,
) -> None:
    value = source.get(source_key)
    if value is not None and value != "":
        output[target_key] = converter(value)


def _load_adetailer_first_tab() -> Dict[str, Any]:
    default = {"ad_tab_enable": True, "ad_model": "face_yolov8n.pt"}

    try:
        from lib_adetailer.ui import load_first_tab_state

        state = load_first_tab_state(False)
        if isinstance(state, dict):
            default.update(state)
    except Exception as error:
        print(
            "[SDAtom AutoQueue] Could not read ADetailer UI state; "
            f"using face_yolov8n.pt ({error})",
            flush=True,
        )

    model = str(default.get("ad_model") or "face_yolov8n.pt")
    if model == "None":
        model = "face_yolov8n.pt"

    return {
        "ad_tab_enable": _as_bool(default.get("ad_tab_enable", True)),
        "ad_model": model,
        "ad_prompt": "",
        "ad_negative_prompt": "",
    }


def sdatom_txt2img_payload(settings: Dict[str, Any]) -> Dict[str, Any]:
    selected_script = settings.get("script")
    if selected_script not in (None, "", "None", 0, "0"):
        raise ValueError(
            f"Selectable script {selected_script!r} is not supported by the automatic runner"
        )

    adetailer = _load_adetailer_first_tab()
    payload: Dict[str, Any] = {
        "prompt": str(settings.get("prompt", "")),
        "negative_prompt": str(settings.get("negPrompt", "")),
        "save_images": True,
        "send_images": False,
        "alwayson_scripts": {
            "ADetailer": {
                "args": [True, False, adetailer],
            }
        },
    }

    mappings = (
        ("sample", "steps", _as_int),
        ("sampleMethod", "sampler_name", str),
        ("width", "width", _as_int),
        ("height", "height", _as_int),
        ("restoreFace", "restore_faces", _as_bool),
        ("tiling", "tiling", _as_bool),
        ("highresFix", "enable_hr", _as_bool),
        ("hrFixUpscaler", "hr_upscaler", str),
        ("hrFixSteps", "hr_second_pass_steps", _as_int),
        ("hrFixdenoise", "denoising_strength", _as_float),
        ("hrFixUpscaleBy", "hr_scale", _as_float),
        ("hrFixWidth", "hr_resize_x", _as_int),
        ("hrFixHeight", "hr_resize_y", _as_int),
        ("batchCount", "n_iter", _as_int),
        ("batchSize", "batch_size", _as_int),
        ("cfg", "cfg_scale", _as_float),
        ("seed", "seed", _as_int),
        ("varSeed", "subseed", _as_int),
        ("varStr", "subseed_strength", _as_float),
        ("varRSFWidth", "seed_resize_from_w", _as_int),
        ("varRSFHeight", "seed_resize_from_h", _as_int),
    )
    for source_key, target_key, converter in mappings:
        _set_if_present(payload, settings, source_key, target_key, converter)

    checkpoint = settings.get("sdModelCheckpoint")
    if checkpoint:
        payload["override_settings"] = {"sd_model_checkpoint": str(checkpoint)}
        payload["override_settings_restore_afterwards"] = False

    return payload


def _normalize_queue(queue: Any) -> List[Dict[str, Any]]:
    if not isinstance(queue, list):
        raise HTTPException(status_code=422, detail="Queue is not a JSON list")

    normalized: List[Dict[str, Any]] = []
    seen_ids = set()
    for index, raw_item in enumerate(queue):
        if not isinstance(raw_item, dict):
            raise HTTPException(
                status_code=422,
                detail=f"Queue item {index + 1} is not a JSON object",
            )
        item = dict(raw_item)
        item_id = str(item.get("awq_id", "")).strip()
        if not item_id or len(item_id) > 128 or item_id in seen_ids:
            item_id = uuid.uuid4().hex
        item["awq_id"] = item_id
        seen_ids.add(item_id)
        normalized.append(item)
    return normalized


def _read_queue_locked() -> tuple[bool, List[Dict[str, Any]]]:
    if not QUEUE_FILE.exists():
        return False, []
    try:
        with QUEUE_FILE.open("r", encoding="utf-8") as queue_file:
            raw_queue = json.load(queue_file)
    except (OSError, json.JSONDecodeError) as error:
        raise HTTPException(status_code=500, detail=f"Could not read queue file: {error}") from error

    if not isinstance(raw_queue, list):
        raise HTTPException(status_code=500, detail="Queue file does not contain a JSON list")
    queue = _normalize_queue(raw_queue)
    if queue != raw_queue:
        _write_queue_locked(queue)
    return True, queue


def _write_queue_locked(queue: List[Dict[str, Any]]) -> None:
    try:
        serialized_queue = json.dumps(queue, ensure_ascii=False, indent=2)
    except (TypeError, ValueError) as error:
        raise HTTPException(status_code=422, detail=f"Queue is not valid JSON: {error}") from error

    if len(serialized_queue.encode("utf-8")) > MAX_QUEUE_FILE_SIZE:
        raise HTTPException(status_code=413, detail="Queue file is larger than 16 MiB")

    temporary_file = QUEUE_FILE.with_suffix(".json.tmp")
    try:
        with temporary_file.open("w", encoding="utf-8", newline="\n") as queue_file:
            queue_file.write(serialized_queue)
            queue_file.write("\n")
            queue_file.flush()
            os.fsync(queue_file.fileno())
        os.replace(temporary_file, QUEUE_FILE)
    except OSError as error:
        try:
            temporary_file.unlink(missing_ok=True)
        except OSError:
            pass
        raise HTTPException(status_code=500, detail=f"Could not write queue file: {error}") from error


def read_queue() -> Dict[str, Any]:
    with _queue_file_lock:
        exists, queue = _read_queue_locked()
    return {"exists": exists, "queue": queue}


def write_queue(queue: List[Dict[str, Any]] = Body(...)) -> Dict[str, Any]:
    normalized = _normalize_queue(queue)
    with _queue_file_lock:
        _write_queue_locked(normalized)

    return {"saved": True, "items": len(normalized), "queue": normalized}


def _browser_merge(
    base_queue: List[Dict[str, Any]],
    browser_queue: List[Dict[str, Any]],
    current_queue: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    base_by_id = {item["awq_id"]: item for item in base_queue}
    current_by_id = {item["awq_id"]: item for item in current_queue}
    browser_ids = {item["awq_id"] for item in browser_queue}
    deleted_ids = set(base_by_id) - browser_ids
    merged: List[Dict[str, Any]] = []
    merged_ids = set()

    for browser_item in browser_queue:
        item_id = browser_item["awq_id"]
        base_item = base_by_id.get(item_id)
        current_item = current_by_id.get(item_id)

        if base_item is None:
            result = dict(browser_item)
        elif current_item is None:
            # Another browser removed this item. Restore it only if this browser
            # actually changed it after loading its base snapshot.
            if browser_item == base_item:
                continue
            result = dict(browser_item)
        else:
            result = dict(current_item)
            all_keys = set(base_item) | set(browser_item)
            for key in all_keys - {"awq_id"}:
                browser_has_key = key in browser_item
                base_has_key = key in base_item
                browser_changed = (
                    browser_has_key != base_has_key
                    or browser_item.get(key) != base_item.get(key)
                )
                if browser_changed:
                    if browser_has_key:
                        result[key] = browser_item[key]
                    else:
                        result.pop(key, None)
            result["awq_id"] = item_id

        merged.append(result)
        merged_ids.add(item_id)

    # Preserve items added concurrently by another browser. Backend processing
    # never adds items, so appending them cannot duplicate generated work.
    for current_item in current_queue:
        item_id = current_item["awq_id"]
        if item_id not in merged_ids and item_id not in deleted_ids and item_id not in base_by_id:
            merged.append(dict(current_item))

    return _normalize_queue(merged)


def write_queue_from_browser(payload: Any = Body(...)) -> Dict[str, Any]:
    if isinstance(payload, list):
        # Compatibility with an older browser script during a rolling update.
        result = write_queue(payload)
        start_saved_queue()
        return result

    if not isinstance(payload, dict) or not isinstance(payload.get("queue"), list):
        raise HTTPException(status_code=422, detail="Invalid browser queue payload")

    browser_queue = _normalize_queue(payload["queue"])
    raw_base = payload.get("base", [])
    base_queue = _normalize_queue(raw_base) if isinstance(raw_base, list) else []
    browser_session_id = str(payload.get("session_id", ""))
    try:
        browser_sequence = int(payload.get("sequence", 0))
    except (TypeError, ValueError):
        raise HTTPException(status_code=422, detail="Invalid browser save sequence")
    sequence_is_valid = (
        bool(browser_session_id)
        and len(browser_session_id) <= 128
        and browser_sequence > 0
    )
    with _queue_file_lock:
        _, current_queue = _read_queue_locked()
        if (
            sequence_is_valid
            and browser_sequence <= _browser_queue_sequences.get(browser_session_id, 0)
        ):
            return {
                "saved": True,
                "stale": True,
                "items": len(current_queue),
                "queue": current_queue,
            }
        merged_queue = _browser_merge(base_queue, browser_queue, current_queue)
        _write_queue_locked(merged_queue)
        if sequence_is_valid:
            _browser_queue_sequences[browser_session_id] = browser_sequence

    result = {"saved": True, "items": len(merged_queue), "queue": merged_queue}
    start_saved_queue()
    return result


def browser_heartbeat(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
    session_id = str(payload.get("session_id", ""))
    if not session_id or len(session_id) > 128:
        raise HTTPException(status_code=422, detail="Invalid browser session id")

    now = time.monotonic()
    active = _as_bool(payload.get("active", True))
    with _browser_sessions_lock:
        expired = [key for key, expiry in _browser_sessions.items() if expiry <= now]
        for key in expired:
            _browser_sessions.pop(key, None)

        _browser_sessions[session_id] = now + (
            BROWSER_HEARTBEAT_TIMEOUT if active else BROWSER_CLOSE_GRACE
        )
        active_sessions = sum(expiry > now for expiry in _browser_sessions.values())

    return {"active": active_sessions > 0, "sessions": active_sessions}


def _browser_ui_active() -> bool:
    now = time.monotonic()
    with _browser_sessions_lock:
        expired = [key for key, expiry in _browser_sessions.items() if expiry <= now]
        for key in expired:
            _browser_sessions.pop(key, None)
        return any(expiry > now for expiry in _browser_sessions.values())


def _remote_pause_active() -> bool:
    try:
        value = json.loads(CONTROL_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return _as_bool(value.get("paused", False)) if isinstance(value, dict) else False


def _wait_until_automatic_queue_allowed() -> None:
    paused = False
    previous_reason = None
    while True:
        manual_session = _browser_ui_active()
        remote_pause = _remote_pause_active()
        if not manual_session and not remote_pause:
            break
        reason = "Command Center" if remote_pause else "manual WebUI session"
        if not paused:
            print(
                f"[SDAtom AutoQueue] {reason} requested a pause; "
                "automatic queue paused after the current image",
                flush=True,
            )
            paused = True
        elif reason != previous_reason:
            print(f"[SDAtom AutoQueue] Still paused by {reason}", flush=True)
        previous_reason = reason
        time.sleep(2)

    if paused:
        print(
            "[SDAtom AutoQueue] Pause released; resuming automatic queue",
            flush=True,
        )


def _queue_item_settings(item: Dict[str, Any]) -> Dict[str, Any]:
    value = item.get("value", {})
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, dict):
        raise ValueError("Queue item settings are not a JSON object")
    return value


def _queue_item_quantity(item: Dict[str, Any]) -> int:
    try:
        return _as_int(item.get("quantity", 0))
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid queue item quantity: {item.get('quantity')!r}") from error


def _decrement_queue_item(item_id: str) -> None:
    with _queue_file_lock:
        _, current_queue = _read_queue_locked()
        for current_item in current_queue:
            if current_item.get("awq_id") != item_id:
                continue
            current_quantity = _queue_item_quantity(current_item)
            if current_quantity > 0:
                current_item["quantity"] = str(current_quantity - 1)
                _write_queue_locked(current_queue)
            return


def _run_saved_queue() -> None:
    global _autorunner_running

    try:
        # app_started is called after the UI is launched. A short pause lets all
        # extension callbacks finish before the first generation begins.
        time.sleep(2)

        initial_queue = read_queue()["queue"]
        initial_quantities = [_queue_item_quantity(item) for item in initial_queue]
        has_infinite = -1 in initial_quantities
        pending = sum(quantity for quantity in initial_quantities if quantity > 0)
        if pending == 0 and not has_infinite:
            print("[SDAtom AutoQueue] No pending queue items", flush=True)
            return

        pending_label = "infinite" if has_infinite else str(pending)
        print(
            f"[SDAtom AutoQueue] Starting automatically: {pending_label} generation(s)",
            flush=True,
        )

        # Reuse Forge Neo's own API execution code without exposing the public
        # --api endpoint. The FastAPI object below is private and never launched.
        from fastapi import FastAPI as InternalFastAPI
        from modules.api import models
        from modules.api.api import Api
        from modules.call_queue import queue_lock

        internal_api = Api(InternalFastAPI(), queue_lock)

        while True:
            _wait_until_automatic_queue_allowed()

            # Reload before every image so edits made during a manual WebUI
            # session are honored immediately after its tab is closed.
            queue = read_queue()["queue"]
            next_item = None
            for index, item in enumerate(queue):
                quantity = _queue_item_quantity(item)
                if quantity > 0 or quantity == -1:
                    next_item = (index, item, quantity)
                    break

            if next_item is None:
                break

            index, item, quantity = next_item
            item_id = str(item["awq_id"])
            settings = _queue_item_settings(item)
            item_type = item.get("type") or settings.get("type")
            if item_type not in {"t2i", "txt2img"}:
                raise ValueError(
                    f"Queue item {index + 1} has unsupported type {item_type!r}; "
                    "only txt2img can run without browser input"
                )

            payload = sdatom_txt2img_payload(settings)
            checkpoint = settings.get("sdModelCheckpoint", "current model")
            remaining = "infinite" if quantity == -1 else str(quantity)
            print(
                f"[SDAtom AutoQueue] Item {index + 1}/{len(queue)}, "
                f"remaining {remaining}, model: {checkpoint}",
                flush=True,
            )

            request = models.StableDiffusionTxt2ImgProcessingAPI(**payload)
            internal_api.text2imgapi(request)

            # Re-read under the file lock and modify only this item's quantity.
            # Browser edits made during generation remain intact. A current
            # quantity of -1 remains infinite and is not decremented.
            _decrement_queue_item(item_id)

        print("[SDAtom AutoQueue] Queue completed", flush=True)
    except Exception as error:
        print(f"[SDAtom AutoQueue] Stopped: {error}", flush=True)
        traceback.print_exc()
        print(
            "[SDAtom AutoQueue] The failed item was left in the queue and will be retried on the next start",
            flush=True,
        )
    finally:
        with _autorunner_guard:
            _autorunner_running = False


def start_saved_queue() -> None:
    global _autorunner_running

    if os.environ.get("AWQ_AUTOSTART", "1").strip().lower() in {"0", "false", "no", "off"}:
        print("[SDAtom AutoQueue] Automatic start disabled by AWQ_AUTOSTART", flush=True)
        return

    with _autorunner_guard:
        if _autorunner_running:
            return
        _autorunner_running = True

    threading.Thread(
        target=_run_saved_queue,
        name="sdatom-autoqueue",
        daemon=True,
    ).start()


def register_queue_api(_: Any, app: FastAPI) -> None:
    app.add_api_route(
        "/sdapi/v1/awq/queue",
        read_queue,
        methods=["GET"],
        response_model=None,
        include_in_schema=False,
    )
    app.add_api_route(
        "/sdapi/v1/awq/queue",
        write_queue_from_browser,
        methods=["POST"],
        response_model=None,
        include_in_schema=False,
    )
    app.add_api_route(
        "/sdapi/v1/awq/browser-heartbeat",
        browser_heartbeat,
        methods=["POST"],
        response_model=None,
        include_in_schema=False,
    )
    start_saved_queue()


script_callbacks.on_app_started(register_queue_api)
