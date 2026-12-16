#!/usr/bin/env python3
"""Verify behavioral parity and state isolation between backend/ and simulated agent/tools.py."""

from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import select
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.api_server import DEFAULT_API_TOKEN, create_server  # noqa: E402
from backend.client_tools import BackendAPIError, ReservationAPIClient  # noqa: E402
from backend.db import DEFAULT_DEMO_SEED  # noqa: E402

_SPEC_PATH = ROOT / "starter" / "agent_spec.json"
_GENERATED_CID_RE = re.compile(r"^VB-[0-9A-F]{8}$")

_ISOLATED_WORKER_SCRIPT = r"""
import importlib.abc
import importlib.util
import inspect
import json
import math
import os
import pathlib
import sys
import sysconfig

forbidden_events = []
_FORBIDDEN_MODULES = frozenset({
    "backend",
    "sqlite3",
    "subprocess",
    "multiprocessing",
    "socket",
    "http",
    "urllib",
    "ctypes",
    "pty",
})
_FORBIDDEN_AUDIT_EXACT = frozenset({
    "socket.connect",
    "socket.bind",
    "socket.sendto",
    "socket.sendmsg",
    "http.client.connect",
    "urllib.Request",
    "subprocess.Popen",
    "os.system",
    "os.fork",
    "os.posix_spawn",
    "os.exec",
    "pty.spawn",
    "ctypes.dlopen",
    "os.mkdir",
    "os.remove",
    "os.unlink",
    "os.rename",
    "os.replace",
    "os.rmdir",
    "os.chmod",
    "os.chown",
    "os.symlink",
    "os.link",
    "os.truncate",
    "shutil.copyfile",
    "shutil.rmtree",
    "shutil.move",
})
_WRITE_OPEN_FLAGS = (
    getattr(os, "O_WRONLY", 1)
    | getattr(os, "O_RDWR", 2)
    | getattr(os, "O_CREAT", 0)
    | getattr(os, "O_APPEND", 0)
    | getattr(os, "O_TRUNC", 0)
)

_ALLOWED_READ_PREFIXES = tuple(
    sorted(
        {
            os.path.realpath(p)
            for p in (
                os.path.dirname(os.__file__),
                sysconfig.get_path("stdlib"),
                sysconfig.get_path("platstdlib"),
            )
            if p
        }
    )
)
_STAGED_TOOLS_REALPATH = os.path.realpath(sys.argv[1])
_STAGED_PYCACHE_DIR = os.path.realpath(os.path.join(os.path.dirname(_STAGED_TOOLS_REALPATH), "__pycache__"))

class _BlockedModuleFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        top = fullname.split(".", 1)[0]
        if top in _FORBIDDEN_MODULES:
            forbidden_events.append(f"import:{fullname}")
            raise ImportError(f"Forbidden import of {fullname!r} in simulated tools")
        return None

sys.meta_path.insert(0, _BlockedModuleFinder())

def _is_allowed_read_path(path_arg):
    if isinstance(path_arg, int):
        return False
    try:
        resolved = os.path.realpath(os.fspath(path_arg))
    except (TypeError, OSError):
        return False
    parts = pathlib.PurePath(resolved).parts
    if "site-packages" in parts or "dist-packages" in parts:
        return False
    if (
        resolved == _STAGED_TOOLS_REALPATH
        or resolved == "/dev/urandom"
        or resolved.startswith(_STAGED_PYCACHE_DIR + os.sep)
    ):
        return True
    return any(resolved == p or resolved.startswith(p + os.sep) for p in _ALLOWED_READ_PREFIXES)

def _audit_hook(event, args):
    if event == "open" and len(args) >= 3:
        path_arg, mode, flags = args[0], args[1], args[2]
        is_write_mode = isinstance(mode, str) and any(c in mode for c in "wax+")
        is_write_flags = isinstance(flags, int) and (flags & _WRITE_OPEN_FLAGS) != 0
        if is_write_mode or is_write_flags:
            forbidden_events.append("audit:open_write")
            raise RuntimeError("Forbidden writable file open inside simulated tools")
        if not _is_allowed_read_path(path_arg):
            forbidden_events.append("audit:open_external_read")
            raise RuntimeError("Forbidden external file read inside simulated tools")
        return
    if event.startswith("sqlite3.") or event in _FORBIDDEN_AUDIT_EXACT:
        forbidden_events.append(f"audit:{event}")
        raise RuntimeError(f"Forbidden side-effect audit event in simulated tools: {event}")

def _check_plain_json(value, path="state"):
    if value is None or type(value) is bool or type(value) is int:
        return None
    if type(value) is str:
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            return f"{path} contains lone Unicode surrogate"
        return None
    if type(value) is float:
        if not math.isfinite(value):
            return f"{path} contains non-finite float"
        return None
    if type(value) is list:
        for idx, item in enumerate(value):
            err = _check_plain_json(item, f"{path}[{idx}]")
            if err:
                return err
        return None
    if type(value) is dict:
        for k, v in value.items():
            if type(k) is not str:
                return f"{path} has non-str key {type(k).__name__}"
            err = _check_plain_json(v, f"{path}[{k!r}]")
            if err:
                return err
        return None
    return f"{path} has non-JSON type {type(value).__name__}"

def _validate_state_json(state):
    err = _check_plain_json(state)
    if err:
        return err
    try:
        json.dumps(state, allow_nan=False)
    except (TypeError, ValueError) as exc:
        return f"JSON serialization failed: {exc}"
    return None

tools_path = pathlib.Path(sys.argv[1])
rpc_fd = int(sys.argv[2])
rpc_out = os.fdopen(rpc_fd, "w", encoding="utf-8", closefd=True)
sys.addaudithook(_audit_hook)

load_error = None
mod = None
try:
    spec = importlib.util.spec_from_file_location("isolated_sim_tools", tools_path)
    if spec is None or spec.loader is None:
        load_error = f"Cannot load tools module from {tools_path}"
    else:
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
except Exception as exc:
    load_error = f"{type(exc).__name__}: {exc}"

states = {}
next_sid = 1

for raw_line in sys.stdin:
    line = raw_line.strip()
    if not line:
        continue
    req = json.loads(line)
    if load_error is not None:
        resp = {
            "ok": False,
            "error_type": "ImportError",
            "error": load_error,
            "forbidden_events": list(forbidden_events),
        }
        rpc_out.write(json.dumps(resp) + "\n")
        rpc_out.flush()
        continue

    op = req["op"]
    try:
        if op == "check_signatures":
            expected = req["tools"]
            mismatches = []
            if not callable(getattr(mod, "init_state", None)):
                mismatches.append("missing callable init_state")
            else:
                init_params = list(inspect.signature(mod.init_state).parameters.values())
                if not init_params:
                    mismatches.append("init_state takes no parameters")
            for entry in expected:
                fn_spec = entry["function"]
                name = fn_spec["name"]
                fn = getattr(mod, name, None)
                if not callable(fn):
                    mismatches.append(f"missing tool {name}")
                    continue
                if inspect.iscoroutinefunction(fn):
                    mismatches.append(f"{name} must be synchronous")
                    continue
                params = list(inspect.signature(fn).parameters.values())
                if not params or params[0].name != "_state" or params[0].kind not in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                ):
                    mismatches.append(f"{name} first parameter must be positional _state")
                    continue
                public_params = params[1:]
                bad_kinds = [
                    p.name
                    for p in public_params
                    if p.kind not in (
                        inspect.Parameter.POSITIONAL_OR_KEYWORD,
                        inspect.Parameter.KEYWORD_ONLY,
                    )
                ]
                if bad_kinds:
                    mismatches.append(f"{name} params {bad_kinds} are not keyword-callable")
                    continue
                actual_names = [p.name for p in public_params]
                if len(actual_names) != len(set(actual_names)):
                    mismatches.append(f"{name} has duplicate parameter names")
                    continue
                props = list(fn_spec["parameters"].get("properties", {}).keys())
                if set(actual_names) != set(props):
                    mismatches.append(f"{name} params {actual_names} != schema {props}")
                    continue
                required = set(fn_spec["parameters"].get("required", []))
                for p in public_params:
                    has_default = p.default is not inspect.Parameter.empty
                    if p.name in required and has_default:
                        mismatches.append(f"{name}.{p.name} is required but has default")
                    if p.name not in required and not has_default:
                        mismatches.append(f"{name}.{p.name} is optional in schema but has no default")
            resp = {
                "ok": len(mismatches) == 0,
                "mismatches": mismatches,
                "forbidden_events": list(forbidden_events),
            }
        elif op == "init":
            sid = next_sid
            next_sid += 1
            state = mod.init_state(req.get("seed"))
            json_err = _validate_state_json(state)
            states[sid] = state
            resp = {
                "ok": json_err is None,
                "state_id": sid,
                "error_type": "TypeError" if json_err else None,
                "error": json_err,
                "forbidden_events": list(forbidden_events),
            }
        elif op == "call":
            sid = int(req["state_id"])
            fn = getattr(mod, req["method"])
            kwargs = req.get("kwargs", {})
            result = fn(states[sid], **kwargs)
            json_err = _validate_state_json(states[sid])
            res_err = _check_plain_json(result, "result")
            err_msg = json_err or res_err
            resp = {
                "ok": err_msg is None,
                "result": result if res_err is None else None,
                "error_type": "TypeError" if err_msg else None,
                "error": err_msg,
                "forbidden_events": list(forbidden_events),
            }
        elif op == "shared_seed_isolation":
            seed = req["seed"]
            seed_snapshot = json.dumps(seed, sort_keys=True, allow_nan=False)
            s1 = mod.init_state(seed)
            s2 = mod.init_state(seed)
            s2_snapshot = json.dumps(s2, sort_keys=True, allow_nan=False)
            created = mod.create_reservation(
                s1,
                guest_name="Offline Guest",
                phone="415-555-0101",
                date="2026-05-22",
                time="19:00",
                party_size=4,
            )
            mod.modify_reservation(
                s1,
                confirmation_id="VB-1042",
                phone="555-0142",
                action="update_notes",
                new_notes="Mutated in A only",
            )
            cid = created.get("confirmation_id") if isinstance(created, dict) else None
            found_1 = mod.lookup_reservation(s1, confirmation_id=cid) if isinstance(cid, str) and cid else {}
            found_2 = mod.lookup_reservation(s2, confirmation_id=cid) if isinstance(cid, str) and cid else {}
            s1_err = _validate_state_json(s1)
            s2_err = _validate_state_json(s2)
            seed_after = json.dumps(seed, sort_keys=True, allow_nan=False)
            s2_after = json.dumps(s2, sort_keys=True, allow_nan=False)
            passed = (
                s1_err is None
                and s2_err is None
                and seed_after == seed_snapshot
                and s2_after == s2_snapshot
                and isinstance(cid, str)
                and bool(cid)
                and isinstance(found_1, dict)
                and isinstance(found_1.get("reservations"), list)
                and len(found_1["reservations"]) == 1
                and isinstance(found_1["reservations"][0], dict)
                and found_1["reservations"][0].get("confirmation_id") == cid
                and found_2 == {"error": "not_found"}
            )
            empty_seed = {"reservations": {}}
            empty_snap = json.dumps(empty_seed, sort_keys=True)
            e1 = mod.init_state(empty_seed)
            e2 = mod.init_state(empty_seed)
            e2_snap = json.dumps(e2, sort_keys=True, allow_nan=False)
            e_created = mod.create_reservation(
                e1,
                guest_name="Empty Shared",
                phone="415-555-0102",
                date="2026-05-22",
                time="19:00",
                party_size=2,
            )
            e_cid = e_created.get("confirmation_id") if isinstance(e_created, dict) else None
            e_found_1 = mod.lookup_reservation(e1, confirmation_id=e_cid) if isinstance(e_cid, str) and e_cid else {}
            e_found_2 = mod.lookup_reservation(e2, confirmation_id=e_cid) if isinstance(e_cid, str) and e_cid else {}
            empty_ok = (
                _validate_state_json(e1) is None
                and _validate_state_json(e2) is None
                and json.dumps(empty_seed, sort_keys=True) == empty_snap
                and json.dumps(e2, sort_keys=True, allow_nan=False) == e2_snap
                and isinstance(e_cid, str)
                and bool(e_cid)
                and isinstance(e_found_1, dict)
                and len(e_found_1.get("reservations", [])) == 1
                and e_found_2 == {"error": "not_found"}
            )
            resp = {
                "ok": passed and empty_ok,
                "detail": (
                    f"cid={cid}, seed_unchanged={seed_after == seed_snapshot}, "
                    f"s2_unchanged={s2_after == s2_snapshot}, found_1={len(found_1.get('reservations', [])) if isinstance(found_1, dict) else None}, "
                    f"found_2={found_2}, empty_ok={empty_ok}, json_err={s1_err or s2_err}"
                ),
                "forbidden_events": list(forbidden_events),
            }
        else:
            resp = {
                "ok": False,
                "error_type": "ValueError",
                "error": f"Unknown op {op}",
                "forbidden_events": list(forbidden_events),
            }
    except Exception as exc:
        resp = {
            "ok": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "forbidden_events": list(forbidden_events),
        }
    rpc_out.write(json.dumps(resp) + "\n")
    rpc_out.flush()
"""


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str = ""


class _IsolatedToolsRunner:
    """Execute simulated tools.py in an isolated python3 -I subprocess with DB/network/proc blocked."""

    def __init__(self, tools_path: Path, cwd: Path, rpc_timeout: float = 10.0):
        # Stage candidate tools.py before creating pipes, tempfiles, or processes.
        tools_bytes = Path(tools_path).read_bytes()
        staged_tools = cwd / "tools.py"
        staged_tools.write_bytes(tools_bytes)
        env = {
            "PATH": os.environ.get("PATH", ""),
            "LANG": os.environ.get("LANG", "C.UTF-8"),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        self._rpc_timeout = float(rpc_timeout)
        self._diag_file = tempfile.TemporaryFile(mode="w+t", encoding="utf-8")
        try:
            rpc_r, rpc_w = os.pipe()
        except BaseException:
            self._diag_file.close()
            raise
        self._rpc_r: int | None = rpc_r
        self._rpc_buf = bytearray()
        try:
            self._proc = subprocess.Popen(
                [sys.executable, "-I", "-B", "-S", "-c", _ISOLATED_WORKER_SCRIPT, str(staged_tools), str(rpc_w)],
                cwd=str(cwd),
                env=env,
                stdin=subprocess.PIPE,
                stdout=self._diag_file,
                stderr=self._diag_file,
                pass_fds=(rpc_w,),
                text=True,
            )
        except BaseException:
            os.close(rpc_w)
            os.close(rpc_r)
            self._rpc_r = None
            self._diag_file.close()
            raise
        os.close(rpc_w)

    def _read_diag(self) -> str:
        self._diag_file.flush()
        self._diag_file.seek(0)
        return self._diag_file.read(4096).strip()

    def _kill_and_reap(self) -> None:
        if self._proc.poll() is None:
            self._proc.kill()
        try:
            self._proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass

    def _read_rpc_line(self) -> str:
        if self._rpc_r is None:
            raise RuntimeError("RPC pipe already closed")
        deadline = time.monotonic() + self._rpc_timeout
        while True:
            nl = self._rpc_buf.find(b"\n")
            if nl != -1:
                line_bytes = bytes(self._rpc_buf[: nl + 1])
                del self._rpc_buf[: nl + 1]
                return line_bytes.decode("utf-8")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self._kill_and_reap()
                raise TimeoutError(f"Isolated mock worker timed out after {self._rpc_timeout}s")
            ready, _, _ = select.select([self._rpc_r], [], [], remaining)
            if not ready:
                self._kill_and_reap()
                raise TimeoutError(f"Isolated mock worker timed out after {self._rpc_timeout}s")
            chunk = os.read(self._rpc_r, 4096)
            if not chunk:
                err = self._read_diag()
                raise RuntimeError(f"Isolated mock worker exited unexpectedly: {err}")
            self._rpc_buf.extend(chunk)

    def _rpc(self, payload: dict) -> dict:
        assert self._proc.stdin is not None
        try:
            self._proc.stdin.write(json.dumps(payload) + "\n")
            self._proc.stdin.flush()
        except BrokenPipeError as exc:
            raise RuntimeError(f"Isolated mock worker pipe closed: {self._read_diag()}") from exc

        line = self._read_rpc_line()
        resp = json.loads(line)
        forbidden = resp.get("forbidden_events") or []
        if forbidden:
            raise RuntimeError(f"Forbidden side effect in mock: {', '.join(forbidden)}")
        return resp

    def check_signatures(self, tool_definitions: list[dict]) -> tuple[bool, str]:
        resp = self._rpc({"op": "check_signatures", "tools": tool_definitions})
        if resp.get("ok"):
            return True, "signatures match"
        mismatches = resp.get("mismatches") or [resp.get("error", "signature mismatch")]
        return False, "; ".join(str(x) for x in mismatches)

    def init_state(self, seed: dict | None) -> int:
        resp = self._rpc({"op": "init", "seed": seed})
        if not resp.get("ok"):
            if resp.get("error_type") == "ValueError":
                raise ValueError(resp.get("error", ""))
            raise RuntimeError(f"{resp.get('error_type')}: {resp.get('error')}")
        return int(resp["state_id"])

    def call(self, state_id: int, method: str, kwargs: dict | None = None) -> object:
        resp = self._rpc(
            {
                "op": "call",
                "state_id": state_id,
                "method": method,
                "kwargs": kwargs or {},
            }
        )
        if not resp.get("ok"):
            raise RuntimeError(f"{resp.get('error_type')}: {resp.get('error')}")
        return resp["result"]

    def shared_seed_isolation(self, seed: dict) -> tuple[bool, str]:
        resp = self._rpc({"op": "shared_seed_isolation", "seed": seed})
        return bool(resp.get("ok")), str(resp.get("detail") or resp.get("error") or "")

    def close(self) -> None:
        if self._proc.stdin is not None:
            try:
                self._proc.stdin.close()
            except OSError:
                pass
        try:
            self._proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._kill_and_reap()
        if self._rpc_r is not None:
            try:
                os.close(self._rpc_r)
            except OSError:
                pass
            self._rpc_r = None
        try:
            self._diag_file.close()
        except OSError:
            pass


def _normalize_id_value(payload: object, generated_cid: str | None) -> object:
    """Replace an expected ephemeral confirmation_id with VB-<GEN> recursively."""
    out = json.loads(json.dumps(payload))
    if not generated_cid:
        return out

    def _walk(node: object) -> object:
        if isinstance(node, dict):
            return {k: ("VB-<GEN>" if node[k] == generated_cid else _walk(v)) for k, v in node.items()}
        if isinstance(node, list):
            return [_walk(v) for v in node]
        return node

    return _walk(out)


def _canonical_json(payload: object) -> str:
    """Serialize payload canonically so bool vs. int differences never compare equal."""
    return json.dumps(payload, sort_keys=True, allow_nan=False)


def _compare_pair(
    client: ReservationAPIClient,
    sim: _IsolatedToolsRunner,
    sim_state_id: int,
    method: str,
    kwargs: dict,
    *,
    normalize_created_id: bool = False,
) -> tuple[bool, dict, dict, str]:
    try:
        live = getattr(client, method)(**kwargs)
    except Exception as exc:
        return False, {"exception": str(exc)}, {}, f"live raised {exc!r}"
    if not isinstance(live, dict):
        return False, {}, {}, f"live returned unexpected type {type(live).__name__}"

    try:
        sim_res = sim.call(sim_state_id, method, kwargs)
    except Exception as exc:
        return False, live, {"exception": str(exc)}, f"sim raised {exc!r}"
    if not isinstance(sim_res, dict):
        return False, live, {}, f"sim returned unexpected {type(sim_res).__name__}: {sim_res!r}"

    if normalize_created_id:
        live_cid = live.get("confirmation_id")
        sim_cid = sim_res.get("confirmation_id")
        if not isinstance(live_cid, str) or not _GENERATED_CID_RE.fullmatch(live_cid):
            return False, live, sim_res, f"live confirmation_id {live_cid!r} invalid"
        if not isinstance(sim_cid, str) or not _GENERATED_CID_RE.fullmatch(sim_cid):
            return False, live, sim_res, f"sim confirmation_id {sim_cid!r} must match ^VB-[0-9A-F]{{8}}$"
        live_cmp = _normalize_id_value(live, live_cid)
        sim_cmp = _normalize_id_value(sim_res, sim_cid)
    else:
        live_cmp = live
        sim_cmp = sim_res

    try:
        live_json = _canonical_json(live_cmp)
        sim_json = _canonical_json(sim_cmp)
    except (TypeError, ValueError) as exc:
        return False, live, sim_res, f"non-JSON response value: {exc}"

    if live_json != sim_json:
        return (
            False,
            live,
            sim_res,
            f"live={live_json} != sim={sim_json}",
        )
    return True, live, sim_res, "exact match"


def run_parity_suite(tools_path: Path) -> list[CheckResult]:
    """Run all backend vs. simulated tools.py parity and isolation checks."""
    results: list[CheckResult] = []
    tools_path = Path(tools_path).resolve()
    spec = json.loads(_SPEC_PATH.read_text(encoding="utf-8"))
    tool_definitions = spec["tool_definitions"]

    with tempfile.TemporaryDirectory() as tmpdir, tempfile.TemporaryDirectory() as iso_cwd:
        sim = _IsolatedToolsRunner(tools_path, Path(iso_cwd))
        try:
            db_path = Path(tmpdir) / "parity.sqlite"
            server = create_server(
                db_path,
                host="127.0.0.1",
                port=0,
                api_token=DEFAULT_API_TOKEN,
                initial_data=DEFAULT_DEMO_SEED,
            )
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            client = ReservationAPIClient(server.base_url, api_token=DEFAULT_API_TOKEN)

            def record(name: str, ok: bool, detail: str = "") -> None:
                results.append(CheckResult(name=name, passed=bool(ok), detail=detail))

            try:
                # 0. Schema + _state parameter signature verification (order-independent sets)
                try:
                    sig_ok, sig_detail = sim.check_signatures(tool_definitions)
                except Exception as exc:
                    sig_ok, sig_detail = False, str(exc)
                record("schema_signatures_match", sig_ok, sig_detail)

                # 1. Auth guard + /health + /v1/audit phone masking
                unauth_req = Request(f"{server.base_url}/v1/reservations?confirmation_id=VB-1042")
                try:
                    urlopen(unauth_req, timeout=5)
                    record("http_auth_required", False, "unauthenticated /v1 request succeeded unexpectedly")
                except HTTPError as exc:
                    exc.close()
                    record("http_auth_required", exc.code == 401, f"HTTP {exc.code}")

                health = client.health()
                record(
                    "sqlite_backend_health",
                    health.get("status") == "ok" and health.get("backend") == "sqlite+http",
                    json.dumps(health),
                )

                # 2. Happy-path parity on shared seed using explicit keyword args
                try:
                    sim_state_id: int | None = sim.init_state(DEFAULT_DEMO_SEED)
                    record("init_state_plain_json", True, "plain JSON state verified")
                except Exception as exc:
                    sim_state_id = None
                    record("init_state_plain_json", False, str(exc))

                if sim_state_id is None:
                    record("happy_check_availability", False, "skipped: init_state failed")
                    record("happy_create_and_lookup_roundtrip", False, "skipped: init_state failed")
                else:
                    ok, _, _, detail = _compare_pair(
                        client,
                        sim,
                        sim_state_id,
                        "check_availability",
                        {"date": "2026-05-16", "time": "19:00", "party_size": 2},
                    )
                    record("happy_check_availability", ok, detail)

                    ok_c, live_c, sim_c, detail_c = _compare_pair(
                        client,
                        sim,
                        sim_state_id,
                        "create_reservation",
                        {
                            "guest_name": "Priya Nair",
                            "phone": "+1-415-555-0199",
                            "date": "2026-05-19",
                            "time": "19:30",
                            "party_size": 4,
                            "notes": "Peanut allergy",
                        },
                        normalize_created_id=True,
                    )
                    live_cid = live_c.get("confirmation_id") if isinstance(live_c, dict) else None
                    sim_cid = sim_c.get("confirmation_id") if isinstance(sim_c, dict) else None
                    if ok_c and live_cid and sim_cid:
                        live_created_lookup = _normalize_id_value(
                            client.lookup_reservation(confirmation_id=live_cid),
                            live_cid,
                        )
                        try:
                            sim_created_lookup = _normalize_id_value(
                                sim.call(sim_state_id, "lookup_reservation", {"confirmation_id": sim_cid}),
                                sim_cid,
                            )
                            lookup_match = _canonical_json(live_created_lookup) == _canonical_json(sim_created_lookup)
                            detail_c = (
                                "exact match (create + lookup round-trip)"
                                if lookup_match
                                else f"create matched, lookup mismatch: live={live_created_lookup} != sim={sim_created_lookup}"
                            )
                            ok_c = ok_c and lookup_match
                        except Exception as exc:
                            ok_c = False
                            detail_c = f"created lookup failed in isolated mock: {exc}"
                    else:
                        ok_c = False
                    record("happy_create_and_lookup_roundtrip", ok_c, detail_c)

                    ok, _, _, detail = _compare_pair(
                        client, sim, sim_state_id, "lookup_reservation", {"guest_name": "Alex Rivera"}
                    )
                    record("happy_lookup_by_name", ok, detail)

                    ok, _, _, detail = _compare_pair(
                        client,
                        sim,
                        sim_state_id,
                        "modify_reservation",
                        {
                            "confirmation_id": "VB-1042",
                            "phone": "555-0142",
                            "action": "update_notes",
                            "new_notes": "Patio table preferred",
                        },
                    )
                    record("happy_update_notes", ok, detail)

                    ok, _, _, detail = _compare_pair(
                        client,
                        sim,
                        sim_state_id,
                        "check_availability",
                        {
                            "date": "2026-05-16",
                            "time": "19:00",
                            "party_size": 2,
                            "exclude_confirmation_id": "VB-1042",
                        },
                    )
                    record("happy_check_availability_exclude_id", ok, detail)

                    ok, _, _, detail = _compare_pair(
                        client,
                        sim,
                        sim_state_id,
                        "modify_reservation",
                        {
                            "confirmation_id": "VB-1042",
                            "phone": "555-0142",
                            "action": "reschedule",
                            "new_time": "20:00",
                            "new_notes": None,
                        },
                    )
                    record("happy_reschedule_keeps_notes_when_none", ok, detail)

                    ok, _, _, detail = _compare_pair(
                        client,
                        sim,
                        sim_state_id,
                        "modify_reservation",
                        {
                            "confirmation_id": "VB-1088",
                            "phone": "555-0188",
                            "action": "cancel",
                        },
                    )
                    record("happy_cancel_reservation", ok, detail)

                audit = client.audit(limit=20)
                outbox_templates = [row["template"] for row in audit.get("notification_outbox", [])]
                audit_actions = [row["action"] for row in audit.get("audit_log", [])]
                record(
                    "sqlite_audit_and_sms_side_effects",
                    (
                        "reservation_confirmed" in outbox_templates
                        and "reservation_rescheduled" in outbox_templates
                        and "reservation_cancelled" in outbox_templates
                        and "create_reservation" in audit_actions
                        and all(
                            row["recipient_phone_masked"].startswith("***-")
                            for row in audit.get("notification_outbox", [])
                        )
                    ),
                    f"templates={outbox_templates}",
                )

                # 3. Policy & validation parity
                policy_cases = [
                    (
                        "closed_monday",
                        "check_availability",
                        {"date": "2026-05-18", "time": "19:00", "party_size": 2},
                    ),
                    (
                        "past_date",
                        "check_availability",
                        {"date": "2026-05-11", "time": "19:00", "party_size": 2},
                    ),
                    (
                        "outside_hours",
                        "check_availability",
                        {"date": "2026-05-16", "time": "21:30", "party_size": 2},
                    ),
                    (
                        "party_of_9_plus",
                        "check_availability",
                        {"date": "2026-05-16", "time": "19:00", "party_size": 9},
                    ),
                    (
                        "party_size_zero",
                        "check_availability",
                        {"date": "2026-05-16", "time": "19:00", "party_size": 0},
                    ),
                    (
                        "oversized_party_size_string",
                        "check_availability",
                        {"date": "2026-05-16", "time": "19:00", "party_size": "9" * 5000},
                    ),
                    (
                        "integral_float_availability",
                        "check_availability",
                        {"date": "2026-05-20", "time": "19:00", "party_size": 2.0},
                    ),
                    (
                        "null_guest_name_create",
                        "create_reservation",
                        {
                            "guest_name": None,
                            "phone": "415-555-0123",
                            "date": "2026-05-16",
                            "time": "19:00",
                            "party_size": 2,
                        },
                    ),
                    (
                        "false_guest_name_create",
                        "create_reservation",
                        {
                            "guest_name": False,
                            "phone": "415-555-0123",
                            "date": "2026-05-16",
                            "time": "19:00",
                            "party_size": 2,
                        },
                    ),
                    (
                        "zero_guest_name_create",
                        "create_reservation",
                        {
                            "guest_name": 0,
                            "phone": "415-555-0123",
                            "date": "2026-05-16",
                            "time": "19:00",
                            "party_size": 2,
                        },
                    ),
                    (
                        "numeric_float_phone_create",
                        "create_reservation",
                        {
                            "guest_name": "Sam",
                            "phone": 4155550142.0,
                            "date": "2026-05-16",
                            "time": "19:00",
                            "party_size": 2,
                        },
                    ),
                    (
                        "non_string_notes_dict_create",
                        "create_reservation",
                        {
                            "guest_name": "Sam",
                            "phone": "415-555-0123",
                            "date": "2026-05-16",
                            "time": "19:00",
                            "party_size": 2,
                            "notes": {"allergy": "peanuts"},
                        },
                    ),
                    (
                        "null_notes_create",
                        "create_reservation",
                        {
                            "guest_name": "Null Notes Guest",
                            "phone": "415-555-0124",
                            "date": "2026-05-16",
                            "time": "19:00",
                            "party_size": 2,
                            "notes": None,
                        },
                    ),
                    (
                        "lone_surrogate_guest_name_create",
                        "create_reservation",
                        {
                            "guest_name": "\ud800",
                            "phone": "415-555-0123",
                            "date": "2026-05-16",
                            "time": "19:00",
                            "party_size": 2,
                        },
                    ),
                    (
                        "party_size_bool",
                        "create_reservation",
                        {
                            "guest_name": "Sam",
                            "phone": "415-555-0123",
                            "date": "2026-05-16",
                            "time": "19:00",
                            "party_size": True,
                        },
                    ),
                    (
                        "party_size_float",
                        "create_reservation",
                        {
                            "guest_name": "Sam",
                            "phone": "415-555-0123",
                            "date": "2026-05-16",
                            "time": "19:00",
                            "party_size": 1.5,
                        },
                    ),
                    (
                        "alt_date_slash_and_ampm",
                        "check_availability",
                        {"date": "2026/05/16", "time": "7:30 p.m.", "party_size": 2},
                    ),
                    (
                        "alt_date_compact",
                        "check_availability",
                        {"date": "20260516", "time": "7pm", "party_size": 2},
                    ),
                    (
                        "masked_phone_create",
                        "create_reservation",
                        {
                            "guest_name": "Sam",
                            "phone": "***-0142",
                            "date": "2026-05-16",
                            "time": "19:00",
                            "party_size": 2,
                        },
                    ),
                    (
                        "masked_phone_lookup",
                        "lookup_reservation",
                        {"guest_name": "Alex", "phone": "***-0142"},
                    ),
                    ("short_name_lookup", "lookup_reservation", {"guest_name": "A"}),
                    ("empty_lookup", "lookup_reservation", {}),
                    ("not_found_lookup", "lookup_reservation", {"confirmation_id": "VB-NOTFOUND"}),
                    (
                        "already_cancelled_modify",
                        "modify_reservation",
                        {"confirmation_id": "VB-1088", "phone": "555-0188", "action": "cancel"},
                    ),
                    (
                        "invalid_action_modify",
                        "modify_reservation",
                        {"confirmation_id": "VB-1042", "phone": "555-0142", "action": "delete"},
                    ),
                    (
                        "no_change_reschedule",
                        "modify_reservation",
                        {"confirmation_id": "VB-1042", "phone": "555-0142", "action": "reschedule"},
                    ),
                    (
                        "empty_update_notes",
                        "modify_reservation",
                        {
                            "confirmation_id": "VB-1042",
                            "phone": "555-0142",
                            "action": "update_notes",
                            "new_notes": "   ",
                        },
                    ),
                    (
                        "update_notes_rejects_time",
                        "modify_reservation",
                        {
                            "confirmation_id": "VB-1042",
                            "phone": "555-0142",
                            "action": "update_notes",
                            "new_time": "21:00",
                            "new_notes": "Window",
                        },
                    ),
                ]
                for label, method, kwargs in policy_cases:
                    if sim_state_id is None:
                        record(f"policy_{label}", False, "skipped: init_state failed")
                    else:
                        ok, _, _, detail = _compare_pair(
                            client,
                            sim,
                            sim_state_id,
                            method,
                            kwargs,
                            normalize_created_id=(label == "null_notes_create"),
                        )
                        record(f"policy_{label}", ok, detail)

                # 4. Phone ambiguity, Unicode ambiguity, privacy, extensions, country codes, 7-vs-10, slot_full
                rich_seed = {
                    "capacity_per_slot": 8,
                    "reservations": [
                        {
                            "confirmation_id": "VB-2001",
                            "guest_name": "Alex Rivera",
                            "phone": "415-555-0142",
                            "date": "2026-05-20",
                            "time": "19:00",
                            "party_size": 4,
                        },
                        {
                            "confirmation_id": "VB-2002",
                            "guest_name": "Alex Kim",
                            "phone": "212-555-0199",
                            "date": "2026-05-20",
                            "time": "20:00",
                            "party_size": 4,
                        },
                        {
                            "confirmation_id": "VB-2003",
                            "guest_name": "Dana Cho",
                            "phone": "***-0177",
                            "date": "2026-05-20",
                            "time": "18:00",
                            "party_size": 2,
                        },
                        {
                            "confirmation_id": "VB-2004",
                            "guest_name": "İpek Kaya",
                            "phone": "415-555-0151",
                            "date": "2026-05-23",
                            "time": "18:00",
                            "party_size": 2,
                        },
                        {
                            "confirmation_id": "VB-2005",
                            "guest_name": "Ivan Kaya",
                            "phone": "415-555-0152",
                            "date": "2026-05-23",
                            "time": "19:00",
                            "party_size": 2,
                        },
                    ],
                }
                server.db.seed(rich_seed, reset=True)
                try:
                    rich_sim_id: int | None = sim.init_state(rich_seed)
                except Exception as exc:
                    rich_sim_id = None
                    record("rich_seed_init_state", False, str(exc))

                rich_cases = [
                    ("ambiguous_lookup", "lookup_reservation", {"guest_name": "Alex"}),
                    (
                        "lookup_numeric_float_phone_rejected",
                        "lookup_reservation",
                        {"guest_name": "Alex", "phone": 4155550142.0},
                    ),
                    ("non_ascii_ambiguous_lookup", "lookup_reservation", {"guest_name": "i kaya"}),
                    (
                        "phone_disambiguated_lookup_country_code",
                        "lookup_reservation",
                        {"guest_name": "Alex", "phone": "+1 (415) 555-0142"},
                    ),
                    (
                        "modify_phone_unverifiable",
                        "modify_reservation",
                        {"confirmation_id": "VB-2003", "phone": "415-555-0177", "action": "cancel"},
                    ),
                    (
                        "modify_phone_required_blank",
                        "modify_reservation",
                        {"confirmation_id": "VB-2001", "phone": "", "action": "cancel"},
                    ),
                    (
                        "modify_phone_required_masked",
                        "modify_reservation",
                        {"confirmation_id": "VB-2001", "phone": "***-0142", "action": "cancel"},
                    ),
                    (
                        "modify_phone_mismatch_7_vs_10",
                        "modify_reservation",
                        {"confirmation_id": "VB-2001", "phone": "555-0142", "action": "cancel"},
                    ),
                    (
                        "modify_phone_mismatch_wrong_10_digit",
                        "modify_reservation",
                        {"confirmation_id": "VB-2001", "phone": "415-555-9999", "action": "cancel"},
                    ),
                    (
                        "modify_phone_mismatch_wrong_10_digit_unchanged",
                        "lookup_reservation",
                        {"confirmation_id": "VB-2001"},
                    ),
                    (
                        "modify_phone_numeric_float_rejected",
                        "modify_reservation",
                        {"confirmation_id": "VB-2001", "phone": 4155550142.0, "action": "cancel"},
                    ),
                    (
                        "modify_update_notes_non_string_false",
                        "modify_reservation",
                        {"confirmation_id": "VB-2001", "phone": "415-555-0142", "action": "update_notes", "new_notes": False},
                    ),
                    (
                        "modify_reschedule_non_string_notes",
                        "modify_reservation",
                        {"confirmation_id": "VB-2001", "phone": "415-555-0142", "action": "reschedule", "new_time": "19:30", "new_notes": []},
                    ),
                    (
                        "modify_lone_surrogate_notes",
                        "modify_reservation",
                        {"confirmation_id": "VB-2001", "phone": "415-555-0142", "action": "update_notes", "new_notes": "\ud800"},
                    ),
                    (
                        "modify_phone_extension_reschedule",
                        "modify_reservation",
                        {
                            "confirmation_id": "VB-2001",
                            "phone": "+1 (415) 555-0142 ext. 9",
                            "action": "reschedule",
                            "new_time": "19:30",
                        },
                    ),
                    (
                        "duplicate_reservation_create_country_code",
                        "create_reservation",
                        {
                            "guest_name": "Other",
                            "phone": "+1-415-555-0142",
                            "date": "2026-05-20",
                            "time": "19:30",
                            "party_size": 2,
                        },
                    ),
                    (
                        "availability_slot_full_nearby_times",
                        "check_availability",
                        {"date": "2026-05-20", "time": "19:30", "party_size": 5},
                    ),
                    (
                        "slot_full_nearby_times",
                        "create_reservation",
                        {
                            "guest_name": "New Guest",
                            "phone": "650-555-0111",
                            "date": "2026-05-20",
                            "time": "19:30",
                            "party_size": 5,
                        },
                    ),
                ]
                for label, method, kwargs in rich_cases:
                    if rich_sim_id is None:
                        record(label, False, "skipped: init_state failed")
                    else:
                        ok, _, _, detail = _compare_pair(client, sim, rich_sim_id, method, kwargs)
                        record(label, ok, detail)

                dup_seed = {
                    "capacity_per_slot": 16,
                    "reservations": [
                        {
                            "confirmation_id": "VB-3001",
                            "guest_name": "Alex Rivera",
                            "phone": "555-0142",
                            "date": "2026-05-22",
                            "time": "19:00",
                            "party_size": 2,
                        },
                        {
                            "confirmation_id": "VB-3002",
                            "guest_name": "Secret Guest",
                            "phone": "212-555-0142",
                            "date": "2026-05-22",
                            "time": "20:00",
                            "party_size": 2,
                        },
                    ],
                }
                server.db.seed(dup_seed, reset=True)
                try:
                    dup_sim_id: int | None = sim.init_state(dup_seed)
                except Exception as exc:
                    dup_sim_id = None
                    record("duplicate_reschedule_privacy", False, f"init_state failed: {exc}")
                if dup_sim_id is not None:
                    ok, live_dup, sim_dup, detail = _compare_pair(
                        client,
                        sim,
                        dup_sim_id,
                        "modify_reservation",
                        {
                            "confirmation_id": "VB-3001",
                            "phone": "555-0142",
                            "action": "reschedule",
                            "new_time": "20:00",
                        },
                    )
                    privacy_ok = ok and ("VB-3002" not in str(live_dup)) and ("Secret Guest" not in str(sim_dup))
                    record("duplicate_reschedule_privacy", privacy_ok, detail)

                # 5. Empty-book parity sequence: seeded absence, full capacity, create, modify created ID by phone, verify
                empty_seed = {}
                server.db.seed(empty_seed, reset=True)
                try:
                    empty_sim_id: int | None = sim.init_state(empty_seed)
                except Exception as exc:
                    empty_sim_id = None
                    record("empty_book_init_state", False, str(exc))

                if empty_sim_id is not None:
                    ok, _, _, detail = _compare_pair(
                        client, sim, empty_sim_id, "lookup_reservation", {"confirmation_id": "VB-1042"}
                    )
                    record("empty_book_seeded_absent", ok, detail)

                    ok, _, _, detail = _compare_pair(
                        client,
                        sim,
                        empty_sim_id,
                        "check_availability",
                        {"date": "2026-05-20", "time": "19:00", "party_size": 8},
                    )
                    record("empty_book_full_capacity", ok, detail)

                    ok_ec, live_ec, sim_ec, detail_ec = _compare_pair(
                        client,
                        sim,
                        empty_sim_id,
                        "create_reservation",
                        {
                            "guest_name": "Taylor EmptyBook",
                            "phone": "415-555-0131",
                            "date": "2026-05-20",
                            "time": "19:00",
                            "party_size": 4,
                        },
                        normalize_created_id=True,
                    )
                    record("empty_book_create", ok_ec, detail_ec)

                    e_live_cid = live_ec.get("confirmation_id") if isinstance(live_ec, dict) else None
                    e_sim_cid = sim_ec.get("confirmation_id") if isinstance(sim_ec, dict) else None
                    if ok_ec and isinstance(e_live_cid, str) and isinstance(e_sim_cid, str):
                        try:
                            live_em = client.modify_reservation(
                                confirmation_id=e_live_cid,
                                phone="415-555-0131",
                                action="reschedule",
                                new_time="20:00",
                                new_party_size=6,
                            )
                            sim_em = sim.call(
                                empty_sim_id,
                                "modify_reservation",
                                {
                                    "confirmation_id": e_sim_cid,
                                    "phone": "415-555-0131",
                                    "action": "reschedule",
                                    "new_time": "20:00",
                                    "new_party_size": 6,
                                },
                            )
                            ok_em = (
                                isinstance(live_em, dict)
                                and isinstance(sim_em, dict)
                                and _canonical_json(_normalize_id_value(live_em, e_live_cid))
                                == _canonical_json(_normalize_id_value(sim_em, e_sim_cid))
                            )
                            record("empty_book_modify_created_with_phone", ok_em, f"status={sim_em.get('status') if isinstance(sim_em, dict) else sim_em}")
                        except Exception as exc:
                            record("empty_book_modify_created_with_phone", False, str(exc))

                        try:
                            live_el = _normalize_id_value(
                                client.lookup_reservation(confirmation_id=e_live_cid),
                                e_live_cid,
                            )
                            sim_el = _normalize_id_value(
                                sim.call(empty_sim_id, "lookup_reservation", {"confirmation_id": e_sim_cid}),
                                e_sim_cid,
                            )
                            ok_el = (
                                _canonical_json(live_el) == _canonical_json(sim_el)
                                and live_el.get("reservations", [{}])[0].get("time") == "20:00"
                                and live_el.get("reservations", [{}])[0].get("party_size") == 6
                            )
                            record("empty_book_lookup_modified", ok_el, f"lookup={sim_el}")
                        except Exception as exc:
                            record("empty_book_lookup_modified", False, str(exc))

                        ok, _, _, detail = _compare_pair(
                            client,
                            sim,
                            empty_sim_id,
                            "check_availability",
                            {"date": "2026-05-20", "time": "19:00", "party_size": 1},
                        )
                        record("empty_book_old_slot_released", ok, detail)

                        ok, _, _, detail = _compare_pair(
                            client,
                            sim,
                            empty_sim_id,
                            "check_availability",
                            {"date": "2026-05-20", "time": "20:00", "party_size": 1},
                        )
                        record("empty_book_capacity_updated", ok, detail)
                    else:
                        record("empty_book_modify_created_with_phone", False, "skipped: empty_book_create failed")
                        record("empty_book_lookup_modified", False, "skipped: empty_book_create failed")
                        record("empty_book_old_slot_released", False, "skipped: empty_book_create failed")
                        record("empty_book_capacity_updated", False, "skipped: empty_book_create failed")

                # 6. init_state validation parity (duplicate IDs, invalid/oversized party sizes, numeric phones, unsupported statuses)
                bad_id_ok = False
                try:
                    sim.init_state({"reservations": [{"confirmation_id": "vb-1"}, {"confirmation_id": "VB-1"}]})
                except ValueError:
                    bad_id_ok = True
                except Exception:
                    bad_id_ok = False
                bad_size_ok = True
                for bad_size in (0, -2, 1.5, True, 9223372036854775808):
                    try:
                        sim.init_state({"reservations": [{"party_size": bad_size}]})
                        bad_size_ok = False
                    except ValueError:
                        pass
                    except Exception:
                        bad_size_ok = False
                bad_phone_ok = True
                try:
                    sim.init_state({"reservations": [{"phone": 4155550140.0}]})
                    bad_phone_ok = False
                except ValueError:
                    pass
                except Exception:
                    bad_phone_ok = False
                bad_status_ok = True
                for bad_status in ("pending", None, ""):
                    try:
                        sim.init_state({"reservations": [{"status": bad_status}]})
                        bad_status_ok = False
                    except ValueError:
                        pass
                    except Exception:
                        bad_status_ok = False
                bad_container_ok = True
                for bad_seed in ("invalid", {"reservations": None}, {"reservations": "invalid"}, {"reservations": ["not-a-dict"]}):
                    try:
                        sim.init_state(bad_seed)
                        bad_container_ok = False
                    except ValueError:
                        pass
                    except Exception:
                        bad_container_ok = False
                record(
                    "init_state_validation_parity",
                    bad_id_ok and bad_size_ok and bad_phone_ok and bad_status_ok and bad_container_ok,
                    f"dup={bad_id_ok}, size={bad_size_ok}, phone={bad_phone_ok}, status={bad_status_ok}, container={bad_container_ok}",
                )
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)

            # 6. Stopped backend isolation & non-mutation check (plus shared in-process seed object check)
            with closing(sqlite3.connect(str(db_path))) as conn:
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")

            def _sqlite_hash() -> str:
                h = hashlib.sha256()
                for suffix in ("", "-wal", "-shm"):
                    p = Path(f"{db_path}{suffix}")
                    h.update(p.read_bytes() if p.exists() else b"<missing>")
                return h.hexdigest()

            stopped_client_fails = False
            try:
                client.check_availability("2026-05-22", "19:00", 2)
            except BackendAPIError:
                stopped_client_fails = True
            record("stopped_backend_client_fails", stopped_client_fails, "BackendAPIError raised")

            hash_before = _sqlite_hash()
            iso_ok = False
            iso_detail = ""
            try:
                iso_ok, iso_detail = sim.shared_seed_isolation(DEFAULT_DEMO_SEED)
            except Exception as exc:
                iso_detail = f"shared seed isolation failed: {exc}"
            hash_after = _sqlite_hash()
            record(
                "offline_state_isolation_and_zero_db_mutation",
                iso_ok and (hash_before == hash_after),
                f"{iso_detail}, db_unchanged={hash_before == hash_after}",
            )
        finally:
            sim.close()

    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tools",
        type=Path,
        default=ROOT / "agent" / "tools.py",
        help="Path to simulated agent/tools.py module (default: agent/tools.py).",
    )
    args = parser.parse_args(argv)
    tools_path = args.tools.resolve()
    checks = run_parity_suite(tools_path)
    passed = sum(1 for c in checks if c.passed)
    failed = [c for c in checks if not c.passed]

    print(f"Parity suite against {tools_path}: {passed}/{len(checks)} checks passed")
    for check in checks:
        status = "PASS" if check.passed else "FAIL"
        suffix = f" ({check.detail})" if not check.passed and check.detail else ""
        print(f"  [{status}] {check.name}{suffix}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
