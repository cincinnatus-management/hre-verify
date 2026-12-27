"""Standalone pure-stdlib MCP server for hre-verify.

Speaks MCP JSON-RPC 2.0 (protocolVersion 2025-06-18) over stdio (default) or
loopback Streamable HTTP (`--http [PORT]`, default 47950). Zero third-party
dependencies and zero host-specific paths.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import socket
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from hre import __version__
from hre import sdk

PROTOCOL = "2025-06-18"
DEFAULT_HTTP_PORT = 47950

TOOLS: list[dict[str, Any]] = [
    {
        "name": "hre_list_families",
        "description": "List all registered non-LLM formal reasoning families with semantic types and parameter metadata.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "hre_run_operator",
        "description": "Execute one deterministic HRE formal reasoning operator and return its typed value and SHA-256 receipt.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "operator": {"type": "string", "description": "Registered operator name (e.g. truth, dempster_shafer, deontic, causal)."},
                "arguments": {"type": "object", "description": "Keyword arguments matching the operator signature."},
            },
            "required": ["operator"],
        },
    },
    {
        "name": "hre_plan_only",
        "description": "Build an inspectable condition-driven reasoning plan without executing operators.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "intent": {"type": "string", "enum": ["assess", "choose", "explain", "revise", "learn", "explore"]},
                "question": {"type": "string"},
                "data": {"type": "object"},
                "assumptions": {"type": "object"},
            },
            "required": ["intent", "question", "data"],
        },
    },
    {
        "name": "hre_decide",
        "description": "Plan and execute a multi-formalism typed decision request with composition and SHA-256 receipt.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "intent": {"type": "string", "enum": ["assess", "choose", "explain", "revise", "learn", "explore"]},
                "question": {"type": "string"},
                "data": {"type": "object"},
                "assumptions": {"type": "object"},
                "sequence_from_feedback": {"type": "boolean"},
            },
            "required": ["intent", "question", "data"],
        },
    },
    {
        "name": "hre_verify_claims",
        "description": "Verify assertions, optional deontic norms, defeasible rules, and Dempster-Shafer evidence with explicit contradiction/ignorance/conflict flags and SHA-256 receipt.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "assertions": {"type": "array"},
                "at": {"type": "number"},
                "queries": {"type": "array"},
                "norms": {"type": "array"},
                "facts": {"type": "array"},
                "defeasible_rules": {"type": "array"},
                "dempster_shafer": {"type": "object"},
                "assumptions": {"type": "object"},
                "question": {"type": "string"},
            },
            "required": ["assertions"],
        },
    },
    {
        "name": "hre_check_gate",
        "description": "Run the hre_harness completion gate on an agent response and tool observations to flag unverified live claims backed only by proxy checks.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "response_text": {"type": "string"},
                "observations": {"type": "array"},
            },
            "required": ["response_text", "observations"],
        },
    },
]


def _validate_args(name: str, args: Any) -> dict[str, Any]:
    tool = next((t for t in TOOLS if t["name"] == name), None)
    if tool is None:
        raise KeyError(f"unknown tool {name!r}")
    if not isinstance(args, dict):
        raise ValueError("arguments must be an object")
    schema = tool["inputSchema"]
    out = {k: v for k, v in args.items() if v is not None or k in schema.get("required", [])}
    for req in schema.get("required", []):
        if out.get(req) is None:
            raise ValueError(f"{req} is required")
    for key, spec in schema.get("properties", {}).items():
        if key not in out:
            continue
        val = out[key]
        kind = spec.get("type")
        if kind == "string" and not isinstance(val, str):
            raise ValueError(f"{key} must be a string")
        elif kind == "object" and not isinstance(val, dict):
            raise ValueError(f"{key} must be an object")
        elif kind == "array" and not isinstance(val, list):
            raise ValueError(f"{key} must be an array")
        elif kind == "boolean" and type(val) is not bool:
            raise ValueError(f"{key} must be a boolean")
        elif kind == "number" and (type(val) not in (int, float) or not math.isfinite(val)):
            raise ValueError(f"{key} must be a finite number")
        if "enum" in spec and val not in spec["enum"]:
            raise ValueError(f"{key} must be one of {', '.join(spec['enum'])}")
    if name == "hre_verify_claims":
        for idx, item in enumerate(out.get("assertions") or []):
            if not isinstance(item, dict):
                raise ValueError(f"assertions[{idx}] must be an object")
    if name == "hre_check_gate":
        for idx, item in enumerate(out.get("observations") or []):
            if not isinstance(item, dict):
                raise ValueError(f"observations[{idx}] must be an object")
    return out


def dispatch_tool(name: str, raw_args: Any) -> Any:
    a = _validate_args(name, raw_args)
    if name == "hre_list_families":
        return sdk.list_families()
    if name == "hre_run_operator":
        return sdk.run_operator(a["operator"], **(a.get("arguments") or {}))
    if name == "hre_plan_only":
        return sdk.plan_only(a["intent"], a["question"], a["data"], assumptions=a.get("assumptions"))
    if name == "hre_decide":
        return sdk.decide(
            a["intent"],
            a["question"],
            a["data"],
            assumptions=a.get("assumptions"),
            sequence_from_feedback=bool(a.get("sequence_from_feedback", False)),
        )
    if name == "hre_verify_claims":
        return sdk.verify_claims(
            a["assertions"],
            at=float(a.get("at", 0.0)),
            queries=a.get("queries"),
            norms=a.get("norms"),
            facts=a.get("facts"),
            defeasible_rules=a.get("defeasible_rules"),
            dempster_shafer=a.get("dempster_shafer"),
            assumptions=a.get("assumptions"),
            question=str(a.get("question") or "Verify claims and normative/epistemic constraints"),
        )
    if name == "hre_check_gate":
        return sdk.evaluate_gate(a["response_text"], a["observations"])
    raise KeyError(f"unknown tool {name!r}")


def handle_message(msg: dict[str, Any]) -> dict[str, Any] | None:
    method, mid = msg.get("method"), msg.get("id")
    if mid is None:
        return None
    if method == "initialize":
        proto = (msg.get("params") or {}).get("protocolVersion", PROTOCOL) if isinstance(msg.get("params"), dict) else PROTOCOL
        result = {
            "protocolVersion": proto,
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "hre-reasoning-sdk", "version": __version__},
            "instructions": (
                "Deterministic non-LLM formal reasoning engine (23 families). "
                "Use hre_verify_claims or hre_decide to surface contradictions, explicit ignorance, "
                "defeasible withdrawals, and norm conflicts with SHA-256 receipts."
            ),
        }
    elif method == "tools/list":
        result = {"tools": TOOLS}
    elif method == "tools/call":
        params = msg.get("params")
        if not isinstance(params, dict):
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32602, "message": "params must be an object"}}
        try:
            raw_args = {} if params.get("arguments") is None else params.get("arguments")
            out = dispatch_tool(str(params.get("name") or ""), raw_args)
            result = {"content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False, allow_nan=False, default=str)}]}
        except Exception as exc:
            result = {"content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}], "isError": True}
    elif method == "ping":
        result = {}
    else:
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"unknown method {method}"}}
    return {"jsonrpc": "2.0", "id": mid, "result": result}


def reply_to(raw: bytes) -> dict[str, Any] | None:
    msg = None
    try:
        msg = json.loads(raw)
        if not isinstance(msg, dict):
            return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "request must be a JSON object"}}
        return handle_message(msg)
    except json.JSONDecodeError as exc:
        return {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
    except Exception as exc:
        mid = msg.get("id") if isinstance(msg, dict) else None
        if mid is None:
            return None
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32603, "message": f"{type(exc).__name__}: {exc}"}}


def serve_stdio() -> int:
    out = sys.stdout
    if hasattr(out, "reconfigure"):
        out.reconfigure(encoding="utf-8", newline="\n")
    for raw in sys.stdin.buffer:
        if not raw.strip():
            continue
        reply = reply_to(raw)
        if reply is not None:
            out.write(json.dumps(reply, ensure_ascii=False) + "\n")
            out.flush()
    return 0


def build_http_server(port: int = DEFAULT_HTTP_PORT) -> ThreadingHTTPServer:
    class Server(ThreadingHTTPServer):
        allow_reuse_address = False

        def server_bind(self):
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            super().server_bind()

        def handle_error(self, request, client_address):
            exc = sys.exc_info()[1]
            if isinstance(exc, (ConnectionAbortedError, ConnectionResetError, BrokenPipeError)):
                return
            super().handle_error(request, client_address)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send(self, code: int, body: bytes = b"", extra: dict[str, str] | None = None):
            try:
                self.send_response(code)
                headers = {"Content-Type": "application/json; charset=utf-8", "Content-Length": str(len(body))}
                if extra:
                    headers.update(extra)
                for k, v in headers.items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body)
            except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
                return

        def _allowed_hosts(self) -> set[str]:
            actual_port = self.server.server_address[1]
            return {f"127.0.0.1:{actual_port}", f"localhost:{actual_port}"}

        def do_POST(self):
            if self.headers.get("Origin") or self.headers.get("Host") not in self._allowed_hosts():
                return self._send(403, b'{"error":"loopback MCP clients only"}')
            if self.path.split("?")[0] != "/mcp":
                return self._send(404, b'{"error":"not found"}')
            raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, list):
                replies = [r for r in (reply_to(json.dumps(item).encode("utf-8")) for item in parsed) if r is not None]
                result = replies or None
            else:
                result = reply_to(raw)
            if result is None:
                return self._send(202)
            self._send(200, json.dumps(result, ensure_ascii=False).encode("utf-8"))

        def do_GET(self):
            if self.path.split("?")[0] in ("/health", "/api/health"):
                if self.headers.get("Origin"):
                    return self._send(403, b'{"error":"loopback MCP clients only"}')
                payload = json.dumps({"ok": True, "service": "hre-reasoning-sdk", "version": __version__, "pid": os.getpid()}).encode("utf-8")
                return self._send(200, payload)
            self._send(405, extra={"Allow": "POST"})

        def do_DELETE(self):
            self._send(405, extra={"Allow": "POST"})

        def log_message(self, *args):
            return

    server = Server(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    return server


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="hre-mcp", description="Standalone pure-stdlib MCP server for HRE.")
    ap.add_argument(
        "--http",
        type=int,
        nargs="?",
        const=DEFAULT_HTTP_PORT,
        metavar="PORT",
        help="Serve loopback Streamable HTTP on 127.0.0.1:PORT/mcp instead of stdio.",
    )
    ap.add_argument(
        "--print-port",
        action="store_true",
        help="With --http, print only the bound port number on stdout (useful with --http 0).",
    )
    args = ap.parse_args(argv)
    if args.http is not None:
        try:
            srv = build_http_server(args.http)
        except OSError:
            return 3
        port = srv.server_address[1]
        if args.print_port:
            print(port, flush=True)
        else:
            print(f"hre-reasoning-sdk serving http://127.0.0.1:{port}/mcp", flush=True)
        try:
            srv.serve_forever()
        finally:
            srv.server_close()
        return 0
    return serve_stdio()


if __name__ == "__main__":
    raise SystemExit(main())
