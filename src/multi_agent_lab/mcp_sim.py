from __future__ import annotations

import difflib
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping


McpHandler = Callable[[Mapping[str, Any]], dict[str, Any]]


@dataclass(frozen=True)
class McpTool:
    name: str
    description: str
    handler: McpHandler


class SimulatedMCPServer:
    """Small JSON-RPC style MCP simulator for a deployment environment."""

    def __init__(self, repo_path: Path) -> None:
        self.repo_path = repo_path.resolve()
        self.pr_path = self.repo_path.parent / "pull_request.md"
        self._tools: dict[str, McpTool] = {}
        self.register(
            McpTool(
                "github.get_failed_action",
                "Return the failed GitHub Action alert payload.",
                self._get_failed_action,
            )
        )
        self.register(
            McpTool(
                "deployment.read_runtime_log",
                "Read the runtime error log captured by the simulated deployment.",
                self._read_runtime_log,
            )
        )
        self.register(McpTool("repo.list_files", "List source and test files in the repo.", self._list_files))
        self.register(McpTool("repo.read_file", "Read a repository file by relative path.", self._read_file))
        self.register(McpTool("sandbox.apply_patch", "Apply a safe exact-match patch.", self._apply_patch))
        self.register(McpTool("sandbox.run_tests", "Run the repository test suite locally.", self._run_tests))
        self.register(
            McpTool(
                "github.create_pull_request",
                "Create a simulated pull request artifact with patch and test evidence.",
                self._create_pull_request,
            )
        )

    def register(self, tool: McpTool) -> None:
        self._tools[tool.name] = tool

    def handle(self, message: Mapping[str, Any]) -> dict[str, Any]:
        method = message.get("method")
        message_id = message.get("id")
        params = message.get("params", {})

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": message_id,
                "result": {
                    "tools": [
                        {"name": tool.name, "description": tool.description}
                        for tool in self._tools.values()
                    ]
                },
            }

        if method != "tools/call":
            return _error(message_id, f"unsupported MCP method: {method}")

        name = str(params.get("name", ""))
        arguments = params.get("arguments", {})
        tool = self._tools.get(name)
        if not tool:
            return _error(message_id, f"unknown MCP tool: {name}")

        started = time.perf_counter()
        try:
            result = tool.handler(arguments if isinstance(arguments, Mapping) else {})
            result["duration_ms"] = round((time.perf_counter() - started) * 1000, 3)
            return {"jsonrpc": "2.0", "id": message_id, "result": result}
        except Exception as exc:  # pragma: no cover - defensive protocol path
            return _error(message_id, f"{type(exc).__name__}: {exc}")

    def _get_failed_action(self, _args: Mapping[str, Any]) -> dict[str, Any]:
        path = self.repo_path / ".github" / "alerts" / "failed_action.json"
        return {"content": path.read_text(encoding="utf-8"), "path": str(path)}

    def _read_runtime_log(self, _args: Mapping[str, Any]) -> dict[str, Any]:
        path = self.repo_path / "logs" / "runtime_error.log"
        return {"content": path.read_text(encoding="utf-8"), "path": str(path)}

    def _list_files(self, _args: Mapping[str, Any]) -> dict[str, Any]:
        files = []
        for path in sorted(self.repo_path.rglob("*")):
            if path.is_file() and _is_interesting(path):
                files.append(path.relative_to(self.repo_path).as_posix())
        return {"files": files}

    def _read_file(self, args: Mapping[str, Any]) -> dict[str, Any]:
        rel_path = str(args.get("path", ""))
        path = self._safe_path(rel_path)
        return {"path": rel_path, "content": path.read_text(encoding="utf-8")}

    def _apply_patch(self, args: Mapping[str, Any]) -> dict[str, Any]:
        rel_path = str(args.get("path", ""))
        find = str(args.get("find", ""))
        replace = str(args.get("replace", ""))
        path = self._safe_path(rel_path)
        before = path.read_text(encoding="utf-8")
        if find not in before:
            return {
                "ok": False,
                "path": rel_path,
                "diff": "",
                "message": "exact match not found; patch was not applied",
            }
        after = before.replace(find, replace, 1)
        path.write_text(after, encoding="utf-8")
        diff = "".join(
            difflib.unified_diff(
                before.splitlines(keepends=True),
                after.splitlines(keepends=True),
                fromfile=f"a/{rel_path}",
                tofile=f"b/{rel_path}",
            )
        )
        return {"ok": True, "path": rel_path, "diff": diff, "message": "patch applied"}

    def _run_tests(self, args: Mapping[str, Any]) -> dict[str, Any]:
        command = args.get("command") or [sys.executable, "-m", "pytest", "-q"]
        if not isinstance(command, list) or not all(isinstance(part, str) for part in command):
            raise ValueError("command must be a list of strings")
        completed = subprocess.run(
            command,
            cwd=self.repo_path,
            check=False,
            capture_output=True,
            text=True,
            timeout=20,
        )
        output = "\n".join(part for part in [completed.stdout, completed.stderr] if part)
        return {
            "ok": completed.returncode == 0,
            "returncode": completed.returncode,
            "command": command,
            "output": output.strip(),
        }

    def _create_pull_request(self, args: Mapping[str, Any]) -> dict[str, Any]:
        title = str(args.get("title") or "Fix deployment regression")
        body = str(args.get("body") or "")
        branch = str(args.get("branch") or "agent/self-healing-fix")
        markdown = "\n".join([f"# {title}", "", f"Branch: `{branch}`", "", body])
        self.pr_path.write_text(markdown, encoding="utf-8")
        return {
            "ok": True,
            "title": title,
            "branch": branch,
            "url": f"https://github.example.local/self-healing/pulls/{self.pr_path.stem}",
            "path": str(self.pr_path),
            "markdown": markdown,
        }

    def _safe_path(self, rel_path: str) -> Path:
        path = (self.repo_path / rel_path).resolve()
        if self.repo_path not in path.parents and path != self.repo_path:
            raise ValueError(f"path escapes repository sandbox: {rel_path}")
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(rel_path)
        return path


class SimulatedMCPClient:
    def __init__(self, server: SimulatedMCPServer) -> None:
        self.server = server
        self._next_id = 1

    def list_tools(self) -> dict[str, Any]:
        return self._send("tools/list", {})

    def call_tool(self, name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        return self._send("tools/call", {"name": name, "arguments": dict(arguments)})

    def _send(self, method: str, params: Mapping[str, Any]) -> dict[str, Any]:
        message = {"jsonrpc": "2.0", "id": self._next_id, "method": method, "params": dict(params)}
        self._next_id += 1
        response = self.server.handle(message)
        if "error" in response:
            raise RuntimeError(json.dumps(response["error"]))
        result = response.get("result", {})
        return result if isinstance(result, dict) else {"content": str(result)}


def create_mcp_client(repo_path: str | Path) -> SimulatedMCPClient:
    return SimulatedMCPClient(SimulatedMCPServer(Path(repo_path)))


def _error(message_id: object, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": message_id, "error": {"code": -32000, "message": message}}


def _is_interesting(path: Path) -> bool:
    ignored_parts = {"__pycache__", ".pytest_cache", ".git"}
    if any(part in ignored_parts for part in path.parts):
        return False
    return path.suffix in {".py", ".json", ".log", ".md", ".txt"} or path.name in {"pytest.ini"}
