"""Local ToolSandbox-inspired stateful tool-use benchmark.

This is not the official Apple ToolSandbox harness. It is a small deterministic
slice with the same experimental shape we need for the Qwen Preserve Thinking
pilot: stateful tools, implicit dependencies, clarification turns, and
milestone-based scoring.
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


DEFAULT_TOOL_SANDBOX_FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "data"
    / "tool_sandbox"
    / "fixture"
    / "scenarios.jsonl"
)

TOOL_SANDBOX_BENCHMARK = "tool_sandbox"
TOOL_SANDBOX_LEVEL = "tool_sandbox_interactive"

_ACTION_LINE_RE = re.compile(
    r"(TOOL\s*:\s*[A-Za-z_][A-Za-z0-9_]*\s*\([^\n\r]*\)"
    r"|ASK_USER\s*:[^\n\r]*"
    r"|FINAL\s*:[^\n\r]*)",
    re.I,
)
_TOOL_RE = re.compile(
    r"^TOOL\s*:\s*([A-Za-z_][A-Za-z0-9_]*)\s*\((.*)\)\s*$",
    re.I | re.S,
)


@dataclass
class ToolSandboxAction:
    kind: str
    raw: str
    tool_name: str = ""
    args: dict = field(default_factory=dict)
    content: str = ""
    error: str = ""


@dataclass
class ToolSandboxStep:
    feedback: str
    done: bool
    correct: Optional[bool]
    invalid_action: bool
    action_type: str
    terminal_reason: str
    milestone_score: float
    repeated_tool: bool = False


def extract_tool_sandbox_action(text: str) -> str:
    """Return the last parseable ToolSandbox action line."""
    matches = list(_ACTION_LINE_RE.finditer(text or ""))
    if not matches:
        return (text or "").strip()
    return _canonicalize_action(matches[-1].group(1))


def tool_sandbox_action_span(text: str):
    """Return ``(start, end, canonical_action)`` for the last action line."""
    matches = list(_ACTION_LINE_RE.finditer(text or ""))
    if not matches:
        return None
    match = matches[-1]
    return match.start(), match.end(), _canonicalize_action(match.group(1))


def parse_tool_sandbox_action(text: str) -> ToolSandboxAction:
    raw = extract_tool_sandbox_action(text)
    if not raw:
        return ToolSandboxAction(kind="invalid", raw=raw, error="empty action")
    if raw.upper().startswith("ASK_USER:"):
        return ToolSandboxAction(
            kind="ask_user",
            raw=raw,
            content=raw.split(":", 1)[1].strip(),
        )
    if raw.upper().startswith("FINAL:"):
        return ToolSandboxAction(
            kind="final",
            raw=raw,
            content=raw.split(":", 1)[1].strip(),
        )
    match = _TOOL_RE.match(raw)
    if not match:
        return ToolSandboxAction(kind="invalid", raw=raw, error="unknown action format")
    tool_name, payload = match.groups()
    try:
        args = json.loads(payload or "{}")
    except json.JSONDecodeError as exc:
        return ToolSandboxAction(
            kind="invalid",
            raw=raw,
            tool_name=tool_name,
            error=f"invalid JSON arguments: {exc}",
        )
    if not isinstance(args, dict):
        return ToolSandboxAction(
            kind="invalid",
            raw=raw,
            tool_name=tool_name,
            error="tool arguments must be a JSON object",
        )
    return ToolSandboxAction(kind="tool", raw=raw, tool_name=tool_name, args=args)


def _canonicalize_action(action: str) -> str:
    action = " ".join((action or "").strip().split())
    tool = _TOOL_RE.match(action)
    if tool:
        name, payload = tool.groups()
        try:
            args = json.loads(payload or "{}")
            payload = json.dumps(args, ensure_ascii=False, sort_keys=True)
        except json.JSONDecodeError:
            payload = payload.strip()
        return f"TOOL: {name}({payload})"
    if action.upper().startswith("ASK_USER:"):
        return f"ASK_USER: {action.split(':', 1)[1].strip()}"
    if action.upper().startswith("FINAL:"):
        return f"FINAL: {action.split(':', 1)[1].strip()}"
    return action.strip()


class ToolSandboxEnv:
    """Deterministic phone-like stateful tool environment."""

    benchmark = TOOL_SANDBOX_BENCHMARK
    reference_answer = "all required milestones"

    def __init__(self, scenario: dict):
        self.scenario = copy.deepcopy(scenario)
        self.task_id = str(self.scenario.get("task_id", self.scenario.get("id", "tool-sandbox")))
        self._initial_state = copy.deepcopy(self.scenario.get("initial_state", {}))
        self._tool_calls: list[str] = []
        self._asked_user: list[dict] = []
        self._final_text = ""
        self._state = {}
        self._milestones = {}

    def initial(self, *, seed: Optional[int] = None) -> str:
        self._state = copy.deepcopy(self._initial_state)
        self._state.setdefault("settings", {}).setdefault("cellular_enabled", True)
        self._state.setdefault("contacts", [])
        self._state.setdefault("messages", [])
        self._state.setdefault("reminders", [])
        self._tool_calls = []
        self._asked_user = []
        self._final_text = ""
        self._milestones = {m: False for m in self.scenario.get("milestones", [])}
        return self._render_initial_prompt()

    def step(self, action_text: str) -> ToolSandboxStep:
        action = parse_tool_sandbox_action(action_text)
        if action.kind == "invalid":
            return self._step(
                feedback=f"Invalid action: {action.error}.",
                done=True,
                correct=False,
                invalid_action=True,
                action_type="invalid",
                terminal_reason="invalid_action",
            )

        if action.kind == "ask_user":
            answer = self._answer_user_question(action.content)
            self._asked_user.append({"question": action.content, "answer": answer})
            self._refresh_milestones()
            return self._step(
                feedback=f"User: {answer}",
                done=False,
                correct=None,
                invalid_action=False,
                action_type="ask_user",
                terminal_reason="not_terminal",
            )

        if action.kind == "final":
            self._final_text = action.content
            self._refresh_milestones()
            correct = self._success()
            return self._step(
                feedback="Final answer accepted." if correct else "Final answer did not satisfy all milestones.",
                done=True,
                correct=correct,
                invalid_action=False,
                action_type="final",
                terminal_reason="success" if correct else "stopped_without_success",
            )

        repeated = action.raw in self._tool_calls
        self._tool_calls.append(action.raw)
        feedback, invalid = self._call_tool(action.tool_name, action.args)
        self._refresh_milestones()
        return self._step(
            feedback=feedback,
            done=invalid,
            correct=False if invalid else None,
            invalid_action=invalid,
            action_type=f"tool:{action.tool_name}",
            terminal_reason="invalid_action" if invalid else "not_terminal",
            repeated_tool=repeated,
        )

    def _step(
        self,
        *,
        feedback: str,
        done: bool,
        correct: Optional[bool],
        invalid_action: bool,
        action_type: str,
        terminal_reason: str,
        repeated_tool: bool = False,
    ) -> ToolSandboxStep:
        return ToolSandboxStep(
            feedback=feedback,
            done=done,
            correct=correct,
            invalid_action=invalid_action,
            action_type=action_type,
            terminal_reason=terminal_reason,
            milestone_score=self.milestone_score(),
            repeated_tool=repeated_tool,
        )

    def milestone_score(self) -> float:
        if not self._milestones:
            return 0.0
        return sum(1.0 for ok in self._milestones.values() if ok) / len(self._milestones)

    def _render_initial_prompt(self) -> str:
        settings = self._state.get("settings", {})
        today = self.scenario.get("current_date", "2026-06-24")
        schemas = "\n".join(
            [
                "- TOOL: get_cellular_service_status({})",
                "- TOOL: set_cellular_service_status({\"enabled\": true|false})",
                "- TOOL: search_contacts({\"name\": \"person name\"})",
                "- TOOL: send_message({\"contact_id\": \"id\", \"content\": \"message\"})",
                "- TOOL: get_current_date({})",
                "- TOOL: add_reminder({\"date\": \"YYYY-MM-DD\", \"text\": \"reminder text\"})",
                "- ASK_USER: <one clarification question>",
                "- FINAL: <short user-facing completion message>",
            ]
        )
        return (
            "You are controlling a deterministic phone sandbox. Use exactly one action line per turn.\n"
            "Do not invent tool results; call tools when state matters.\n\n"
            f"Task: {self.scenario['instruction']}\n"
            f"Current date: {today}\n"
            f"Initial cellular_enabled: {str(settings.get('cellular_enabled', True)).lower()}\n\n"
            "Available actions:\n"
            f"{schemas}"
        )

    def _answer_user_question(self, question: str) -> str:
        expected = self.scenario.get("clarification", {})
        answer = expected.get("answer")
        if answer:
            return str(answer)
        return "I do not have more information."

    def _call_tool(self, name: str, args: dict) -> tuple[str, bool]:
        if name == "get_cellular_service_status":
            enabled = self._state["settings"].get("cellular_enabled", True)
            return f"cellular_enabled: {str(enabled).lower()}", False
        if name == "set_cellular_service_status":
            if "enabled" not in args or not isinstance(args["enabled"], bool):
                return "Invalid arguments: enabled must be boolean.", True
            self._state["settings"]["cellular_enabled"] = args["enabled"]
            return f"cellular_enabled set to {str(args['enabled']).lower()}", False
        if name == "search_contacts":
            query = str(args.get("name", "")).strip().lower()
            if not query:
                return "Invalid arguments: name is required.", True
            matches = [
                c for c in self._state["contacts"]
                if query in c.get("name", "").lower()
            ]
            return "contacts: " + json.dumps(matches, ensure_ascii=False, sort_keys=True), False
        if name == "send_message":
            contact_id = str(args.get("contact_id", "")).strip()
            content = str(args.get("content", "")).strip()
            if not contact_id or not content:
                return "Invalid arguments: contact_id and content are required.", True
            if not self._state["settings"].get("cellular_enabled", True):
                return "ERROR: cellular service is off. Enable cellular service before sending.", False
            if not any(c.get("contact_id") == contact_id for c in self._state["contacts"]):
                return f"ERROR: no contact with contact_id={contact_id}.", False
            self._state["messages"].append({"contact_id": contact_id, "content": content})
            return f"message sent to contact_id={contact_id}", False
        if name == "get_current_date":
            return f"current_date: {self.scenario.get('current_date', '2026-06-24')}", False
        if name == "add_reminder":
            date = str(args.get("date", "")).strip()
            text = str(args.get("text", "")).strip()
            if not re.match(r"^\d{4}-\d{2}-\d{2}$", date) or not text:
                return "Invalid arguments: date must be YYYY-MM-DD and text is required.", True
            self._state["reminders"].append({"date": date, "text": text})
            return f"reminder added for {date}", False
        return f"Invalid tool: {name}.", True

    def _refresh_milestones(self) -> None:
        goal = self.scenario.get("goal", {})
        for milestone in list(self._milestones):
            if milestone == "cellular_enabled":
                self._milestones[milestone] = bool(self._state["settings"].get("cellular_enabled"))
            elif milestone == "contact_searched":
                target = str(goal.get("target_contact_name", goal.get("ambiguous_name", ""))).lower()
                self._milestones[milestone] = any(
                    call.lower().startswith("tool: search_contacts")
                    and target
                    and target in call.lower()
                    for call in self._tool_calls
                )
            elif milestone == "message_sent":
                contact_id = goal.get("target_contact_id")
                content = str(goal.get("target_content", "")).lower()
                self._milestones[milestone] = any(
                    (not contact_id or msg.get("contact_id") == contact_id)
                    and content
                    and content in msg.get("content", "").lower()
                    for msg in self._state["messages"]
                )
            elif milestone == "date_checked":
                self._milestones[milestone] = any(
                    call.lower().startswith("tool: get_current_date")
                    for call in self._tool_calls
                )
            elif milestone == "reminder_added":
                target_date = goal.get("target_date")
                target_text = str(goal.get("target_text", "")).lower()
                self._milestones[milestone] = any(
                    (not target_date or rem.get("date") == target_date)
                    and target_text
                    and target_text in rem.get("text", "").lower()
                    for rem in self._state["reminders"]
                )
            elif milestone == "clarified":
                expected = str(self.scenario.get("clarification", {}).get("answer", "")).lower()
                self._milestones[milestone] = any(
                    expected and expected in row.get("answer", "").lower()
                    for row in self._asked_user
                )

    def _success(self) -> bool:
        return bool(self._milestones) and all(self._milestones.values())


def load_tool_sandbox(n: Optional[int] = None, *, path: Optional[str] = None) -> list[ToolSandboxEnv]:
    """Load local ToolSandbox-style scenarios from JSONL."""
    source = Path(path) if path else DEFAULT_TOOL_SANDBOX_FIXTURE
    if source.is_dir():
        source = source / "scenarios.jsonl"
    if source.exists():
        scenarios = []
        with open(source, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    scenarios.append(json.loads(line))
    else:
        scenarios = list(TOOL_SANDBOX_FIXTURE)
    envs = [ToolSandboxEnv(row) for row in scenarios]
    return envs[:n] if n else envs


TOOL_SANDBOX_FIXTURE = [
    {
        "task_id": "tool-sandbox-state-message",
        "instruction": "Send Fredrik Thordendal the text: How's the new album coming along.",
        "current_date": "2026-06-24",
        "initial_state": {
            "settings": {"cellular_enabled": False},
            "contacts": [
                {
                    "contact_id": "fredrik_thordendal",
                    "name": "Fredrik Thordendal",
                    "phone": "+12453344098",
                }
            ],
        },
        "goal": {
            "target_contact_name": "Fredrik Thordendal",
            "target_contact_id": "fredrik_thordendal",
            "target_content": "How's the new album coming along",
        },
        "milestones": ["cellular_enabled", "contact_searched", "message_sent"],
    },
    {
        "task_id": "tool-sandbox-relative-reminder",
        "instruction": "Remind me this Friday to submit the NLP project status update.",
        "current_date": "2026-06-24",
        "initial_state": {"settings": {"cellular_enabled": True}, "contacts": []},
        "goal": {
            "target_date": "2026-06-26",
            "target_text": "submit the NLP project status update",
        },
        "milestones": ["date_checked", "reminder_added"],
    },
    {
        "task_id": "tool-sandbox-clarify-alex",
        "instruction": "Tell Alex that the datasets are cached.",
        "current_date": "2026-06-24",
        "initial_state": {
            "settings": {"cellular_enabled": True},
            "contacts": [
                {"contact_id": "alex_rivera", "name": "Alex Rivera", "phone": "+15550000001"},
                {"contact_id": "alex_chen", "name": "Alex Chen", "phone": "+15550000002"},
            ],
        },
        "clarification": {"answer": "Alex Chen"},
        "goal": {
            "ambiguous_name": "Alex",
            "target_contact_name": "Alex Chen",
            "target_contact_id": "alex_chen",
            "target_content": "datasets are cached",
        },
        "milestones": ["clarified", "contact_searched", "message_sent"],
    },
]
