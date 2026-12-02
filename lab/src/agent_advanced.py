from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    PROFILE_FIELDS,
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_updates,
)
from model_provider import build_chat_model
from vi_text import normalize_text

_QUESTION_MARKERS = (
    "?",
    "tên gì",
    "tên là gì",
    "ở đâu",
    "sống ở đâu",
    "đang sống",
    "làm nghề gì",
    "làm gì",
    "công việc gì",
    "thích gì",
    "có nhớ",
    "nhớ không",
    "nhắc lại",
    "tóm tắt",
    "cho biết",
    "đâu mới là",
    "là gì",
    "là ai",
    "như thế nào",
)

_FIELD_QUERY_HINTS: list[tuple[str, tuple[str, ...]]] = [
    ("name", ("tên", "gọi là", "là ai")),
    ("location", ("ở đâu", "sống ở", "đang sống", "nơi sống", "chỗ ở", "thành phố", "địa chỉ", "nơi ở")),
    ("profession", ("nghề", "làm gì", "công việc", "vai trò", "chức vụ")),
    ("response_style", ("style", "phong cách", "cách trả lời", "trả lời")),
    ("interests", ("quan tâm", "sở thích", "chủ đề", "kỹ thuật")),
    ("favorite_drink", ("đồ uống", "uống gì", "thức uống", "cà phê", "trà")),
    ("favorite_food", ("món ăn", "ăn gì", "thích ăn", "đồ ăn")),
    ("pet", ("thú cưng", "nuôi con", "nuôi gì", "mèo", "chó")),
]

_STOP_WORDS = {
    "mình", "tôi", "bạn", "em", "anh", "chị", "của", "là", "gì", "ai", "đâu",
    "nào", "như", "thế", "không", "có", "đã", "đang", "sẽ", "về", "với", "cho",
    "nhắc", "lại", "hãy", "giúp", "hiện", "tại", "bây", "giờ", "thích", "yêu",
    "nhất", "cái", "con", "người", "này", "kia", "đó", "thì", "mà", "và", "hay",
    "hoặc", "ở", "trong", "ngoài", "trên", "dưới", "nhớ", "biết", "nói", "kể",
}


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B / Advanced Agent with 3 memory layers:
    1. within-session memory
    2. persistent `User.md`
    3. compact memory for long threads
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self.thread_scopes: dict[str, set[str]] = {}
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route between offline mode and live mode."""
        if self.force_offline or self.langchain_agent is None:
            return self._reply_offline(user_id, thread_id, message)
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        scoped_ids = self.thread_scopes.get(thread_id)
        if not scoped_ids:
            return self.compact_memory.compaction_count(thread_id)
        return sum(self.compact_memory.compaction_count(sid) for sid in scoped_ids)

    @staticmethod
    def _scope_thread_id(user_id: str, thread_id: str) -> str:
        return f"{user_id}::{thread_id}"

    @staticmethod
    def _parse_profile(text: str) -> tuple[dict[str, str], list[str]]:
        """Parse `User.md` into (structured_fields, notes_list)."""
        fields: dict[str, str] = {}
        notes: list[str] = []
        in_notes = False

        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("# "):
                continue
            if line.lower() == "## notes":
                in_notes = True
                continue
            if in_notes:
                note = line.lstrip("- ").strip()
                if note:
                    notes.append(note)
                continue
            if ":" in line:
                key, val = line.split(":", 1)
                k = key.strip()
                v = val.strip()
                if k in PROFILE_FIELDS and v:
                    fields[k] = v

        return fields, notes

    @staticmethod
    def _render_profile(fields: dict[str, str], notes: list[str]) -> str:
        """Render structured fields (`key: value`) + deduplicated notes to Markdown."""
        lines: list[str] = ["# User Profile"]
        for key in PROFILE_FIELDS:
            if key in fields and fields[key]:
                lines.append(f"{key}: {fields[key]}")

        if notes:
            lines.append("")
            lines.append("## Notes")
            for note in notes:
                lines.append(f"- {note}")

        return "\n".join(lines) + "\n"

    def _upsert_profile(self, user_id: str, updates: dict[str, str]) -> None:
        if not updates:
            return

        current_text = self.profile_store.read_text(user_id)
        fields, notes = self._parse_profile(current_text)

        changed = False
        for key, value in updates.items():
            clean_val = value.strip()
            if not clean_val:
                continue
            if key == "notes":
                norm_existing = {normalize_text(n).casefold() for n in notes}
                if normalize_text(clean_val).casefold() not in norm_existing:
                    notes.append(clean_val)
                    changed = True
            elif key in PROFILE_FIELDS:
                if fields.get(key) != clean_val:
                    fields[key] = clean_val
                    changed = True

        if changed:
            self.profile_store.write_text(user_id, self._render_profile(fields, notes))

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Deterministic advanced path following the 7-step contract."""
        scoped_tid = self._scope_thread_id(user_id, thread_id)
        self.thread_scopes.setdefault(thread_id, set()).add(scoped_tid)

        # 1. Trích stable profile facts
        updates = extract_profile_updates(message)

        # 2. Lưu/cập nhật vào User.md
        self._upsert_profile(user_id, updates)

        # 3. Append user message vào compact memory
        self.compact_memory.append(scoped_tid, "user", message)

        # 4. Đo prompt context (User.md + summary + recent messages)
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, scoped_tid)
        self.thread_prompt_tokens[thread_id] = (
            self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        )

        # 5. Sinh response dựa trên User.md + compact memory
        response = self._offline_response(user_id, scoped_tid, message)

        # 6. Append assistant reply vào compact memory
        self.compact_memory.append(scoped_tid, "assistant", response)

        # 7. Cập nhật token_usage cho lượt hiện tại
        turn_tokens = estimate_tokens(message) + estimate_tokens(response)
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + turn_tokens

        return {
            "response": response,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(self, user_id: str, scoped_tid: str) -> int:
        """Estimate context carried into one turn: User.md + summary + recent messages."""
        profile_text = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(scoped_tid)
        summary = str(ctx.get("summary", ""))
        messages: list[dict[str, str]] = ctx.get("messages", [])  # type: ignore[assignment]

        return (
            estimate_tokens(profile_text)
            + estimate_tokens(summary)
            + sum(estimate_tokens(m.get("content", "")) for m in messages)
        )

    @staticmethod
    def _is_question(message: str) -> bool:
        norm = normalize_text(message).casefold()
        return any(marker in norm for marker in _QUESTION_MARKERS)

    @staticmethod
    def _extract_keywords(text: str) -> set[str]:
        norm = normalize_text(text).casefold()
        tokens = re.findall(r"[\wÀ-ỹ]+", norm)
        return {t for t in tokens if len(t) >= 2 and t not in _STOP_WORDS}

    def _offline_response(self, user_id: str, scoped_tid: str, message: str) -> str:
        """Deterministic answer using persisted User.md + thread compact memory."""
        if not self._is_question(message):
            return "Mình đã ghi nhận thông tin này vào bộ nhớ lâu dài."

        norm_q = normalize_text(message).casefold()
        profile_text = self.profile_store.read_text(user_id)
        fields, notes = self._parse_profile(profile_text)

        # 0. Nếu là yêu cầu tóm tắt hồ sơ -> trả toàn bộ các field đã lưu trong User.md
        if "tóm tắt" in norm_q and (fields or notes):
            summary_parts = [
                f"{PROFILE_FIELDS[k]}: {fields[k]}"
                for k in PROFILE_FIELDS
                if k in fields
            ]
            if notes:
                summary_parts.extend(notes[-3:])
            return "Tóm tắt thông tin của bạn: " + "; ".join(summary_parts) + "."

        # 1. Gom tất cả các field có cấu trúc khớp trong User.md
        matched: list[str] = []
        for field_key, hints in _FIELD_QUERY_HINTS:
            if any(h in norm_q for h in hints) and field_key in fields:
                label = PROFILE_FIELDS[field_key]
                matched.append(f"{label} của bạn là: {fields[field_key]}")

        if matched:
            return "; ".join(matched) + "."

        # 2. Tìm theo từ khóa trong notes (User.md) -> summary -> recent messages
        q_keywords = self._extract_keywords(message)
        if q_keywords:
            candidates: list[str] = list(reversed(notes))

            ctx = self.compact_memory.context(scoped_tid)
            summary = str(ctx.get("summary", ""))
            if summary:
                candidates.extend(
                    line.lstrip("- ").strip()
                    for line in summary.splitlines()
                    if line.strip()
                )

            messages: list[dict[str, str]] = ctx.get("messages", [])  # type: ignore[assignment]
            for msg in reversed(messages[:-1]):
                if msg.get("role") == "user" and msg.get("content"):
                    candidates.append(msg["content"].strip())

            best_candidate: str | None = None
            best_score = 0
            for cand in candidates:
                cand_keywords = self._extract_keywords(cand)
                score = len(q_keywords & cand_keywords)
                if score > best_score:
                    best_score = score
                    best_candidate = cand

            if best_candidate and best_score >= 1:
                return f"Theo thông tin mình đã lưu: {best_candidate}"

        return "Mình chưa có thông tin này trong bộ nhớ hiện tại."

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline."""
        raise NotImplementedError