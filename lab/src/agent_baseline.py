from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import estimate_tokens, extract_profile_updates
from model_provider import build_chat_model
from vi_text import normalize_text


_QUESTION_MARKERS = (
    "?",
    "tên gì",
    "tên là gì",
    "ở đâu",
    "sống ở đâu",
    "làm nghề gì",
    "làm gì",
    "công việc gì",
    "thích gì",
    "có nhớ",
    "nhớ không",
    "là gì",
    "là ai",
    "như thế nào",
)

_FIELD_QUERY_HINTS: list[tuple[str, tuple[str, ...]]] = [
    ("name", ("tên", "gọi là", "là ai")),
    ("location", ("ở đâu", "sống ở", "thành phố", "địa chỉ", "nơi ở")),
    ("profession", ("nghề", "làm gì", "công việc", "vai trò", "chức vụ")),
    ("response_style", ("style", "phong cách", "cách trả lời")),
    ("interests", ("quan tâm", "sở thích", "chủ đề")),
    ("favorite_drink", ("đồ uống", "uống gì", "cà phê", "trà")),
    ("favorite_food", ("món ăn", "ăn gì", "thích ăn")),
    ("pet", ("thú cưng", "nuôi con", "mèo", "chó")),
]


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A: within-session memory only, no persistent `User.md`."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Return the agent response and token accounting."""
        if self.force_offline or self.langchain_agent is None:
            return self._reply_offline(thread_id, message)

        # Fallback an toàn nếu sau này có bật live agent
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session is not None else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session is not None else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    @staticmethod
    def _is_question(message: str) -> bool:
        norm = normalize_text(message).casefold()
        return any(marker in norm for marker in _QUESTION_MARKERS)

    @staticmethod
    def _recall_in_session(history: list[dict[str, str]], question: str) -> str | None:
        """Chỉ tìm thông tin trong lịch sử của chính thread hiện tại."""
        norm_q = normalize_text(question).casefold()

        # 1. Tổng hợp fact từ các tin nhắn user trước đó trong cùng thread
        session_facts: dict[str, str] = {}
        prior_user_msgs: list[str] = []
        for msg in history:
            if msg.get("role") == "user":
                content = msg.get("content", "")
                prior_user_msgs.append(content)
                session_facts.update(extract_profile_updates(content))

        # 2. Thử khớp theo field cụ thể
        for field_key, hints in _FIELD_QUERY_HINTS:
            if any(h in norm_q for h in hints) and field_key in session_facts:
                return session_facts[field_key]

        # 3. Fallback: tìm từ khóa chung trong các tin nhắn user trước đó (ưu tiên mới nhất)
        q_words = {w for w in norm_q.replace("?", " ").split() if len(w) >= 3}
        if q_words:
            for prev in reversed(prior_user_msgs):
                prev_norm = normalize_text(prev).casefold()
                if any(w in prev_norm for w in q_words):
                    return prev.strip()

        return None

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """Deterministic offline path: within-session memory only."""
        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        # Baseline không có compact: mỗi lượt xử lý lại toàn bộ lịch sử session.messages
        prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)
        session.prompt_tokens_processed += prompt_tokens

        history_before = session.messages[:-1]
        if self._is_question(message):
            recalled = self._recall_in_session(history_before, message)
            if recalled:
                response = f"Theo cuộc trò chuyện này, thông tin bạn đề cập là: {recalled}."
            else:
                response = "Mình chưa có thông tin này trong cuộc trò chuyện hiện tại."
        else:
            response = "Mình đã ghi nhận thông tin này trong phiên trò chuyện hiện tại."

        session.messages.append({"role": "assistant", "content": response})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)

        return {
            "response": response,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
        }

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline."""
        raise NotImplementedError