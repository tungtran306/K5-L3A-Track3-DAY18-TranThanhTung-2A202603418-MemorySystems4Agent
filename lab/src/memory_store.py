from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}


def estimate_tokens(text: str) -> int:
    """Simple token estimator (~4 chars per token)."""
    s = (text or "").strip()
    if not s:
        return 0
    return (len(s) + 3) // 4


_VALID_USER_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md`."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        uid = (user_id or "").strip()
        if not uid:
            raise ValueError("user_id must be a non-empty string")

        # Chặn trực tiếp các ký tự/chuỗi traversal và đường dẫn
        if (
            uid in {".", ".."}
            or ".." in uid
            or any(ch in uid for ch in ("/", "\\", ":"))
            or not _VALID_USER_ID_RE.fullmatch(uid)
        ):
            raise ValueError(f"Invalid user_id: {user_id!r}")

        root = self.root_dir.resolve()
        target = (root / uid / "User.md").resolve()

        # Defense-in-depth chống path traversal
        if not target.is_relative_to(root):
            raise ValueError(f"Invalid user_id path: {user_id!r}")

        return target

    def read_text(self, user_id: str) -> str:
        p = self.path_for(user_id)
        if not p.exists():
            return ""
        return p.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        p = self.path_for(user_id)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return p

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        cur = self.read_text(user_id)
        if not search_text or search_text not in cur:
            return False

        updated = cur.replace(search_text, replacement, 1)
        if updated == cur:
            return False

        self.write_text(user_id, updated)
        return True

    def file_size(self, user_id: str) -> int:
        p = self.path_for(user_id)
        return p.stat().st_size if p.exists() else 0


_NOISE_PATTERNS = (
    "chỉ là câu đùa",
    "đùa thôi",
    "nói đùa",
    "chỉ là nơi đi họp",
    "đi họp ở",
    "đi công tác",
    "ghé qua",
)

_QUESTION_PREFIXES = (
    "bạn có biết",
    "cho hỏi",
    "cho biết",
    "cho mình biết",
    "hãy nhắc",
    "hãy tóm tắt",
    "nhắc lại",
    "nhắc ngắn gọn",
    "nhắc mình",
    "tóm tắt",
    "kể lại",
    "liệt kê",
    "tại sao",
    "vì sao",
    "làm sao",
    "như thế nào",
    "ở đâu",
    "khi nào",
    "ai là",
    "cái gì",
    "đâu mới là",
)

_QUESTION_SUBSTRINGS = (
    "hãy nhắc",
    "nhắc lại",
    "nhắc ngắn gọn",
    "nhắc mình",
    "tóm tắt",
    "cho biết",
    "cho mình biết",
    "đâu mới là",
    "có nhớ",
    "nhớ không",
    "là gì",
    "tên gì",
    "ở đâu",
    "làm nghề gì",
    "con gì",
    "món gì",
    "uống gì",
)

_QUESTION_END_RE = re.compile(r"\b(?:gì|đâu|nào|ai|không)\s*[.!]?$")

_CORRECTION_HINTS = (
    "giờ chuyển sang",
    "chuyển sang",
    "mới chuyển",
    "hiện tại",
    "bây giờ",
    "giờ mình ở",
    "nay đã",
    "không còn",
)

_NEGATION_HINTS = (
    "không còn",
    "chứ không",
    "không phải ở",
    "không ở",
    "trước đây",
    "trước kia",
    "ngày trước",
    "đã rời",
    "rời khỏi",
)

# Bắt cả "Mình tên là Lan Anh" lẫn "tên của mình là DũngCT Stress"
_NAME_RE = re.compile(
    r"(?:(?i:mình|tôi|em|anh|chị)\s+(?i:tên(?:\s+là)?)"
    r"|(?i:tên(?:\s+của)?\s+(?:mình|tôi|em|anh|chị)\s+là))\s+"
    r"([A-ZÀ-Ỹ][\wÀ-ỹ]*(?:\s+[A-ZÀ-Ỹ][\wÀ-ỹ]*){0,2})"
)

_NAME_CLAUSE_RE = re.compile(
    r"tên(?:\s+của)?\s+(?:mình|tôi|em|anh|chị)\s+là",
    flags=re.IGNORECASE,
)

# Có đầy đủ |làm cho "Mình làm backend engineer.", tránh khớp các cụm nói chuyện bình thường
_PROFESSION_RE = re.compile(
    r"(?:(?:mình|tôi|em|anh|chị)\s+(?:hiện(?:\s+tại)?\s+)?(?:giờ\s+)?(?:chuyển\s+sang\s+)?"
    r"(?:đang\s+làm\s+nghề|làm\s+nghề|đang\s+làm|làm|là)"
    r"|(?:nghề(?:\s+nghiệp)?|công\s+việc)(?:\s+hiện\s+tại)?(?:\s+của\s+(?:mình|tôi))?\s+là"
    r"|(?:hiện(?:\s+tại)?\s+|giờ\s+)?chuyển\s+sang\s+làm)\s+([^.,;!?]{3,50})",
    flags=re.IGNORECASE,
)

_INVALID_PROFESSION_HINTS = (
    "việc của",
    "đúng việc",
    "nơi ở",
    "benchmark",
    "ví dụ",
    "bài tập",
    "câu hỏi",
    "của mình",
    "của bạn",
    "gì",
    "đâu",
    "nào",
)

_INVALID_VALUE_PREFIXES = (
    "và ",
    "của mình",
    "chính của mình",
    "mình thích",
    "của bạn",
    "gì",
    "đâu",
    "nào",
)

# Giữ nguyên dấu phẩy trong danh sách style; chỉ bắt "trả lời" khi đi cùng từ khóa phong cách
_STYLE_RE = re.compile(
    r"(?:(?:style\s+trả\s+lời|phong\s+cách\s+trả\s+lời|cách\s+trả\s+lời)\s*(?:mình\s+thích\s+|là\s+|nên\s+)?([^;!?]{3,100})"
    r"|trả\s+lời\s+(?:theo\s+kiểu\s+|dạng\s+)?((?:ngắn|gọn|chi\s+tiết|có\s+cấu\s+trúc|cấu\s+trúc|bullet|gạch\s+đầu\s+dòng|rõ\s+ràng)[^;!?]{0,90}))",
    flags=re.IGNORECASE,
)
_INTERESTS_RE = re.compile(
    r"(?:quan\s+tâm(?:\s+đến|\s+tới)?|mối\s+quan\s+tâm(?:\s+kỹ\s+thuật)?(?:\s+là)?|thích\s+tìm\s+hiểu(?:\s+về)?)\s+([^.,;!?]{3,80})",
    flags=re.IGNORECASE,
)
_DRINK_RE = re.compile(
    r"(?:đồ\s+uống\s+yêu\s+thích(?:\s+là)?|thích\s+uống|hay\s+uống)\s+([^.,;!?]{2,60})",
    flags=re.IGNORECASE,
)
_FOOD_RE = re.compile(
    r"(?:món\s+ăn\s+yêu\s+thích(?:\s+là)?|thích\s+ăn|mê\s+món)\s+([^.,;!?]{2,60})",
    flags=re.IGNORECASE,
)
_PET_RE = re.compile(
    r"(?:thú\s+cưng(?:\s+là)?|đang\s+nuôi|có\s+nuôi|nuôi\s+một\s+con|nuôi)\s+([^.,;!?]{2,60})",
    flags=re.IGNORECASE,
)

_FIRST_PERSON_RE = re.compile(r"\b(?:mình|tôi|em)\b")
_PERSONAL_FACT_HINTS = (
    "thích",
    "ghét",
    "dị ứng",
    "ưu tiên",
    "muốn",
    "luôn",
    "thường",
    "quen",
    "sở thích",
    "mục tiêu",
    "dự án",
    "đang học",
    "đang dùng",
    "sử dụng",
    "làm việc",
    "sinh năm",
    "tuổi",
    "nuôi",
)


def _norm_lower(text: str) -> str:
    return normalize_text(text).casefold()


def _is_question(sentence: str, norm: str) -> bool:
    if "?" in sentence:
        return True
    if any(norm.startswith(prefix) for prefix in _QUESTION_PREFIXES):
        return True
    if any(sub in norm for sub in _QUESTION_SUBSTRINGS):
        return True
    return bool(_QUESTION_END_RE.search(norm))


def _is_noise(norm: str) -> bool:
    return any(marker in norm for marker in _NOISE_PATTERNS)


def _is_valid_field_value(val: str) -> bool:
    norm = _norm_lower(val).strip(" .,:;")
    if not norm:
        return False
    return not any(norm.startswith(prefix) for prefix in _INVALID_VALUE_PREFIXES)


def _is_valid_profession(val: str, extracted_name: str | None = None) -> bool:
    if not _is_valid_field_value(val):
        return False
    norm = _norm_lower(val)
    if len(norm.split()) > 6:
        return False
    if extracted_name and norm == _norm_lower(extracted_name):
        return False
    return not any(bad in norm for bad in _INVALID_PROFESSION_HINTS)


def _is_personal_fact(norm: str) -> bool:
    words = norm.split()
    if len(words) < 4 or len(norm) > 160:
        return False
    return bool(_FIRST_PERSON_RE.search(norm)) and any(h in norm for h in _PERSONAL_FACT_HINTS)


def _pick_affirmative_location(sentence: str, locations: list[tuple[str, int]]) -> str | None:
    """Lọc bỏ địa danh nằm trong vế phủ định / quá khứ và chọn địa danh khẳng định."""
    affirmative: list[str] = []
    prev_end = 0

    for loc_name, start_idx in locations:
        leading_clause = _norm_lower(sentence[prev_end:start_idx])
        prev_end = start_idx + len(loc_name)

        if any(neg in leading_clause for neg in _NEGATION_HINTS):
            continue
        affirmative.append(loc_name)

    if not affirmative:
        return None
    return affirmative[-1]


def _extract_affirmative_pattern(
    sentence: str,
    pattern: re.Pattern[str],
    *,
    split_commas: bool = True,
    skip_name_clause: bool = False,
) -> str | None:
    """Lấy giá trị khớp regex ở vế khẳng định, bỏ qua vế phủ định / quá khứ."""
    sep = r"[,;]|\bchứ\b|\bnhưng\b" if split_commas else r";|\bchứ\b|\bnhưng\b"
    clauses = re.split(sep, sentence, flags=re.IGNORECASE)
    picked: str | None = None
    for clause in clauses:
        clean = clause.strip()
        if not clean:
            continue
        if skip_name_clause and _NAME_CLAUSE_RE.search(clean):
            continue
        if any(neg in _norm_lower(clean) for neg in _NEGATION_HINTS):
            continue
        m = pattern.search(clean)
        if m:
            val = next((g for g in m.groups() if g), "").strip(" .,:;")
            if val:
                picked = val
    return picked


def extract_profile_updates(message: str) -> dict[str, str]:
    """Convert raw user text into stable profile facts."""
    if not message or not message.strip():
        return {}

    updates: dict[str, str] = {}
    notes: list[str] = []

    for raw_sentence in split_sentences(message):
        sentence = normalize_text(raw_sentence).strip()
        if not sentence:
            continue

        norm = sentence.casefold()
        if _is_question(sentence, norm) or _is_noise(norm):
            continue

        matched_structured = False

        # 1. Tên (vd: "Mình tên là Lan Anh", "tên của mình là DũngCT Stress")
        name_match = _NAME_RE.search(sentence)
        if name_match:
            updates["name"] = name_match.group(1).strip()
            matched_structured = True

        # 2. Địa điểm: find_known_locations trả về list[tuple[str, int]]
        locations = find_known_locations(sentence)
        if locations:
            chosen_loc = _pick_affirmative_location(sentence, locations)
            if chosen_loc:
                is_correction = any(h in norm for h in _CORRECTION_HINTS)
                if is_correction or "location" not in updates:
                    updates["location"] = chosen_loc
                    matched_structured = True

        # 3. Nghề nghiệp / vai trò (khớp key "profession" trong PROFILE_FIELDS)
        profession = _extract_affirmative_pattern(
            sentence,
            _PROFESSION_RE,
            skip_name_clause=True,
        )
        if profession and _is_valid_profession(profession, updates.get("name")):
            updates["profession"] = profession
            matched_structured = True

        # 4. Các field còn lại trong PROFILE_FIELDS
        style_val = _extract_affirmative_pattern(sentence, _STYLE_RE, split_commas=False)
        if style_val and _is_valid_field_value(style_val):
            updates["response_style"] = style_val
            matched_structured = True

        for field_key, pattern in (
            ("interests", _INTERESTS_RE),
            ("favorite_drink", _DRINK_RE),
            ("favorite_food", _FOOD_RE),
            ("pet", _PET_RE),
        ):
            val = _extract_affirmative_pattern(sentence, pattern)
            if val and _is_valid_field_value(val):
                updates[field_key] = val
                matched_structured = True

        # 5. Fallback: chỉ giữ câu khẳng định ngắn có thông tin cá nhân
        if not matched_structured and _is_personal_fact(norm):
            notes.append(sentence)

    if notes:
        updates["notes"] = " ".join(notes)

    return updates


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a compact heuristic summary of older messages."""
    if not messages or max_items <= 0:
        return ""

    selected = messages[-max_items:]
    lines: list[str] = []
    seen: set[str] = set()

    for msg in selected:
        role = (msg.get("role") or "unknown").strip()
        content = " ".join((msg.get("content") or "").split())
        if not content:
            continue
        if len(content) > 90:
            content = content[:87].rstrip() + "..."
        line = f"- {role}: {content}"
        if line not in seen:
            seen.add(line)
            lines.append(line)

    return "\n".join(lines)


@dataclass
class CompactMemoryManager:
    """Compact memory for long threads."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _ensure_thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0,
                "pinned_facts": {},
                "recent_summary_lines": [],
            }
        return self.state[thread_id]

    def _thread_tokens(self, thread: dict[str, object]) -> int:
        summary = str(thread["summary"])
        messages: list[dict[str, str]] = thread["messages"]  # type: ignore[assignment]
        total = estimate_tokens(summary)
        for msg in messages:
            total += estimate_tokens(msg.get("role", "")) + estimate_tokens(msg.get("content", ""))
        return total

    def _rebuild_summary(
        self,
        pinned_facts: dict[str, str],
        recent_lines: list[str],
    ) -> str:
        parts: list[str] = []

        if pinned_facts:
            fact_items = [f"{k}: {v}" for k, v in pinned_facts.items()]
            parts.append("Stable facts: " + "; ".join(fact_items))

        if recent_lines:
            parts.extend(recent_lines)

        return "\n".join(parts)

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self._ensure_thread(thread_id)
        messages: list[dict[str, str]] = thread["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})

        if (
            self._thread_tokens(thread) > self.threshold_tokens
            and len(messages) > self.keep_messages
        ):
            if self.keep_messages > 0:
                older = messages[: -self.keep_messages]
                recent = messages[-self.keep_messages :]
            else:
                older = messages[:]
                recent = []

            # 1. Trích và ghim các fact ổn định từ tin nhắn user bị nén
            pinned_facts: dict[str, str] = thread["pinned_facts"]  # type: ignore[assignment]
            for msg in older:
                if (msg.get("role") or "").strip().lower() == "user":
                    updates = extract_profile_updates(msg.get("content", ""))
                    for k, v in updates.items():
                        if k == "notes":
                            if "notes" not in pinned_facts:
                                pinned_facts["notes"] = v[:100]
                        else:
                            pinned_facts[k] = v

            # 2. Giữ vài dòng context gần nhất (đã rút gọn <= 90 ký tự/dòng)
            new_chunk = summarize_messages(older, max_items=4)
            recent_lines: list[str] = thread["recent_summary_lines"]  # type: ignore[assignment]
            if new_chunk:
                for line in new_chunk.splitlines():
                    if line not in recent_lines:
                        recent_lines.append(line)
                recent_lines[:] = recent_lines[-6:]

            thread["summary"] = self._rebuild_summary(pinned_facts, recent_lines)
            thread["messages"] = recent
            thread["compactions"] = int(thread["compactions"]) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self.state.get(thread_id)
        if not thread:
            return {
                "messages": [],
                "summary": "",
                "compactions": 0,
            }
        return {
            "messages": list(thread["messages"]),  # type: ignore[arg-type]
            "summary": str(thread["summary"]),
            "compactions": int(thread["compactions"]),
        }

    def compaction_count(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        if not thread:
            return 0
        return int(thread["compactions"])