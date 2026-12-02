from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore


def make_config(tmp_path: Path):
    """Build an isolated config for tests."""
    return replace(
        load_config(),
        state_dir=tmp_path,
        compact_threshold_tokens=80,
        compact_keep_messages=2,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify `User.md` can be created, updated, and edited."""
    store = UserProfileStore(tmp_path / "profiles")
    uid = "user_cp5"

    assert store.read_text(uid) == ""
    assert store.file_size(uid) == 0

    initial = "# User Profile\nname: Minh\nlocation: Đà Nẵng\nlocation: Đà Nẵng\n"
    path = store.write_text(uid, initial)
    assert path.exists()
    assert store.read_text(uid) == initial
    assert store.file_size(uid) > 0

    # Thay đúng 1 lần xuất hiện đầu tiên
    assert store.edit_text(uid, "location: Đà Nẵng", "location: Huế") is True
    updated = store.read_text(uid)
    assert updated.count("location: Huế") == 1
    assert updated.count("location: Đà Nẵng") == 1

    # Chuỗi không tồn tại trả về False
    assert store.edit_text(uid, "không tồn tại", "mới") is False


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction and preserve earlier context."""
    mgr = CompactMemoryManager(threshold_tokens=80, keep_messages=2)
    tid = "thread_compact"

    mgr.append(tid, "user", "Mình tên là Ngọc An và đang sống ở Huế.")
    for i in range(8):
        mgr.append(
            tid,
            "user",
            f"Lượt trao đổi dài số {i}: " + ("nội dung thảo luận kỹ thuật về hệ thống phân tán " * 4),
        )
        mgr.append(
            tid,
            "assistant",
            f"Phản hồi số {i}: " + ("đã ghi nhận và phân tích chi tiết các thành phần " * 3),
        )

    ctx = mgr.context(tid)
    assert mgr.compaction_count(tid) >= 1
    assert len(ctx["messages"]) <= 2
    assert "Ngọc An" in str(ctx["summary"])


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify advanced remembers across sessions and baseline does not."""
    cfg_base = make_config(tmp_path / "baseline")
    cfg_adv = make_config(tmp_path / "advanced")

    baseline = BaselineAgent(cfg_base, force_offline=True)
    advanced = AdvancedAgent(cfg_adv, force_offline=True)

    uid = "user_recall"
    intro = "Mình tên là Minh Khoa. Hiện tại mình đang sống ở Huế và làm backend engineer."
    question = "Mình tên gì và đang sống ở đâu?"

    baseline.reply(uid, "t1", intro)
    advanced.reply(uid, "t1", intro)

    # Khởi tạo lại AdvancedAgent mới trên cùng state_dir để kiểm tra bền vững trên đĩa
    advanced_reloaded = AdvancedAgent(cfg_adv, force_offline=True)

    base_ans = baseline.reply(uid, "t2", question)["response"]
    adv_ans = advanced_reloaded.reply(uid, "t2", question)["response"]

    assert "Minh Khoa" not in base_ans
    assert "Huế" not in base_ans
    assert "Minh Khoa" in adv_ans
    assert "Huế" in adv_ans
    assert advanced_reloaded.memory_file_size(uid) > 0


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Compare prompt load of baseline vs advanced on a long thread."""
    cfg_base = make_config(tmp_path / "baseline")
    cfg_adv = make_config(tmp_path / "advanced")

    baseline = BaselineAgent(cfg_base, force_offline=True)
    advanced = AdvancedAgent(cfg_adv, force_offline=True)

    uid = "user_long"
    tid = "long_thread"

    # Dùng các câu thảo luận chung (không chứa đại từ ngôi thứ nhất) để không làm phình User.md
    for i in range(14):
        msg = (
            f"Chủ đề thảo luận số {i}: hệ thống cần tối ưu hóa độ trễ truy vấn cơ sở dữ liệu, "
            "cân bằng tải giữa các cụm máy chủ và theo dõi chỉ số bộ nhớ theo thời gian thực "
            "để đảm bảo độ ổn định khi lưu lượng tăng cao."
        )
        baseline.reply(uid, tid, msg)
        advanced.reply(uid, tid, msg)

    assert advanced.compaction_count(tid) >= 1
    assert advanced.prompt_token_usage(tid) < baseline.prompt_token_usage(tid)


def test_correction_and_user_isolation(tmp_path: Path) -> None:
    """Verify profile corrections overwrite old values and users stay isolated."""
    cfg = make_config(tmp_path / "adv_iso")
    agent = AdvancedAgent(cfg, force_offline=True)

    # User A: cập nhật rồi đính chính nơi ở
    agent.reply("user_a", "shared_tid", "Mình tên là Lan Anh. Mình sống ở Đà Nẵng.")
    agent.reply("user_a", "shared_tid", "Giờ mình ở Huế chứ không còn ở Đà Nẵng.")

    # User B: dùng cùng thread_id nhưng thông tin hoàn toàn khác
    agent.reply("user_b", "shared_tid", "Mình tên là Quốc Bảo. Mình sống ở Hà Nội.")

    ans_a = agent.reply("user_a", "new_tid", "Mình tên gì và đang sống ở đâu?")["response"]
    ans_b = agent.reply("user_b", "new_tid", "Mình tên gì và đang sống ở đâu?")["response"]

    assert "Lan Anh" in ans_a
    assert "Huế" in ans_a
    assert "Đà Nẵng" not in ans_a

    assert "Quốc Bảo" in ans_b
    assert "Hà Nội" in ans_b
    assert "Lan Anh" not in ans_b