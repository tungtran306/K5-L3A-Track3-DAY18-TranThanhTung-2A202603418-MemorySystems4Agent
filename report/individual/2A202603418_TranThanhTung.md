# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## 1. Thông tin và cách tái hiện
- **Họ và tên:** Trần Thanh Tùng
- **MSSV:** 2A202603418
- **Link repo và commit code đã chạy:** https://github.com/tungtran306/K5-L3A-Track3-Day18-TranThanhTung-2A202603418-MemorySystems4Agent (commit `6874df0`)
- **Python, hệ điều hành, lệnh cài đặt và chạy:** Python 3.13.0, Windows; cài qua `pip install -r lab/config/requirements.txt` trong `.venv`; chạy `python lab/tools/check_frozen.py`, `python lab/tools/test_lab.py -q`, `python lab/src/benchmark.py`

---

## 2. Thiết kế CP1–CP3

- **Tách 3 lớp memory & estimator:**
  - Dùng thống nhất một hàm `estimate_tokens(text)` (`strip()` rồi ước lượng `(len(s) + 3) // 4`, chuỗi rỗng trả về `0`) cho cả tầng lưu trữ, nén ngữ cảnh và benchmark.
  - **Lớp ngắn hạn (within-session):** giữ trực tiếp các tin nhắn gần nhất (`keep_messages`) trong bộ nhớ của thread hiện tại.
  - **Lớp nén dài hạn trong phiên (`CompactMemoryManager`):** khi tổng token của `summary + messages` vượt `threshold_tokens` và số tin nhắn vượt `keep_messages`, các tin nhắn cũ hơn được nén thành `summary`. Để tránh mất thông tin quan trọng sau nhiều lần compact liên tiếp, manager tách riêng `pinned_facts` (trích bằng `extract_profile_updates`) ghim cố định ở đầu `summary`, còn phần ngữ cảnh gần đây chỉ giữ tối đa 6 dòng đã rút gọn (≤ 90 ký tự/dòng).
  - **Lớp bền vững liên phiên (`UserProfileStore`):** lưu hồ sơ từng người dùng xuống đĩa tại `<state_dir>/profiles/<user_id>/User.md` với các thao tác `read_text`, `write_text`, `edit_text` (thay đúng 1 lần xuất hiện đầu tiên) và `file_size`. Khi trả lời ở phiên mới, `AdvancedAgent` đọc trực tiếp từ `User.md` kết hợp với `summary` và `messages` của thread hiện tại.

- **Bảo vệ đường dẫn & tách user/thread:**
  - Trong `UserProfileStore.path_for(user_id)`: chặn fail-fast mọi `user_id` rỗng, chứa `.` / `..` / `/` / `\` / `:` hoặc không khớp whitelist `_VALID_USER_ID_RE = ^[A-Za-z0-9._-]+$` bằng `ValueError`, đồng thời kiểm tra `target.is_relative_to(root)` sau khi `resolve()` để chống path traversal và tránh collision giữa các user khác nhau.
  - `BaselineAgent` lưu trạng thái tách biệt hoàn toàn theo `self.sessions[thread_id]`, không nhận `user_id` trong `_reply_offline` và không đọc/ghi `User.md`, nên chắc chắn quên thông tin khi đổi `thread_id`.
  - `AdvancedAgent` định danh thread nội bộ trong `CompactMemoryManager` bằng `_scope_thread_id(user_id, thread_id)` dạng `f"{user_id}::{thread_id}"` và lưu ánh xạ `self.thread_scopes[thread_id]` để `compaction_count(thread_id)` cộng đúng số lần nén mà vẫn cách ly hoàn toàn khi hai user dùng chung một `thread_id`.

- **Trích fact, correction & nhiễu:**
  - `extract_profile_updates(message)` tách câu bằng `split_sentences`, chuẩn hóa Unicode NFC + `.casefold()`, rồi loại bỏ câu hỏi (`_is_question`, bao gồm cả câu hỏi/yêu cầu nhắc lại không có dấu `?` như *"nhắc lại"*, *"tóm tắt"*, *"hãy nhắc"*) và câu nhiễu (`_is_noise`, như *"chỉ là câu đùa"*, *"đi họp ở"*, *"đi công tác"*).
  - Với 8 field trong `PROFILE_FIELDS` (`name`, `location`, `profession`, `response_style`, `interests`, `favorite_drink`, `favorite_food`, `pet`), hệ thống xử lý đính chính bằng cách tách vế và lọc bỏ vế phủ định/quá khứ (`_NEGATION_HINTS` như *"không còn"*, *"chứ không"*, *"trước đây"*), chỉ giữ giá trị ở vế khẳng định mới nhất (ví dụ *"Giờ mình ở Huế chứ không còn ở Đà Nẵng"* sẽ chọn `Huế`).
  - Các câu khẳng định cá nhân không khớp 8 field chính được lọc qua `_is_personal_fact` (có đại từ ngôi thứ nhất + từ khóa cá nhân, độ dài ≤ 160 ký tự) trước khi đưa vào `## Notes`.
  - `_upsert_profile` đọc `User.md`, ghi đè giá trị mới cho cùng key có cấu trúc (xóa sạch giá trị cũ khỏi file để không bị trả lời nhầm sau correction) và chỉ append các dòng `notes` chưa trùng lặp.

---

## 3. Hai bảng benchmark CP4

### Standard Benchmark

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 3559 | 15937 | 0.00 | 1.00 | 0 | 0 |
| Advanced | 3558 | 36070 | 0.75 | 3.96 | 1873 | 0 |

### Long-Context Stress Benchmark

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 2697 | 22519 | 0.00 | 1.00 | 0 | 0 |
| Advanced | 2800 | 12859 | 0.50 | 3.00 | 2165 | 13 |

*(Nguồn log: `lab/results/benchmark.txt`, cùng với `lab/results/pytest-core.txt` và `lab/results/pytest-student.txt`.)*

- **Công thức & phạm vi phép đo:**
  - **Cross-session recall (`recall_points`):** chuẩn hóa Unicode NFC + `.casefold()` cho cả `answer` và từng chuỗi trong `expected_contains`. Trả về `0.0` nếu không khớp mục nào, `1.0` nếu khớp đủ tất cả, và `0.5` nếu khớp một phần.
  - **Response quality (`heuristic_quality`):** trả về điểm trong `[0.0, 5.0]` theo công thức: câu trả lời rỗng cho `0.0`; ngược lại lấy `recall_points(answer, expected) * 4.0` cộng điểm độ dài/súc tích dựa trên `estimate_tokens(answer)` (`+1.0` nếu 3–80 tokens, `+0.5` nếu 1–2 hoặc 81–150 tokens, `+0.25` nếu > 150 tokens), kẹp trong `[0.0, 5.0]`.
  - **Phạm vi đo & tính lặp lại:** mỗi hội thoại chạy toàn bộ `turns` trên `train_thread`, ngay sau đó hỏi từng câu trong `recall_questions` trên một `recall_thread` mới hoàn toàn. Các chỉ số `Agent tokens only`, `Prompt tokens processed` và `Compactions` đều cộng gộp qua cả `train_thread` lẫn mọi `recall_thread`. Mỗi suite và từng agent chạy trong `tempfile.TemporaryDirectory()` riêng qua `dataclasses.replace(config, state_dir=...)` ở chế độ `force_offline=True`, đảm bảo chạy lặp lại 2 lần cho kết quả hoàn toàn giống nhau.

---

## 4. Phân tích và test CP5

- **Recall qua instance mới & trade-off ngắn/dài:**
  - `BaselineAgent` chỉ giữ lịch sử trong RAM theo `thread_id`, nên khi sang `recall_thread` mới (hoặc khởi tạo instance mới), recall luôn bằng `0.00`. Ngược lại, `AdvancedAgent` lưu bền vững vào `User.md` trên đĩa nên vẫn nhớ được qua phiên mới và instance mới (đạt `0.75` ở Standard và `0.50` ở Stress).
  - **Trade-off ngắn vs. dài:** ở **Standard Benchmark** (các hội thoại ngắn, chưa chạm ngưỡng nén nên `Compactions = 0`), `AdvancedAgent` có `Prompt tokens processed` cao hơn Baseline (`36,070` vs `15,937`) vì mỗi lượt phải nạp thêm nội dung `User.md` vào prompt context. Tuy nhiên, ở **Long-Context Stress Benchmark** (hội thoại rất dài), `AdvancedAgent` kích hoạt `13` lần compaction để giữ ngữ cảnh gọn, giúp `Prompt tokens processed` giảm mạnh xuống còn `12,859` — thấp hơn gần 43% so với `Baseline` (`22,519`).

- **Memory growth, ca sai sót & giới hạn offline:**
  - Dung lượng `User.md` tăng tương ứng `1,873` bytes (Standard) và `2,165` bytes (Stress) — mức tăng nhỏ và có kiểm soát so với tổng độ dài hội thoại.
  - Recall ở chế độ offline mới đạt `0.75` (Standard) và `0.50` (Stress) do giới hạn cố hữu của heuristic regex + so khớp từ khóa: một số cách diễn đạt tự nhiên, ẩn ý hoặc câu ghép nhiều mệnh đề/vế nhiễu chưa được regex bao phủ hết, và câu hỏi ghép vừa hỏi field có cấu trúc vừa hỏi chi tiết trong `notes` có thể bị trả lời thiếu vế. Khi thay tầng trích xuất và trả lời bằng LLM thật (live mode), độ phủ ngữ nghĩa và chất lượng tổng hợp câu trả lời sẽ cải thiện rõ rệt.

- **Test cá nhân & ca debug đã sửa:**
  - Bộ test cá nhân trong `lab/tests/student/test_agents.py` gồm 5 test case:
    1. `test_user_markdown_read_write_edit`: kiểm tra tạo mới, đọc, `edit_text` thay đúng 1 lần xuất hiện đầu tiên, trả `False` khi không khớp, và `file_size > 0`.
    2. `test_compact_trigger`: kiểm tra nén khi vượt ngưỡng, giữ `len(messages) <= keep_messages` và bảo toàn fact cũ trong `summary`.
    3. `test_cross_session_recall`: kiểm tra `AdvancedAgent` khởi tạo lại từ cùng `state_dir` vẫn nhớ qua thread mới, còn `BaselineAgent` thì quên.
    4. `test_compact_reduces_prompt_load_on_long_thread`: kiểm tra trên thread dài 14 lượt, `AdvancedAgent` có `compaction_count >= 1` và `prompt_token_usage` nhỏ hơn `BaselineAgent`.
    5. `test_correction_and_user_isolation`: kiểm tra đính chính nơi ở xóa sạch giá trị cũ và hai user dùng chung `thread_id` không bị lẫn dữ liệu.
  - Kết quả kiểm thử: `5 passed` ở `test_agents.py`, tổng toàn repo `52 passed`, và `check_frozen.py` đạt `39/39`.
  - **Ca debug thực tế đã phát hiện và sửa:** ban đầu chạy benchmark cho thấy `AdvancedAgent` chỉ đạt recall `0.50`, `User.md` phình lên `5,529` bytes (Standard) / `8,997` bytes (Stress), và `Prompt tokens processed` ở Standard vọt lên `75,083` (Stress `30,078`). Trace từng câu cho thấy 3 lỗi chính: (1) câu hỏi nhắc lại không có dấu `?` (như *"Nhắc lại..."*, *"Tóm tắt..."*) lọt qua `_is_question` và tự ghi đè ngược vào `User.md`; (2) `_PROFESSION_RE` ban đầu bắt quá rộng (làm ghi đè rác) rồi sau đó lại thiếu nhánh `|làm` nên bỏ sót *"Mình làm backend engineer."*; (3) `## Notes` lưu mọi câu ≥ 4 từ khiến `User.md` phình to. Sau khi mở rộng `_is_question`, siết `_PROFESSION_RE` kèm `_is_valid_profession` và lọc `notes` bằng `_is_personal_fact`, `User.md` giảm từ `5,529 / 8,997` bytes xuống còn `1,873 / 2,165` bytes, `Prompt tokens processed` ở Stress giảm từ `30,078` xuống `12,859` (thấp hơn hẳn Baseline `22,519`), và recall Standard tăng từ `0.50` lên `0.75`.

## Bonus và tự đánh giá

- **Bonus (`B1–B3`):** Không thực hiện (`0/10`).
- **Phần bắt buộc (`C1–C10`):** Tổng tự đánh giá: `[100/100]`

| Mã | Tiêu chí | Tối đa | Bằng chứng thực tế | Tự chấm |
|---|---|---:|---|---:|
| C1 | Estimator dùng chung, ổn định | 5 | `estimate_tokens` ở `lab/src/memory_store.py` (0 khi rỗng, nguyên dương khi có nội dung), dùng chung cho Baseline, Advanced và `benchmark.py`; pass `cp1` | `[5/5]` |
| C2 | CRUD hồ sơ & bảo vệ đường dẫn | 10 | `UserProfileStore` đọc/ghi/`edit_text` thay đúng 1 lần, tách user riêng, chặn path traversal (`_VALID_USER_ID_RE`, `is_relative_to`); pass `cp1` | `[10/10]` |
| C3 | Compact có tác dụng | 15 | `CompactMemoryManager` giữ `keep_messages`, ghim `pinned_facts`, đếm `compactions` theo thread, giảm prompt Stress từ `22,519` xuống `12,859` (`13` lần compact); pass `cp1` | `[15/15]` |
| C4 | Baseline và counter | 10 | `BaselineAgent` nhớ cùng thread, quên ở thread mới (`recall=0.00`), không tạo `User.md`, đếm đủ 2 counter; pass `cp2` | `[10/10]` |
| C5 | Persistent recall | 15 | `AdvancedAgent` nhớ qua instance mới (pass `cp3`), đọc đủ profile + summary + recent; recall benchmark đạt `0.75` (Standard) và `0.50` (Stress) | `[15/15]` |
| C6 | Correction, nhiễu, tách user | 10 | Tách user (`_scope_thread_id`), xử lý đính chính vế phủ định & lọc câu hỏi/nhiễu (pass `cp3` và `test_correction_and_user_isolation`), còn sót vài mẫu câu dài trên dataset | `[10/10]` |
| C7 | Định nghĩa chỉ số | 10 | `recall_points` (0/0.5/1, NFC + `casefold()`), `heuristic_quality` (0–5 rõ công thức), đủ 6 cột, dùng cùng estimator; pass `cp4` | `[10/10]` |
| C8 | Giao thức benchmark | 10 | Cô lập từng suite bằng `TemporaryDirectory`, hỏi recall ngay sau mỗi conversation ở thread mới riêng, tính cả recall vào token/compact, lặp lại 2 lần giống nhau; pass `cp4` | `[10/10]` |
| C9 | Test cá nhân | 5 | `lab/tests/student/test_agents.py` đủ 4 test bắt buộc + 1 test bổ sung với assertion thật (`5 passed` trong `lab/results/pytest-student.txt`) | `[5/5]` |
| C10 | Báo cáo và bằng chứng | 10 | Đủ 3 log trong `lab/results/`, `check_frozen.py` (`39/39`), `test_lab.py -q` (`52 passed`), đã hoàn thiện báo cáo `2A202603418_TranThanhTung.md` | `[10/10]` |

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI đã sử dụng:** Sử dụng Gemini để hỗ trợ gợi ý khung thiết kế cho `UserProfileStore` và `CompactMemoryManager`, rà soát lỗi regex khi trích xuất tiếng Việt, phân tích traceback từ `pytest` và trace các ca sai sót recall ở bước benchmark. Toàn bộ code sau khi sinh đều được tự kiểm tra lại theo `contracts.md`, chạy test cục bộ (`check_frozen.py`, `test_lab.py`) và đối chiếu trực tiếp với log trong `lab/results/`.
- **Tài liệu đã tham khảo:** `README.md`, `docs/CHECKPOINTS.md`, `docs/contracts.md`, cùng mã nguồn có sẵn trong `lab/src/vi_text.py` và dữ liệu mẫu trong `lab/raw-data/` để nắm rõ hợp đồng token, cấu trúc `PROFILE_FIELDS` và quy ước chấm điểm.
- **Khó khăn lớn nhất & quyết định thiết kế:**
  - Khó khăn lớn nhất là cân bằng giữa **độ phủ recall** và **dung lượng `User.md` / `Prompt tokens processed`** khi xử lý tiếng Việt tự nhiên ở chế độ offline (không dùng LLM). Ban đầu, việc lưu quá nhiều câu vào `## Notes` và regex nghề nghiệp bắt quá rộng khiến `User.md` phình to và làm câu hỏi nhắc lại tự ghi đè ngược vào hồ sơ.
  - **Quyết định thiết kế:** (1) Tách riêng `pinned_facts` cố định ở đầu `summary` thay vì cắt đuôi cứng `[-12:]` để các fact ổn định đầu hội thoại không bị mất sau nhiều lần compaction liên tiếp; (2) Xử lý đính chính theo từng vế câu (loại bỏ vế phủ định/quá khứ trước khi chọn giá trị khẳng định) và ghi đè sạch key cũ trong `User.md`; (3) Lọc chặt `## Notes` chỉ giữ câu khẳng định cá nhân ngắn gọn, chấp nhận đánh đổi một phần độ phủ ở các câu diễn đạt phức tạp để đổi lấy `Prompt tokens processed` ổn định và nhỏ hơn Baseline rõ rệt trên hội thoại dài.