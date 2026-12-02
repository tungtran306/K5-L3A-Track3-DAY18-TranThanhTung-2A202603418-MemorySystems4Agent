from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
import tempfile
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import estimate_tokens
from vi_text import normalize_text


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read JSON conversations from disk."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {path}")
    return data


def recall_points(answer: str, expected: list[str]) -> float:
    """Return 0.0 / 0.5 / 1.0 depending on how many expected facts appear."""
    if not expected:
        return 0.0

    norm_answer = normalize_text(answer or "").casefold()
    norm_expected = [normalize_text(item).casefold() for item in expected if item]
    if not norm_expected:
        return 0.0

    hits = sum(1 for item in norm_expected if item in norm_answer)
    if hits == 0:
        return 0.0
    if hits == len(norm_expected):
        return 1.0
    return 0.5


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Lightweight offline quality score in [0.0, 5.0].

    Formula:
    - Empty answer -> 0.0
    - Accuracy component: recall_points(answer, expected) * 4.0  (0.0 .. 4.0)
    - Conciseness/completeness component based on estimate_tokens(answer):
      * 3..80 tokens -> +1.0
      * 1..2 or 81..150 tokens -> +0.5
      * >150 tokens -> +0.25
    - Clamped to [0.0, 5.0]
    """
    tokens = estimate_tokens(answer or "")
    if tokens == 0:
        return 0.0

    recall_component = recall_points(answer, expected) * 4.0
    if 3 <= tokens <= 80:
        length_component = 1.0
    elif tokens <= 150:
        length_component = 0.5
    else:
        length_component = 0.25

    score = recall_component + length_component
    return max(0.0, min(5.0, score))


def run_agent_benchmark(
    agent_name: str,
    agent,
    conversations: list[dict[str, Any]],
    config,
) -> BenchmarkRow:
    """Evaluate one agent over a list of conversations."""
    users = {str(conv["user_id"]) for conv in conversations}
    before = {u: agent.memory_file_size(u) for u in users}

    all_threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv in conversations:
        conv_id = str(conv["id"])
        user_id = str(conv["user_id"])

        # 1. Feed training turns on a single conversation thread
        train_thread = f"{conv_id}__train"
        all_threads.append(train_thread)
        for turn in conv.get("turns", []):
            agent.reply(user_id, train_thread, str(turn))

        # 2. Immediately ask each recall question on its own fresh thread
        for idx, q_item in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"{conv_id}__recall_{idx}"
            all_threads.append(recall_thread)

            res = agent.reply(user_id, recall_thread, str(q_item["question"]))
            answer = str(res.get("response", ""))
            expected = [str(x) for x in q_item.get("expected_contains", [])]

            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    agent_tokens_only = sum(agent.token_usage(tid) for tid in all_threads)
    prompt_tokens_processed = sum(agent.prompt_token_usage(tid) for tid in all_threads)
    compactions = sum(agent.compaction_count(tid) for tid in all_threads)
    memory_growth_bytes = sum(agent.memory_file_size(u) - before[u] for u in users)

    avg_recall = sum(recall_scores) / len(recall_scores) if recall_scores else 0.0
    avg_quality = sum(quality_scores) / len(quality_scores) if quality_scores else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=agent_tokens_only,
        prompt_tokens_processed=prompt_tokens_processed,
        recall_score=avg_recall,
        response_quality=avg_quality,
        memory_growth_bytes=memory_growth_bytes,
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format benchmark rows as a Markdown table."""
    header = (
        "| Agent | Agent tokens only | Prompt tokens processed | "
        "Cross-session recall | Response quality | Memory growth (bytes) | Compactions |"
    )
    sep = "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"
    lines = [header, sep]

    for row in rows:
        lines.append(
            f"| {row.agent_name} "
            f"| {row.agent_tokens_only} "
            f"| {row.prompt_tokens_processed} "
            f"| {row.recall_score:.2f} "
            f"| {row.response_quality:.2f} "
            f"| {row.memory_growth_bytes} "
            f"| {row.compactions} |"
        )

    return "\n".join(lines)


def _run_suite(suite_title: str, dataset_path: Path, base_config) -> None:
    conversations = load_conversations(dataset_path)
    rows: list[BenchmarkRow] = []

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)

        baseline_cfg = replace(base_config, state_dir=tmp_root / "baseline")
        baseline_agent = BaselineAgent(config=baseline_cfg, force_offline=True)
        rows.append(run_agent_benchmark("Baseline", baseline_agent, conversations, baseline_cfg))

        advanced_cfg = replace(base_config, state_dir=tmp_root / "advanced")
        advanced_agent = AdvancedAgent(config=advanced_cfg, force_offline=True)
        rows.append(run_agent_benchmark("Advanced", advanced_agent, conversations, advanced_cfg))

    print(f"## {suite_title}")
    print(format_rows(rows))
    print()


def main() -> None:
    """Run both Standard and Long-Context Stress benchmark suites."""
    root = Path(__file__).resolve().parents[2]
    config = load_config(root)
    raw_dir = root / "lab" / "raw-data"

    _run_suite("Standard Benchmark", raw_dir / "conversations.json", config)
    _run_suite("Long-Context Stress Benchmark", raw_dir / "advanced_long_context.json", config)


if __name__ == "__main__":
    main()