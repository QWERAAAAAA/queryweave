"""下载公开客服/工单资源到 data/public/（可复现，非商业实习项目用）。

数据源：
1. Tobi-Bueck/customer-support-tickets（Hugging Face）
   IT 支持工单：type / queue / priority / subject / body / answer / tags
   → 用于推导工单分类、路由队列与优先级分布
2. bitext/Bitext-customer-support-llm-chatbot-training-dataset（Hugging Face）
   客服真实话术：instruction / category / intent / response
   → 用于话术评测集与意图覆盖度
3. Wikipedia REST summary: ITIL / Incident management (ITIL)（CC BY-SA 4.0）
   → 公开流程规范的文字依据

用法：.venv/bin/python scripts/fetch_public_data.py
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "public"
OUT.mkdir(parents=True, exist_ok=True)

HF_ROWS = "https://datasets-server.huggingface.co/rows"
HEADERS = {"User-Agent": "intern-cs-demo/1.0 (non-commercial study)"}


def fetch_json(url: str) -> dict:
    last: Exception | None = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(
                urllib.request.Request(url, headers=HEADERS), timeout=60,
            ) as resp:
                return json.loads(resp.read().decode())
        except Exception as exc:  # HF datasets-server 偶发 502，重试即可
            last = exc
            time.sleep(1 + attempt)
    raise RuntimeError(str(last))


def fetch_rows(dataset: str, count: int, page: int = 100, *, spread: bool = False) -> list[dict]:
    """spread=True 时跨数据集分段采样，避免只取到排序后的单一意图。"""
    rows: list[dict] = []
    offsets = (
        [0, 3000, 6000, 10000, 14000, 18000, 22000, 25000]
        if spread else list(range(0, count, page))
    )
    step = page if not spread else max(1, count // len(offsets))
    for offset in offsets[: len(offsets) if spread else len(offsets)]:
        params = urllib.parse.urlencode({
            "dataset": dataset, "config": "default", "split": "train",
            "offset": offset, "length": step,
        })
        try:
            data = fetch_json(f"{HF_ROWS}?{params}")
        except Exception as exc:
            print("skip offset", offset, exc)
            continue
        rows.extend(item["row"] for item in data.get("rows", []))
    return rows[:count]


def write_jsonl(name: str, rows: list[dict]) -> None:
    path = OUT / name
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{path.relative_to(ROOT)}: {len(rows)} rows")


def wiki_summary(title: str) -> dict:
    url = "https://en.wikipedia.org/api/rest_v1/page/summary/" + urllib.parse.quote(title, safe="")
    return fetch_json(url)


def main() -> None:
    tickets = fetch_rows("Tobi-Bueck/customer-support-tickets", 1000, page=100)
    write_jsonl("support_tickets.jsonl", tickets)

    bitext = fetch_rows(
        "bitext/Bitext-customer-support-llm-chatbot-training-dataset", 480,
        page=60, spread=True,
    )
    write_jsonl("bitext_utterances.jsonl", bitext)

    summaries = []
    for title in (
        "ITIL", "IT service management", "Incident management",
        "Service-level agreement", "Change management",
    ):
        try:
            item = wiki_summary(title)
            summaries.append({
                "title": item.get("title", title),
                "extract": item.get("extract", ""),
                "url": (item.get("content_urls") or {}).get("desktop", {}).get("page", ""),
            })
        except Exception as exc:
            print("wiki summary failed:", title, exc)
    (OUT / "itil_reference.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    print("data/public/itil_reference.json:", len(summaries), "summaries")

    (OUT / "SOURCES.md").write_text(
        """# 公开数据源与许可

本项目为实习练手用途（非商业），引入以下公开资源：

| 资源 | 用途 | 来源 | 许可 |
| --- | --- | --- | --- |
| Tobi-Bueck/customer-support-tickets | 工单类型/队列/优先级分布、流程目录推导、RAG 语料 | https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets | 见数据集页面声明，非商业研究使用 |
| Bitext Customer Support LLM Chatbot Training Dataset | 真实客服话术与意图标签、评测集 | https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset | CC BY-NC-SA 4.0（非商业） |
| Wikipedia: ITIL / Incident management (ITIL) / IT service management | 公开流程规范文字依据 | https://en.wikipedia.org/wiki/ITIL | CC BY-SA 4.0，署名 Wikipedia 贡献者 |

数据由 `scripts/fetch_public_data.py` 通过 Hugging Face datasets-server 与 Wikipedia REST API 下载，
经 `nanobot/customer_service/playbook.py` 推导为 `service_playbook.json`、评测集与知识库文档。
""",
        encoding="utf-8",
    )
    print("data/public/SOURCES.md written")


if __name__ == "__main__":
    main()
