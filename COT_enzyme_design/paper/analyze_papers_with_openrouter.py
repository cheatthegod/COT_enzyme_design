#!/usr/bin/env python3
"""
使用 OpenRouter + OpenAI SDK 对 paper 目录下的 PDF 论文做分块解读，并输出 Markdown 报告。

核心特点：
1. 保持与用户给出的调用格式一致，使用 `from openai import OpenAI`
2. 每次都开启 reasoning，并在第二轮请求中原样回传 `reasoning_details`
3. 先做片段级笔记，再汇总成整篇论文的详细中文解读
4. 支持断点续跑，避免重复消耗 API

示例：
    export OPENROUTER_API_KEY="..."
    python analyze_papers_with_openrouter.py

    python analyze_papers_with_openrouter.py \
      --paper-dir /home/ubuntu/cqr_files/protein_design/COT_enzyme_design/paper \
      --output-dir /home/ubuntu/cqr_files/protein_design/COT_enzyme_design/paper/model_readings \
      --model openai/gpt-5.4
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

from pypdf import PdfReader

if TYPE_CHECKING:
    from openai import OpenAI


DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "openai/gpt-5.4"
DEFAULT_MAX_CHARS_PER_CHUNK = 12000
DEFAULT_REQUEST_DELAY = 1.0
DEFAULT_RETRIES = 3


@dataclass
class Chunk:
    index: int
    page_start: int
    page_end: int
    text: str


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    default_output_dir = script_dir / "model_readings"

    parser = argparse.ArgumentParser(
        description="使用 OpenRouter API 详细解读 paper 目录下的论文 PDF。"
    )
    parser.add_argument(
        "--paper-dir",
        type=Path,
        default=script_dir,
        help="论文 PDF 所在目录，默认当前脚本目录。",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_output_dir,
        help="输出目录，默认 paper/model_readings。",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("OPENROUTER_MODEL", DEFAULT_MODEL),
        help="OpenRouter 上的模型名。",
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("OPENROUTER_BASE_URL", DEFAULT_BASE_URL),
        help="API base_url。",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("OPENROUTER_API_KEY"),
        help="OpenRouter API key；默认读取环境变量 OPENROUTER_API_KEY。",
    )
    parser.add_argument(
        "--glob",
        default="*.pdf",
        help="论文文件匹配模式，默认 *.pdf。",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="最多处理多少篇论文；0 表示处理全部。",
    )
    parser.add_argument(
        "--max-chars-per-chunk",
        type=int,
        default=DEFAULT_MAX_CHARS_PER_CHUNK,
        help="单个文本块最大字符数。",
    )
    parser.add_argument(
        "--request-delay",
        type=float,
        default=DEFAULT_REQUEST_DELAY,
        help="每次 API 调用后的等待秒数。",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=DEFAULT_RETRIES,
        help="API 调用失败时的最大重试次数。",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="忽略缓存，强制重新生成片段笔记和整篇报告。",
    )
    parser.add_argument(
        "--skip-compare",
        action="store_true",
        help="只生成单篇报告，不生成跨论文对比。",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="并发处理论文的 worker 数，默认 4。",
    )
    return parser.parse_args()


def require_api_key(api_key: Optional[str]) -> str:
    if api_key:
        return api_key
    raise SystemExit(
        "未找到 OpenRouter API key。请设置环境变量 OPENROUTER_API_KEY，"
        "或通过 --api-key 传入。"
    )


def normalize_whitespace(text: str) -> str:
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def sanitize_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._-") or "paper"


def read_pdf_pages(pdf_path: Path) -> List[str]:
    reader = PdfReader(str(pdf_path))
    pages: List[str] = []
    for page in reader.pages:
        pages.append(normalize_whitespace(page.extract_text() or ""))
    return pages


def build_chunks(pages: Sequence[str], max_chars: int) -> List[Chunk]:
    chunks: List[Chunk] = []
    current_texts: List[str] = []
    current_chars = 0
    page_start = 1
    chunk_index = 1

    for page_idx, page_text in enumerate(pages, start=1):
        labeled_page = "[Page {page}]\n{content}".format(
            page=page_idx,
            content=page_text or "[该页未成功抽取出文本]",
        )
        page_len = len(labeled_page)

        if current_texts and current_chars + page_len > max_chars:
            chunks.append(
                Chunk(
                    index=chunk_index,
                    page_start=page_start,
                    page_end=page_idx - 1,
                    text="\n\n".join(current_texts),
                )
            )
            chunk_index += 1
            current_texts = []
            current_chars = 0
            page_start = page_idx

        current_texts.append(labeled_page)
        current_chars += page_len

    if current_texts:
        chunks.append(
            Chunk(
                index=chunk_index,
                page_start=page_start,
                page_end=len(pages),
                text="\n\n".join(current_texts),
            )
        )

    return chunks


def extract_message_text(message: Any) -> str:
    content = getattr(message, "content", None)
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text")
                if text:
                    parts.append(str(text))
                continue
            text = getattr(item, "text", None)
            if text:
                parts.append(str(text))
                continue
            item_content = getattr(item, "content", None)
            if item_content:
                parts.append(str(item_content))
        return "\n".join(part.strip() for part in parts if part).strip()
    return str(content).strip()


def assistant_message_payload(message: Any) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "role": "assistant",
        "content": extract_message_text(message),
    }
    reasoning_details = getattr(message, "reasoning_details", None)
    if reasoning_details is not None:
        payload["reasoning_details"] = reasoning_details
    return payload


def create_client(base_url: str, api_key: str) -> "OpenAI":
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise SystemExit(
            "缺少依赖 `openai`。请先执行：pip install openai pypdf"
        ) from exc
    return OpenAI(base_url=base_url, api_key=api_key)


def call_with_retry(
    client: OpenAI,
    model: str,
    messages: List[Dict[str, Any]],
    retries: int,
    request_delay: float,
) -> Any:
    last_error: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                extra_body={"reasoning": {"enabled": True}},
            )
            if request_delay > 0:
                time.sleep(request_delay)
            return response.choices[0].message
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if attempt == retries:
                break
            sleep_seconds = min(20.0, request_delay + attempt * 2.0)
            print(
                "[warn] API 调用失败，第 {}/{} 次重试，{} 秒后继续。错误：{}".format(
                    attempt, retries, sleep_seconds, exc
                ),
                file=sys.stderr,
            )
            time.sleep(sleep_seconds)

    assert last_error is not None
    raise last_error


def reasoning_roundtrip(
    client: OpenAI,
    model: str,
    first_user_prompt: str,
    followup_user_prompt: str,
    retries: int,
    request_delay: float,
) -> Tuple[str, str]:
    first_messages = [{"role": "user", "content": first_user_prompt}]
    first_response = call_with_retry(
        client=client,
        model=model,
        messages=first_messages,
        retries=retries,
        request_delay=request_delay,
    )

    first_text = extract_message_text(first_response)
    second_messages = [
        {"role": "user", "content": first_user_prompt},
        assistant_message_payload(first_response),
        {"role": "user", "content": followup_user_prompt},
    ]
    second_response = call_with_retry(
        client=client,
        model=model,
        messages=second_messages,
        retries=retries,
        request_delay=request_delay,
    )
    second_text = extract_message_text(second_response)
    return first_text, second_text


def chunk_prompt(paper_name: str, chunk: Chunk, chunk_text: str) -> str:
    return """你正在详细阅读论文《{paper_name}》的一个文本片段，目标是为后续整篇论文综合解读做高密度中文笔记。

请严格遵守：
1. 只根据我提供的论文原文片段分析，不要补造论文里没有出现的事实。
2. 如果某个信息在该片段中缺失，请明确写“该片段未给出”。
3. 优先关注与蛋白质设计、酶设计、结构建模、序列-结构-文本多模态建模有关的内容。
4. 输出应尽量具体，避免空泛评价。
5. 尽量引用页码范围“pp.{page_start}-{page_end}”。
6. 使用中文，字数建议 700-1400 字。

请按以下结构输出：
# 片段定位
# 这部分在整篇论文里解决什么问题
# 关键方法与技术细节
# 数据、任务与实验设定
# 关键结果或作者论证
# 对 COT enzyme design / enzyme design 的直接启发
# 该片段没有说明清楚、后续需要核对的点

论文片段如下：
=====
{chunk_text}
===== """.format(
        paper_name=paper_name,
        page_start=chunk.page_start,
        page_end=chunk.page_end,
        chunk_text=chunk_text,
    )


def chunk_followup_prompt(chunk: Chunk) -> str:
    return """继续审查同一片段，并在保留前面有效判断的基础上，补足你可能遗漏的关键信息。

这次请特别检查：
1. 是否遗漏了模型结构中的模块关系、输入输出或训练范式
2. 是否遗漏了实验设置、baseline、ablation、指标或错误案例
3. 是否充分说明了该片段对酶设计工作流的可迁移价值
4. 是否把不确定内容明确标记为“该片段未给出”

请输出“修订后的最终版本”，直接给完整内容，不要写“补充”“修订说明”等前言。
页码范围：pp.{page_start}-{page_end}""".format(
        page_start=chunk.page_start,
        page_end=chunk.page_end,
    )


def paper_synthesis_prompt(
    paper_name: str,
    pdf_path: Path,
    page_count: int,
    chunk_notes: Sequence[str],
) -> str:
    notes_blob = "\n\n".join(
        "## Chunk {idx}\n{note}".format(idx=idx, note=note)
        for idx, note in enumerate(chunk_notes, start=1)
    )
    return """你现在要把前面的分块阅读笔记整合成对整篇论文的详细中文解读，面向的读者是在做蛋白质/酶设计、想快速提炼可复用方法的研究者。

论文文件：{pdf_path}
论文简称：{paper_name}
总页数：{page_count}

整合要求：
1. 只使用我提供的分块笔记中的信息，不要编造论文细节。
2. 如果某些结论仍不确定，请明确标注“根据当前笔记无法确认”。
3. 重点回答这篇论文的方法到底是什么、为何有效、证据是否充分、对酶设计有何启发。
4. 输出是中文 Markdown，内容尽量具体，适合后续继续落地成研究计划。

请按以下结构输出：
# 一句话总览
# 论文试图解决的核心问题
# 核心方法与模型/系统架构
# 数据、任务定义与实验设计
# 主要结果与作者的证据链
# 对 COT enzyme design 的关键启发
# 这篇论文最值得复用的技术点
# 局限性、风险与复现难点
# 如果把它接到当前项目，建议优先验证的 3 件事
# 术语与概念速查

以下是分块笔记：
=====
{notes_blob}
===== """.format(
        pdf_path=pdf_path,
        paper_name=paper_name,
        page_count=page_count,
        notes_blob=notes_blob,
    )


def paper_synthesis_followup_prompt() -> str:
    return """继续检查你刚才的整篇论文解读稿。

请重点做 4 件事：
1. 补齐容易遗漏的技术细节、实验逻辑和证据链
2. 区分“作者声称有效”和“笔记中真正能支撑该结论的证据”
3. 让“对 COT enzyme design 的关键启发”部分更可执行
4. 保持中文 Markdown，输出修订后的最终完整版本

直接给最终稿，不要写额外解释。"""


def comparison_prompt(report_entries: Sequence[Tuple[str, str]]) -> str:
    report_blob = "\n\n".join(
        "## {name}\n{report}".format(name=name, report=report)
        for name, report in report_entries
    )
    return """下面是多篇论文的详细解读稿。请从“酶设计/蛋白质设计工作流”的角度做跨论文比较，帮助研究者快速理解这些工作之间的关系。

要求：
1. 只根据给定内容比较，不要补造论文没有给出的实验细节。
2. 输出中文 Markdown。
3. 重点比较：问题设定、输入模态、模型结构、训练方式、评测方式、适合接入酶设计流程的环节。

请按以下结构输出：
# 总体观察
# 每篇论文的一句话定位
# 共同趋势
# 关键差异
# 哪些思路最适合接入 COT enzyme design
# 推荐阅读顺序
# 一个可执行的后续研究路线图

论文解读稿如下：
=====
{report_blob}
===== """.format(report_blob=report_blob)


def comparison_followup_prompt() -> str:
    return """继续完善跨论文比较稿。

请特别检查：
1. 是否明确比较了各论文的输入模态和输出目标
2. 是否把“适合接入酶设计流程”的理由说具体了
3. 是否给出了可执行的研究路线图，而不是泛泛建议

输出修订后的最终完整版本。"""


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.strip() + "\n", encoding="utf-8")


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip()


def analyze_single_paper(
    client: OpenAI,
    model: str,
    pdf_path: Path,
    output_dir: Path,
    max_chars_per_chunk: int,
    retries: int,
    request_delay: float,
    force: bool,
) -> Tuple[str, str]:
    pages = read_pdf_pages(pdf_path)
    chunks = build_chunks(pages, max_chars=max_chars_per_chunk)
    paper_name = pdf_path.stem
    paper_slug = sanitize_name(pdf_path.stem)
    paper_out_dir = output_dir / paper_slug
    paper_out_dir.mkdir(parents=True, exist_ok=True)

    metadata = {
        "paper_name": paper_name,
        "pdf_path": str(pdf_path),
        "page_count": len(pages),
        "chunk_count": len(chunks),
        "model": model,
    }
    write_text(
        paper_out_dir / "metadata.json",
        json.dumps(metadata, ensure_ascii=False, indent=2),
    )

    chunk_notes: List[str] = []
    for chunk in chunks:
        chunk_path = paper_out_dir / "chunks" / "chunk_{:02d}.md".format(chunk.index)
        if chunk_path.exists() and not force:
            note = read_text(chunk_path)
            print(
                "[cache] {} chunk {:02d} 直接复用".format(paper_name, chunk.index),
                flush=True,
            )
        else:
            print(
                "[run] {} chunk {:02d} pages {}-{}".format(
                    paper_name, chunk.index, chunk.page_start, chunk.page_end
                ),
                flush=True,
            )
            _, note = reasoning_roundtrip(
                client=client,
                model=model,
                first_user_prompt=chunk_prompt(paper_name, chunk, chunk.text),
                followup_user_prompt=chunk_followup_prompt(chunk),
                retries=retries,
                request_delay=request_delay,
            )
            write_text(chunk_path, note)
        chunk_notes.append(note)

    report_path = paper_out_dir / "report.md"
    if report_path.exists() and not force:
        report = read_text(report_path)
        print("[cache] {} 整篇报告直接复用".format(paper_name), flush=True)
    else:
        print("[run] {} 整篇综合解读".format(paper_name), flush=True)
        _, report = reasoning_roundtrip(
            client=client,
            model=model,
            first_user_prompt=paper_synthesis_prompt(
                paper_name=paper_name,
                pdf_path=pdf_path,
                page_count=len(pages),
                chunk_notes=chunk_notes,
            ),
            followup_user_prompt=paper_synthesis_followup_prompt(),
            retries=retries,
            request_delay=request_delay,
        )
        write_text(report_path, report)

    return paper_name, report


def analyze_single_paper_task(
    model: str,
    base_url: str,
    api_key: str,
    pdf_path: Path,
    output_dir: Path,
    max_chars_per_chunk: int,
    retries: int,
    request_delay: float,
    force: bool,
) -> Tuple[str, str]:
    client = create_client(base_url=base_url, api_key=api_key)
    return analyze_single_paper(
        client=client,
        model=model,
        pdf_path=pdf_path,
        output_dir=output_dir,
        max_chars_per_chunk=max_chars_per_chunk,
        retries=retries,
        request_delay=request_delay,
        force=force,
    )


def generate_comparison_report(
    client: OpenAI,
    model: str,
    output_dir: Path,
    report_entries: Sequence[Tuple[str, str]],
    retries: int,
    request_delay: float,
    force: bool,
) -> Optional[Path]:
    if len(report_entries) < 2:
        return None

    comparison_path = output_dir / "combined_comparison.md"
    if comparison_path.exists() and not force:
        print("[cache] 跨论文比较报告直接复用", flush=True)
        return comparison_path

    print("[run] 生成跨论文比较报告", flush=True)
    _, comparison = reasoning_roundtrip(
        client=client,
        model=model,
        first_user_prompt=comparison_prompt(report_entries),
        followup_user_prompt=comparison_followup_prompt(),
        retries=retries,
        request_delay=request_delay,
    )
    write_text(comparison_path, comparison)
    return comparison_path


def main() -> None:
    args = parse_args()
    api_key = require_api_key(args.api_key)
    paper_dir = args.paper_dir.resolve()
    output_dir = args.output_dir.resolve()
    workers = max(1, args.workers)

    pdf_paths = sorted(paper_dir.glob(args.glob))
    if args.limit > 0:
        pdf_paths = pdf_paths[: args.limit]
    if not pdf_paths:
        raise SystemExit("在 {} 下没有找到匹配 {} 的论文文件。".format(paper_dir, args.glob))

    print(
        "发现 {} 篇论文，输出目录：{}，并发 worker：{}".format(
            len(pdf_paths), output_dir, min(workers, len(pdf_paths))
        ),
        flush=True,
    )
    report_entries_by_index: List[Optional[Tuple[str, str]]] = [None] * len(pdf_paths)

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=min(workers, len(pdf_paths))
    ) as executor:
        future_to_index = {
            executor.submit(
                analyze_single_paper_task,
                model=args.model,
                base_url=args.base_url,
                api_key=api_key,
                pdf_path=pdf_path,
                output_dir=output_dir,
                max_chars_per_chunk=args.max_chars_per_chunk,
                retries=args.retries,
                request_delay=args.request_delay,
                force=args.force,
            ): idx
            for idx, pdf_path in enumerate(pdf_paths)
        }

        for future in concurrent.futures.as_completed(future_to_index):
            idx = future_to_index[future]
            pdf_path = pdf_paths[idx]
            try:
                report_entries_by_index[idx] = future.result()
                print("[done] {}".format(pdf_path.name), flush=True)
            except Exception as exc:
                print("[error] {}: {}".format(pdf_path.name, exc), file=sys.stderr, flush=True)
                raise

    report_entries: List[Tuple[str, str]] = [
        entry for entry in report_entries_by_index if entry is not None
    ]

    if not args.skip_compare:
        client = create_client(base_url=args.base_url, api_key=api_key)
        comparison_path = generate_comparison_report(
            client=client,
            model=args.model,
            output_dir=output_dir,
            report_entries=report_entries,
            retries=args.retries,
            request_delay=args.request_delay,
            force=args.force,
        )
        if comparison_path is not None:
            print("跨论文比较报告：{}".format(comparison_path), flush=True)

    print("完成。单篇报告位于：{}".format(output_dir), flush=True)


if __name__ == "__main__":
    main()
