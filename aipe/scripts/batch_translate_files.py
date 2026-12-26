#!/usr/bin/env python3
"""批量翻译目录下的 Excel 文件，并把结果导出为 CSV。

逐个文件调用 POST /api/v1/translate/file 翻译（非递归时 task_id = 文件名去掉扩展名），
再用接口返回的完整结果按 /translate/task/{task_id}/csv 的列格式写出
CSV 到输出目录。

用法:
    python scripts/batch_translate_files.py
    python scripts/batch_translate_files.py --base-url http://localhost:8000 --overwrite
    python scripts/batch_translate_files.py --src-dir ./input --out-dir ./output --task-prefix run_20260706

服务端需先启动:
    uvicorn app.main:app --reload --host 0.0.0.0 --port 8000 --ws websockets-sansio
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
import tempfile
from pathlib import Path

import httpx

# 项目根目录（本脚本在 scripts/ 下）
ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "to_be_translated"
OUT_DIR = ROOT / "having_translated"


def _bool_form(value: bool) -> str:
    return "true" if value else "false"


def build_translate_params(args: argparse.Namespace, task_id: str) -> dict:
    """构造 /translate/file form 参数。

    默认不传 ``rag_collection``，让后端按 ``project_id`` 的 profile 选择 collection；
    只有人工显式传入 ``--rag-collection`` 时才覆盖。
    """
    data = {"task_id": task_id}
    for field in ("enable_rag", "enable_cluster", "dialog_mode", "enable_web_search", "enable_vision", "use_tm_exact_match"):
        value = getattr(args, field, None)
        if value is not None:
            data[field] = _bool_form(value)
    for field in ("batch_size", "rag_top_k", "rag_threshold", "web_search_dense_threshold"):
        value = getattr(args, field, None)
        if value is not None:
            data[field] = value
    for field in ("project_id", "source_lang", "target_lang", "rag_collection"):
        if value := getattr(args, field, None):
            data[field] = value
    return data


def discover_xlsx_files(src_dir: Path, *, recursive: bool = False) -> list[Path]:
    pattern = "**/*.xlsx" if recursive else "*.xlsx"
    return sorted(
        p for p in src_dir.glob(pattern) if p.is_file() and not p.name.startswith("~$")
    )


def build_file_job(
    path: Path,
    *,
    src_dir: Path,
    out_dir: Path,
    task_prefix: str = "",
    recursive: bool = False,
) -> tuple[str, Path]:
    """Return a stable task ID and output path for one input workbook."""
    from app.utils.progress_tracker import MAX_TASK_ID_BYTES, validate_task_id

    relative = path.relative_to(src_dir) if recursive else Path(path.name)
    stem = relative.with_suffix("").as_posix().replace("/", "__")
    readable = f"{task_prefix}{stem}"
    if recursive or len(readable.encode("utf-8")) > MAX_TASK_ID_BYTES:
        safe = "".join(char if char.isalnum() or char in "._-" else "_" for char in readable)
        # Keep the legacy suffix for ordinary recursive jobs. If shortening or
        # normalization loses prefix information, hash the original prefix too.
        identity = relative.as_posix()
        if task_prefix and (not safe.startswith(task_prefix) or len(safe) > 111
                            or len(safe.encode("utf-8")) + 9 > MAX_TASK_ID_BYTES):
            identity = f"{task_prefix}\0{identity}"
        digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:8]
        limit = MAX_TASK_ID_BYTES - len(digest) - 1
        readable = safe[:111].encode("utf-8")[:limit].decode("utf-8", "ignore").rstrip("._-") or "task"
        readable = f"{readable}-{digest}"
    task_id = validate_task_id(readable)
    return task_id, out_dir / f"{task_id}.csv"


def write_csv(resp: dict, out_path: Path) -> None:
    """Only publish a complete, successful export so a retry never skips failed rows."""
    from app.schemas.translate import BatchTranslateResponse, translation_csv_chunks

    batch = BatchTranslateResponse.model_validate(resp, strict=True)
    if (batch.status not in {"completed", "resumed-completed"} or batch.total <= 0
            or batch.total != batch.completed or batch.total != len(batch.results)
            or any(row.status != "success" or not row.translation.strip() for row in batch.results)):
        raise ValueError("有未完成或失败的译文，保留服务端任务供下次续传")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    staged = None
    try:
        with tempfile.NamedTemporaryFile(dir=out_path.parent, delete=False) as output:
            staged = Path(output.name)
            output.writelines(translation_csv_chunks(batch))
        staged.replace(out_path)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def _check_existing_export(path: Path) -> None:
    """Do not silently skip an older AIPE export containing errors or truncated records."""
    from app.schemas.translate import TRANSLATION_CSV_HEADER

    # The standard CSV limit can be lower than a valid JSON reference column.
    # The batch CLI processes one workbook at a time. Restore the process setting.
    previous = csv.field_size_limit()
    try:
        csv.field_size_limit(max(previous, path.stat().st_size))
        with path.open("r", encoding="utf-8-sig", newline="") as fp:
            reader = csv.DictReader(fp, strict=True)
            if reader.fieldnames != TRANSLATION_CSV_HEADER:
                raise RuntimeError("已有 CSV 表头缺失或不匹配，请核对文件后再用 --overwrite")
            found = False
            for row in reader:
                if (None in row or None in row.values() or row["status"] != "success"
                        or not row["translation"].strip()):
                    raise RuntimeError("旧 CSV 含失败或不完整的译文，请用 --overwrite 续传")
                found = True
            if not found:
                raise RuntimeError("旧 CSV 不含译文，请用 --overwrite 续传")
    finally:
        csv.field_size_limit(previous)


def translate_file(base_url: str, path: Path, task_id: str, timeout: float, params: dict) -> dict:
    """调用 /translate/file 翻译单个文件，返回 BatchTranslateResponse 字典。"""
    from app.utils.text_utils import read_strict_json

    url = f"{base_url.rstrip('/')}/api/v1/translate/file"
    data = dict(params)
    with path.open("rb") as fh:
        files = {
            "file": (
                path.name,
                fh,
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        }
        resp = httpx.post(url, data=data, files=files, timeout=timeout)
    if resp.status_code != 200:
        raise RuntimeError(f"HTTP {resp.status_code}")
    result = read_strict_json(resp.content)
    if not isinstance(result, dict) or result.get("task_id") != task_id:
        raise ValueError("返回结果不属于当前任务")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--src-dir", type=Path, default=SRC_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--recursive", action="store_true", help="递归查找 src-dir 下的 .xlsx")
    parser.add_argument("--task-prefix", default="", help="给 task_id 增加前缀，避免与旧进度文件冲突")
    parser.add_argument("--source-lang")
    parser.add_argument("--target-lang")
    parser.add_argument("--project-id", help="省略时使用服务端默认项目")
    parser.add_argument(
        "--rag-collection",
        default=None,
        help="默认不传，让 project profile 决定；仅在需要人工覆盖时填写",
    )
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--rag-threshold", type=float, default=None)
    parser.add_argument("--rag-top-k", type=int)
    parser.add_argument("--no-rag", dest="enable_rag", action="store_false")
    parser.set_defaults(enable_rag=True)
    parser.add_argument("--cluster", dest="enable_cluster", action=argparse.BooleanOptionalAction)
    parser.add_argument("--dialog-mode", action=argparse.BooleanOptionalAction)
    web = parser.add_mutually_exclusive_group()
    web.add_argument("--enable-web-search", action="store_true")
    web.add_argument("--no-web-search", dest="enable_web_search", action="store_false")
    parser.set_defaults(enable_web_search=False)
    parser.add_argument("--web-search-dense-threshold", type=float)
    parser.add_argument("--enable-vision", dest="enable_vision", action="store_true")
    parser.set_defaults(enable_vision=False)
    parser.add_argument(
        "--use-tm-exact-match",
        action="store_true",
        help="如 TM/RAG 中存在 source 完全一致条目，直接采用 target 并跳过 AI 翻译",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=3600.0,
        help="单文件翻译超时（秒），默认 1 小时",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="重新请求并替换本地 CSV。服务端按任务 ID 续传，重新翻译请更换 --task-prefix",
    )
    args = parser.parse_args()

    src_dir = args.src_dir
    out_dir = args.out_dir
    if not src_dir.is_dir():
        print(f"待翻译目录不存在: {src_dir}", file=sys.stderr)
        return 1

    xlsx_files = discover_xlsx_files(src_dir, recursive=args.recursive)
    if not xlsx_files:
        print(f"未在 {src_dir} 找到 .xlsx 文件")
        return 0

    print(f"共发现 {len(xlsx_files)} 个待翻译文件 -> 输出到 {out_dir}\n")

    ok, skipped, failed = 0, 0, 0
    for i, path in enumerate(xlsx_files, 1):
        prefix = f"[{i}/{len(xlsx_files)}] {path.name}"
        try:
            task_id, out_path = build_file_job(
                path, src_dir=src_dir, out_dir=out_dir, task_prefix=args.task_prefix, recursive=args.recursive,
            )
            if out_path.exists() and not args.overwrite:
                _check_existing_export(out_path)
                print(f"{prefix} -> 已存在，跳过（用 --overwrite 重新导出）")
                skipped += 1
                continue
            print(f"{prefix} -> 翻译中 (task_id={task_id}) ...", flush=True)
            params = build_translate_params(args, task_id)
            resp = translate_file(args.base_url, path, task_id, args.timeout, params)
            write_csv(resp, out_path)
        except (OSError, ValueError, RuntimeError, httpx.HTTPError, csv.Error) as exc:
            reason = str(exc) if isinstance(exc, RuntimeError) else type(exc).__name__
            print(f"{prefix} -> 翻译或导出失败 ({reason})，未替换输出文件", file=sys.stderr)
            failed += 1
            continue

        total = resp.get("total", 0)
        completed = resp.get("completed", 0)
        status = resp.get("status", "?")
        print(
            f"{prefix} -> 完成 {completed}/{total} ({status})，已写出 {out_path.name}"
        )
        ok += 1

    print(f"\n完成。成功 {ok}，跳过 {skipped}，失败 {failed}。")
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    if not __package__:  # Support python scripts/batch_translate_files.py.
        sys.path.insert(0, str(ROOT))
    raise SystemExit(main())
