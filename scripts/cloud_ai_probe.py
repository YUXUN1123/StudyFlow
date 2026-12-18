# scripts/cloud_ai_probe.py
"""StudyFlow 真實雲端 AI 最小探針驗證腳本（嚴格 2 次呼叫上限、全暫存隔離、絕不輸出 API Key）

用途：
在執行兩份完整教材終檢前，先以最小成本驗證：
  1. 探針 1（純文字 JSON，max_tokens <= 256）：確認指定模型 ID 有效（非 404）、JSON Mode 與 usage metadata 正常。
  2. 探針 2（多模態圖片 JSON，max_tokens <= 1024）：唯讀算繪《堆疊.pdf》第 5 頁截圖（1024x768 PNG），
     確認圖片輸入格式被供應商接受、模型確實能看懂圖片內的 Java Stack 程式碼，並記錄實際 usage metadata。

安全保證：
- API Key 僅從作業系統環境變數讀取，絕不接受命令列參數、絕不列印、絕不寫入任何檔案。
- 透過 LLMCallBudgetGuard 硬性鎖死最大呼叫次數 = 2、單次輸出 Token 上限與重試上限。
- 所有產物（圖片與報告）僅建立於 TemporaryDirectory，執行結束自動清理，零更動正式 data/ 資料。
- 若涉及付費 API 使用，請先與家長或監護人確認帳號、額度及費用上限後再執行。
"""

import argparse
import json
import os
import sys
import tempfile
from typing import Any, Dict, Optional

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.data.llm_client import (
    LLMCallBudgetGuard,
    LLMClient,
    RECOMMENDED_ACTIVE_MODELS,
)
from src.data.parser_service import DocumentParserService

DEFAULT_PROVIDER = "gemini"
DEFAULT_MODEL = "gemini-3.8-flash"
DEFAULT_MAX_OUTPUT_TOKENS = 1024
DEFAULT_MAX_RETRIES = 1
HARD_MAX_CALLS = 2
HARD_MAX_OUTPUT_TOKENS = 1536


def _find_stacks_pdf() -> Optional[str]:
    meta_path = os.path.join(BASE_DIR, "data", "uploads", "materials_metadata.json")
    if not os.path.exists(meta_path):
        return None
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    for item in meta:
        if "堆疊" in str(item.get("original_filename") or ""):
            fp = item.get("file_path")
            if fp and os.path.exists(fp):
                return fp
    return None


def run_minimal_probe(
    *,
    provider: str = DEFAULT_PROVIDER,
    model: str = DEFAULT_MODEL,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    max_retries: int = DEFAULT_MAX_RETRIES,
    allow_deprecated: bool = False,
    stacks_pdf_path: Optional[str] = None,
) -> Dict[str, Any]:
    """執行嚴格受控的 2 次最小探針（所有暫存產物於 TemporaryDirectory 內自動清理）。"""
    safe_max_out = max(128, min(HARD_MAX_OUTPUT_TOKENS, int(max_output_tokens)))
    safe_retries = max(0, min(1, int(max_retries)))

    cap = LLMClient.get_model_capability(provider, model)
    if cap.get("is_deprecated") and not allow_deprecated:
        return {
            "ok": False,
            "stage": "preflight_model_check",
            "error": f"模型 {provider}/{model} 已標示為退役或 Deprecated：{cap.get('deprecation_note')}",
            "recommended_models": RECOMMENDED_ACTIVE_MODELS.get(cap["provider"], []),
        }

    has_key = LLMClient.is_configured(provider=cap["provider"])
    if not has_key:
        env_hint = {
            "gemini": "GEMINI_API_KEY",
            "openai": "OPENAI_API_KEY",
            "anthropic": "ANTHROPIC_API_KEY",
        }.get(cap["provider"], "GEMINI_API_KEY")
        return {
            "ok": False,
            "stage": "preflight_key_check",
            "error": (
                f"尚未偵測到 {env_hint} 環境變數（請於本機終端機設定，切勿貼在對話或寫入程式碼；"
                "若為付費帳號，請先由家長或監護人確認帳號、額度及費用）。"
            ),
            "provider": cap["provider"],
            "model": cap["model"],
            "calls_made": 0,
        }

    pdf_path = stacks_pdf_path or _find_stacks_pdf()
    if not pdf_path or not os.path.exists(pdf_path):
        return {
            "ok": False,
            "stage": "preflight_pdf_check",
            "error": "找不到《堆疊.pdf》實體檔案，無法進行第 5 頁視覺探針。",
            "calls_made": 0,
        }

    guard = LLMCallBudgetGuard(
        max_calls=HARD_MAX_CALLS,
        max_output_tokens_per_call=safe_max_out,
        max_retries=safe_retries,
    )

    with tempfile.TemporaryDirectory(prefix="studyflow_cloud_probe_") as tmp_dir:
        report: Dict[str, Any] = {
            "ok": False,
            "provider": cap["provider"],
            "model": cap["model"],
            "capability": cap,
            "limits": {
                "max_calls": HARD_MAX_CALLS,
                "max_output_tokens_per_call": safe_max_out,
                "max_retries": safe_retries,
            },
            "probe_1_text_json": None,
            "probe_2_vision_stacks_p5": None,
            "budget_summary": None,
            "temp_dir_cleaned": True,
        }

        # ===== 探針 1：簡單文字 JSON 請求（max_tokens <= 256）=====
        p1_prompt = (
            '請嚴格回傳合法 JSON 物件，不要加任何多餘說明：'
            '{"status": "ok", "model_ack": "確認收到", "supports_traditional_chinese": true}'
        )
        try:
            r1 = guard.generate_json(
                p1_prompt,
                provider=cap["provider"],
                model=cap["model"],
                max_tokens=min(256, safe_max_out),
                timeout=45,
                response_json_mode=True,
                label="probe_1_text_json",
            )
            report["probe_1_text_json"] = {
                "ok": True,
                "parsed": r1["data"],
                "usage": r1["usage"],
                "estimated_cost_usd": r1["estimated_cost_usd"],
            }
        except Exception as e:
            report["probe_1_text_json"] = {
                "ok": False,
                "error": LLMClient.sanitize_error_message(e, default_message="探針 1 失敗"),
            }
            report["budget_summary"] = guard.summary()
            return report

        # ===== 探針 2：《堆疊.pdf》第 5 頁圖片理解請求（max_tokens <= 1024）=====
        render_res = DocumentParserService.render_page_png_base64(pdf_path, 5, dpi=120, max_dimension=1024)
        if not render_res.get("success"):
            report["probe_2_vision_stacks_p5"] = {
                "ok": False,
                "error": render_res.get("error") or "第 5 頁圖片算繪失敗",
            }
            report["budget_summary"] = guard.summary()
            return report

        # 於暫存目錄記錄圖片資訊（離開 with 區塊自動清理，絕不碰正式 data/）
        tmp_meta_file = os.path.join(tmp_dir, "probe_p5_meta.json")
        with open(tmp_meta_file, "w", encoding="utf-8") as f:
            json.dump(
                {"page": 5, "width": render_res["width"], "height": render_res["height"], "byte_size": render_res["byte_size"]},
                f,
                ensure_ascii=False,
            )

        p2_prompt = (
            "你正在檢視資料結構教材《堆疊.pdf》第 5 頁的原頁截圖。"
            "請實際閱讀圖片中的文字與程式碼（若看不清楚請誠實標示 unreadable，絕不可編造），"
            "嚴格回傳合法 JSON 物件（繁體中文）：\n"
            "{\n"
            '  "page_topic": "本頁主題",\n'
            '  "image_readable": true,\n'
            '  "detected_language_or_construct": "例如 Java interface Stack<E>",\n'
            '  "extracted_methods_or_operations": ["列出你在圖片中實際看到的方法或操作名稱"],\n'
            '  "brief_explanation": "2-3句說明此頁重點"\n'
            "}"
        )
        try:
            r2 = guard.generate_json(
                p2_prompt,
                provider=cap["provider"],
                model=cap["model"],
                images=[{
                    "mime_type": render_res["mime_type"],
                    "data": render_res["base64"],
                    "label": "[堆疊.pdf 第 5 頁原頁截圖]",
                }],
                max_tokens=safe_max_out,
                timeout=60,
                response_json_mode=True,
                label="probe_2_vision_stacks_p5",
            )
            report["probe_2_vision_stacks_p5"] = {
                "ok": True,
                "image_dimensions": f"{render_res['width']}x{render_res['height']}",
                "image_bytes": render_res["byte_size"],
                "parsed": r2["data"],
                "usage": r2["usage"],
                "estimated_cost_usd": r2["estimated_cost_usd"],
            }
            report["ok"] = True
        except Exception as e:
            report["probe_2_vision_stacks_p5"] = {
                "ok": False,
                "error": LLMClient.sanitize_error_message(e, default_message="探針 2 失敗"),
            }

        report["budget_summary"] = guard.summary()
        tmp_report_file = os.path.join(tmp_dir, "probe_report.json")
        with open(tmp_report_file, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="StudyFlow 真實雲端 AI 最小探針（嚴格上限 2 次呼叫、不讀取命令列金鑰、全暫存隔離）"
    )
    parser.add_argument("--provider", default=DEFAULT_PROVIDER, choices=["gemini", "openai", "anthropic"])
    parser.add_argument("--model", default=DEFAULT_MODEL, help="候選模型 ID（預設 gemini-3.8-flash）")
    parser.add_argument("--max-output-tokens", type=int, default=DEFAULT_MAX_OUTPUT_TOKENS, help="單次最大輸出 Token（預設 1024，硬上限 1536）")
    parser.add_argument("--max-retries", type=int, default=DEFAULT_MAX_RETRIES, help="429/503 最大重試次數（預設 1，硬上限 1）")
    parser.add_argument("--allow-deprecated", action="store_true", help="明確允許測試已標示 Deprecated 之舊模型（預設拒絕）")
    args = parser.parse_args()

    res = run_minimal_probe(
        provider=args.provider,
        model=args.model,
        max_output_tokens=args.max_output_tokens,
        max_retries=args.max_retries,
        allow_deprecated=args.allow_deprecated,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res.get("ok") else 2


if __name__ == "__main__":
    raise SystemExit(main())
