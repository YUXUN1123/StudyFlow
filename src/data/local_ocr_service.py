"""StudyFlow 階段 3：本機 OCR 服務（基於 RapidOCR / ONNX Runtime）。

設計原則：
1. 延遲載入 RapidOCR，不阻塞應用程式啟動。
2. 僅針對無文字層掃描頁或低文字高圖片頁觸發，不對一般文字頁無差別執行。
3. OCR 結果與原生文字層合併時明確標示來源，不冒充 PDF 原生文字層。
4. 單頁 OCR 失敗時安全降級，不阻斷既有文字解析與雲端視覺解析。
"""

from __future__ import annotations

import base64
import re
from typing import Any, Callable, Dict, List, Optional

from src.data.parser_service import DocumentParserService

MIN_OCR_CONFIDENCE_THRESHOLD = 0.65
MIN_EMBEDDED_IMAGE_PX = 80


class LocalOCRService:
    """輕量本機 OCR 封裝（RapidOCR ONNX Runtime）。"""

    _engine_instance: Any = None
    _engine_init_failed: bool = False

    @classmethod
    def _get_engine(cls) -> Any:
        if cls._engine_instance is not None:
            return cls._engine_instance
        if cls._engine_init_failed:
            return None
        try:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore
            cls._engine_instance = RapidOCR()
            return cls._engine_instance
        except Exception:
            cls._engine_init_failed = True
            return None

    @classmethod
    def is_available(cls) -> bool:
        """確認本機 RapidOCR 引擎是否可用。"""
        return cls._get_engine() is not None

    @staticmethod
    def needs_local_ocr(page_or_unit: Dict[str, Any]) -> bool:
        """判斷單一 PDF 頁面是否需要執行本機 OCR。

        觸發條件：
        - 無文字層或極低文字（去除空白後 < 30 字），且含圖片、複雜向量圖或掃描／低文字訊號。
        - 文字量極低（< 80 字）且明確標記為圖片型／低文字頁（含圖片或 low_text_image_page 訊號）。

        不觸發條件：
        - 已有足夠文字層內容（>= 80 字）。
        - 純空白無圖片無向量圖的頁。
        """
        if not isinstance(page_or_unit, dict):
            return False
        raw_text = str(page_or_unit.get("raw_text") or page_or_unit.get("text") or "")
        signals = set(page_or_unit.get("visual_signals") or [])
        if (
            page_or_unit.get("is_garbled_text")
            or "garbled_chinese_text" in signals
            or DocumentParserService.detect_chinese_garbled_text(raw_text)["is_garbled"]
        ):
            return True
        compact_len = len(re.sub(r"\s+", "", raw_text))
        if compact_len >= 80:
            return False

        image_count = int(page_or_unit.get("image_count") or 0)
        drawing_count = int(page_or_unit.get("drawing_count") or 0)
        is_image_signal = bool(
            signals.intersection({"low_text_image_page", "scanned_pdf_page", "image_heavy_page"})
        )

        if compact_len < 30 and (image_count > 0 or drawing_count >= 15 or is_image_signal):
            return True
        if compact_len < 80 and (image_count > 0 or is_image_signal):
            return True
        return False

    @staticmethod
    def merge_text_and_ocr(native_text: str, ocr_text: str) -> str:
        """合併 PDF 原生文字層與本機 OCR 結果，明確區分來源避免冒充原生文字層。"""
        native_clean = str(native_text or "").strip()
        ocr_clean = str(ocr_text or "").strip()
        if not ocr_clean:
            return native_clean
        ocr_block = f"[本機 OCR 辨識文字]\n{ocr_clean}"
        if not native_clean:
            return ocr_block
        if (
            DocumentParserService.detect_chinese_garbled_text(native_clean)["is_garbled"]
            and not DocumentParserService.detect_chinese_garbled_text(ocr_clean)["is_garbled"]
        ):
            return ocr_block
        if ocr_clean in native_clean:
            return native_clean
        return f"{native_clean}\n\n{ocr_block}"

    @classmethod
    def ocr_image_bytes(
        cls,
        image_bytes: bytes,
        *,
        ocr_engine: Optional[Callable[[bytes], Any]] = None,
    ) -> Dict[str, Any]:
        """對 PNG/JPG 圖片位元組執行本機 OCR。"""
        if not image_bytes:
            return {"success": False, "ocr_text": "", "line_count": 0, "error": "圖片資料為空"}
        engine = ocr_engine if ocr_engine is not None else cls._get_engine()
        if engine is None:
            return {"success": False, "ocr_text": "", "line_count": 0, "error": "本機 RapidOCR 引擎不可用"}
        try:
            raw_out = engine(image_bytes)
            # RapidOCR 回傳 (result_list, elapse)；每筆為 [box, text, score]
            items = raw_out[0] if isinstance(raw_out, tuple) else raw_out
            lines = []
            scores: List[float] = []
            if isinstance(items, str):
                if items.strip():
                    lines.append(items.strip())
            elif isinstance(items, list):
                for entry in items:
                    if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                        txt = str(entry[1] or "").strip()
                        if txt:
                            lines.append(txt)
                            if len(entry) >= 3:
                                try:
                                    scores.append(float(entry[2]))
                                except (TypeError, ValueError):
                                    pass
                    elif isinstance(entry, str) and entry.strip():
                        lines.append(entry.strip())
            ocr_text = cls.normalize_math_and_table_ocr("\n".join(lines).strip())
            avg_conf: Optional[float] = (
                round(sum(scores) / len(scores), 4) if scores else None
            )
            needs_review = bool(
                not ocr_text
                or (avg_conf is not None and avg_conf < MIN_OCR_CONFIDENCE_THRESHOLD)
            )
            return {
                "success": True,
                "ocr_text": ocr_text,
                "line_count": len(lines),
                "avg_confidence": avg_conf,
                "needs_review": needs_review,
                "review_reason": (
                    "OCR 辨識結果為空，需人工確認"
                    if not ocr_text
                    else (
                        f"OCR 平均信心度偏低（{avg_conf:.2f} < {MIN_OCR_CONFIDENCE_THRESHOLD:.2f}），建議人工確認"
                        if needs_review and avg_conf is not None
                        else None
                    )
                ),
                "error": None,
            }
        except Exception as e:
            return {
                "success": False,
                "ocr_text": "",
                "line_count": 0,
                "avg_confidence": None,
                "needs_review": True,
                "review_reason": "OCR 執行失敗，需人工確認",
                "error": f"本機 OCR 執行失敗：{type(e).__name__}: {e}",
            }

    @staticmethod
    def normalize_math_and_table_ocr(text: str) -> str:
        """對 OCR 產出的常見數學符號與表格空白進行保守正規化（絕不自行補寫無法辨識之內容）。"""
        s = str(text or "").strip()
        if not s:
            return ""
        # 保守正規化常見比較／加減符號
        s = s.replace("<=", "≤").replace(">=", "≥").replace("!=", "≠").replace("+-", "±")
        # 保留多行表格結構，僅壓縮行內多餘連續空白
        norm_lines = [re.sub(r"[ \t]{2,}", "  ", ln.rstrip()) for ln in s.splitlines()]
        return "\n".join(norm_lines).strip()

    @classmethod
    def ocr_pdf_embedded_images(
        cls,
        file_path: str,
        page_num: int,
        *,
        min_px: int = MIN_EMBEDDED_IMAGE_PX,
        max_images_per_page: int = 6,
        ocr_engine: Optional[Callable[[bytes], Any]] = None,
    ) -> Dict[str, Any]:
        """擷取 PDF 指定頁面的內嵌圖片（跳過微小裝飾圖示）並執行本機 OCR，保留真實頁碼。"""
        try:
            import fitz
        except ImportError:
            return {
                "success": False,
                "page_number": page_num,
                "ocr_text": "",
                "image_count": 0,
                "needs_review": True,
                "error": "缺少 PyMuPDF (fitz)",
            }

        try:
            doc = fitz.open(file_path)
            try:
                if page_num < 1 or page_num > len(doc):
                    return {
                        "success": False,
                        "page_number": page_num,
                        "ocr_text": "",
                        "image_count": 0,
                        "needs_review": True,
                        "error": f"頁碼超出範圍：{page_num}",
                    }
                page = doc[page_num - 1]
                imgs = page.get_images(full=True)
                blocks: List[str] = []
                any_needs_review = False
                processed = 0
                for img_info in imgs:
                    if processed >= max_images_per_page:
                        break
                    xref = img_info[0]
                    base = doc.extract_image(xref)
                    if not isinstance(base, dict) or not base.get("image"):
                        continue
                    w = int(base.get("width") or 0)
                    h = int(base.get("height") or 0)
                    if w < min_px or h < min_px:
                        continue
                    processed += 1
                    res = cls.ocr_image_bytes(base["image"], ocr_engine=ocr_engine)
                    if res.get("success") and res.get("ocr_text"):
                        blocks.append(res["ocr_text"])
                    if res.get("needs_review"):
                        any_needs_review = True
                combined = "\n".join(blocks).strip()
                return {
                    "success": True,
                    "page_number": page_num,
                    "ocr_text": f"[內嵌圖片 OCR 辨識]\n{combined}" if combined else "",
                    "image_count": processed,
                    "needs_review": any_needs_review,
                    "error": None,
                }
            finally:
                doc.close()
        except Exception as e:
            return {
                "success": False,
                "page_number": page_num,
                "ocr_text": "",
                "image_count": 0,
                "needs_review": True,
                "error": f"內嵌圖片擷取失敗：{type(e).__name__}: {e}",
            }

    @classmethod
    def process_pdf_in_batches(
        cls,
        file_path: str,
        page_units: List[Dict[str, Any]],
        *,
        batch_size: int = 8,
        max_retries: int = 2,
        existing_cache: Optional[Dict[str, Dict[str, Any]]] = None,
        ocr_engine: Optional[Callable[[bytes], Any]] = None,
    ) -> Dict[str, Any]:
        """分批完整處理長篇 PDF 教材（保留真實頁碼、跳過已成功快取頁、記錄批次狀態／重試與 needs_review）。"""
        bsize = max(1, int(batch_size))
        retries = max(1, int(max_retries))
        cache = existing_cache if isinstance(existing_cache, dict) else {}

        batches_summary: List[Dict[str, Any]] = []
        page_results: Dict[int, Dict[str, Any]] = {}
        total_skipped_cached = 0
        total_succeeded = 0
        total_needs_review = 0
        total_failed = 0

        for b_idx in range(0, len(page_units), bsize):
            batch_units = page_units[b_idx : b_idx + bsize]
            batch_num = (b_idx // bsize) + 1
            b_ok = 0
            b_skip = 0
            b_fail = 0
            b_review = 0
            b_errors: List[str] = []

            for unit in batch_units:
                pnum = int(unit.get("page") or unit.get("page_number") or 0)
                if pnum <= 0:
                    continue
                cache_entry = cache.get(str(pnum)) or cache.get(pnum)
                if isinstance(cache_entry, dict) and cache_entry.get("status") == "succeeded":
                    total_skipped_cached += 1
                    b_skip += 1
                    page_results[pnum] = {
                        "page_number": pnum,
                        "status": "cached_skipped",
                        "ocr_text": str(cache_entry.get("ocr_text") or ""),
                        "needs_review": bool(cache_entry.get("needs_review", False)),
                        "retries_used": 0,
                        "error": None,
                    }
                    continue

                if not cls.needs_local_ocr(unit):
                    # 文字層充足頁：若含內嵌圖片則額外辨識內嵌圖片
                    if int(unit.get("image_count") or 0) > 0:
                        emb = cls.ocr_pdf_embedded_images(file_path, pnum, ocr_engine=ocr_engine)
                        page_results[pnum] = {
                            "page_number": pnum,
                            "status": "succeeded" if emb.get("success") else "failed",
                            "ocr_text": emb.get("ocr_text", ""),
                            "needs_review": bool(emb.get("needs_review", False)),
                            "retries_used": 0,
                            "error": emb.get("error"),
                        }
                        if emb.get("success"):
                            total_succeeded += 1
                            b_ok += 1
                        else:
                            total_failed += 1
                            b_fail += 1
                            if emb.get("error"):
                                b_errors.append(f"p.{pnum}: {emb['error']}")
                        if emb.get("needs_review"):
                            total_needs_review += 1
                            b_review += 1
                    else:
                        total_skipped_cached += 1
                        b_skip += 1
                        page_results[pnum] = {
                            "page_number": pnum,
                            "status": "native_text_sufficient",
                            "ocr_text": "",
                            "needs_review": False,
                            "retries_used": 0,
                            "error": None,
                        }
                    continue

                # 掃描／圖片頁：支援公式與密集內容高 DPI 與自動重試
                signals = set(unit.get("visual_signals") or [])
                is_math_or_table = bool(
                    signals.intersection({"formula_dense", "math_formula", "table_dense", "chart_or_diagram"})
                    or unit.get("suspected_formula_encoding_loss")
                )
                dpi = 190 if is_math_or_table else 150
                max_dim = 1600 if is_math_or_table else 1280

                last_res: Dict[str, Any] = {}
                attempts = 0
                for attempt in range(1, retries + 1):
                    attempts = attempt
                    last_res = cls.ocr_pdf_page(
                        file_path,
                        pnum,
                        dpi=dpi,
                        max_dimension=max_dim,
                        ocr_engine=ocr_engine,
                    )
                    if last_res.get("success"):
                        break

                if last_res.get("success"):
                    needs_rev = bool(last_res.get("needs_review", False))
                    total_succeeded += 1
                    b_ok += 1
                    if needs_rev:
                        total_needs_review += 1
                        b_review += 1
                    page_results[pnum] = {
                        "page_number": pnum,
                        "status": "needs_review" if needs_rev else "succeeded",
                        "ocr_text": last_res.get("ocr_text", ""),
                        "avg_confidence": last_res.get("avg_confidence"),
                        "needs_review": needs_rev,
                        "review_reason": last_res.get("review_reason"),
                        "retries_used": attempts - 1,
                        "dpi_used": dpi,
                        "error": None,
                    }
                else:
                    total_failed += 1
                    total_needs_review += 1
                    b_fail += 1
                    b_review += 1
                    err_msg = str(last_res.get("error") or "OCR 失敗")
                    b_errors.append(f"p.{pnum}: {err_msg}")
                    page_results[pnum] = {
                        "page_number": pnum,
                        "status": "failed",
                        "ocr_text": "",
                        "avg_confidence": None,
                        "needs_review": True,
                        "review_reason": "多次重試仍失敗，需人工確認原頁內容",
                        "retries_used": attempts - 1,
                        "dpi_used": dpi,
                        "error": err_msg,
                    }

            b_status = "succeeded" if b_fail == 0 else ("partial" if (b_ok > 0 or b_skip > 0) else "failed")
            batches_summary.append(
                {
                    "batch_index": batch_num,
                    "page_range": [
                        int(batch_units[0].get("page") or batch_units[0].get("page_number") or 0),
                        int(batch_units[-1].get("page") or batch_units[-1].get("page_number") or 0),
                    ] if batch_units else [],
                    "status": b_status,
                    "succeeded": b_ok,
                    "skipped": b_skip,
                    "failed": b_fail,
                    "needs_review": b_review,
                    "errors": b_errors,
                }
            )

        return {
            "total_pages": len(page_units),
            "batch_count": len(batches_summary),
            "succeeded_count": total_succeeded,
            "skipped_cached_count": total_skipped_cached,
            "failed_count": total_failed,
            "needs_review_count": total_needs_review,
            "batches": batches_summary,
            "pages": page_results,
        }

    @classmethod
    def ocr_pdf_page(
        cls,
        file_path: str,
        page_num: int,
        *,
        dpi: int = 150,
        max_dimension: int = 1280,
        ocr_engine: Optional[Callable[[bytes], Any]] = None,
    ) -> Dict[str, Any]:
        """將指定 PDF 頁轉圖後執行本機 OCR（保留真實頁碼與記憶體上限保護）。"""
        render_res = DocumentParserService.render_page_png_base64(
            file_path,
            page_num,
            dpi=dpi,
            max_dimension=max_dimension,
        )
        if not render_res.get("success") or not render_res.get("base64"):
            return {
                "success": False,
                "ocr_text": "",
                "line_count": 0,
                "error": str(render_res.get("error") or "PDF 頁面轉圖失敗"),
            }
        try:
            img_bytes = base64.b64decode(render_res["base64"])
        except Exception as e:
            return {"success": False, "ocr_text": "", "line_count": 0, "error": f"圖片解碼失敗：{e}"}
        return cls.ocr_image_bytes(img_bytes, ocr_engine=ocr_engine)
