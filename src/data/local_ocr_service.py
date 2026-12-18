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
from typing import Any, Callable, Dict, Optional

from src.data.parser_service import DocumentParserService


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
        compact_len = len(re.sub(r"\s+", "", raw_text))
        if compact_len >= 80:
            return False

        image_count = int(page_or_unit.get("image_count") or 0)
        drawing_count = int(page_or_unit.get("drawing_count") or 0)
        signals = set(page_or_unit.get("visual_signals") or [])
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
            if isinstance(items, str):
                if items.strip():
                    lines.append(items.strip())
            elif isinstance(items, list):
                for entry in items:
                    if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                        txt = str(entry[1] or "").strip()
                        if txt:
                            lines.append(txt)
                    elif isinstance(entry, str) and entry.strip():
                        lines.append(entry.strip())
            ocr_text = "\n".join(lines).strip()
            return {
                "success": True,
                "ocr_text": ocr_text,
                "line_count": len(lines),
                "error": None,
            }
        except Exception as e:
            return {
                "success": False,
                "ocr_text": "",
                "line_count": 0,
                "error": f"本機 OCR 執行失敗：{type(e).__name__}: {e}",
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
