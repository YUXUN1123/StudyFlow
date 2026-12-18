# src/data/background_ocr_manager.py
"""StudyFlow 非阻塞背景逐頁 OCR 工作管理器（BackgroundOCRManager）。

設計原則：
1. 單一背景工作執行緒 + FIFO 佇列，每次僅處理一頁，避免多頁併發打滿 CPU。
2. 以 (storage_dir, material_id) 去重，同一教材絕不重複排程多個背景工作。
3. 提供與前景 MKP／StudyNote／ChapterReview 共用的逐頁鎖（page_lock），避免背景與前景對同一頁重複 OCR。
4. 排程當下固定擷取使用者的專屬 storage_dir（不依賴可能已結束或切換帳號的 Gradio UI session）；
   每頁處理前皆檢查目錄與實體 PDF 是否仍存在（若訪客重整已刪除目錄則安全中止，絕不重建）。
5. 每頁完成立即寫入該使用者的 materials_content.json（page_cache 與 pages[idx]），中斷後剩餘 pending 頁可由下次讀取補齊。
"""

from __future__ import annotations

import logging
import os
import queue
import threading
import time
from contextlib import contextmanager
from typing import Any, Callable, Dict, Optional, Set, Tuple

_logger = logging.getLogger(__name__)


class BackgroundOCRManager:
    """單執行緒串行背景 OCR 排程器（搭配逐頁鎖防止前景／背景重複辨識）。"""

    def __init__(
        self,
        *,
        ocr_runner: Optional[Callable[[str, int], Dict[str, Any]]] = None,
    ) -> None:
        self._ocr_runner = ocr_runner
        self._lock = threading.RLock()
        self._page_locks_guard = threading.RLock()
        self._page_locks: Dict[Tuple[str, str, int], threading.RLock] = {}
        self._queue: "queue.Queue[Dict[str, Any]]" = queue.Queue()
        self._scheduled_keys: Set[Tuple[str, str]] = set()
        self._running_key: Optional[Tuple[str, str]] = None
        self._worker_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

    @staticmethod
    def _norm_key(storage_dir: str, material_id: str) -> Tuple[str, str]:
        return (os.path.abspath(str(storage_dir or "")), str(material_id or "").strip())

    @contextmanager
    def page_lock(self, storage_dir: str, material_id: str, page_num: int):
        """取得單一 (storage_dir, material_id, page_num) 專屬鎖，防止前景與背景同時 OCR 同一頁。"""
        pkey = (os.path.abspath(str(storage_dir or "")), str(material_id or "").strip(), int(page_num))
        with self._page_locks_guard:
            lk = self._page_locks.get(pkey)
            if lk is None:
                lk = threading.RLock()
                self._page_locks[pkey] = lk
        with lk:
            yield

    def _ensure_worker_started(self) -> None:
        with self._lock:
            if self._worker_thread is not None and self._worker_thread.is_alive():
                return
            self._stop_event.clear()
            t = threading.Thread(
                target=self._worker_loop,
                name="studyflow-bg-ocr-worker",
                daemon=True,
            )
            self._worker_thread = t
            t.start()

    def is_scheduled_or_running(self, storage_dir: str, material_id: str) -> bool:
        key = self._norm_key(storage_dir, material_id)
        with self._lock:
            return key in self._scheduled_keys or self._running_key == key

    def schedule_material_ocr(
        self,
        *,
        storage_dir: str,
        material_id: str,
        dest_path: str,
        original_filename: str,
    ) -> Dict[str, Any]:
        """將教材排入背景逐頁 OCR 佇列；若同一教材已在排程或執行中則直接略過。"""
        if not storage_dir or not material_id:
            return {"scheduled": False, "reason": "invalid_args"}
        key = self._norm_key(storage_dir, material_id)
        with self._lock:
            if key in self._scheduled_keys or self._running_key == key:
                _logger.info(
                    "[BgOCR] 教材已在背景 OCR 佇列／執行中，略過重複排程：material_id=%s",
                    material_id,
                )
                return {"scheduled": False, "reason": "already_scheduled"}
            self._scheduled_keys.add(key)
            self._queue.put({
                "storage_dir": key[0],
                "material_id": key[1],
                "dest_path": os.path.abspath(dest_path),
                "original_filename": str(original_filename or ""),
            })
            self._ensure_worker_started()
        _logger.info(
            "[BgOCR] 已排入背景逐頁 OCR 佇列：教材=%s (material_id=%s)",
            original_filename,
            material_id,
        )
        return {"scheduled": True, "reason": "queued"}

    def wait_until_idle(self, timeout: float = 10.0) -> bool:
        """供測試等待目前排程中之背景工作全部完成。"""
        deadline = time.perf_counter() + max(0.1, float(timeout))
        while time.perf_counter() < deadline:
            with self._lock:
                if not self._scheduled_keys and self._running_key is None and self._queue.empty():
                    return True
            time.sleep(0.02)
        return False

    def stop(self) -> None:
        """通知背景執行緒安全停止（保留未處理頁面為 pending 供下次恢復）。"""
        self._stop_event.set()

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                job = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            key = (job["storage_dir"], job["material_id"])
            with self._lock:
                self._running_key = key
            try:
                self._process_job(job)
            except Exception as exc:
                _logger.exception(
                    "[BgOCR] 背景 OCR 任務發生未預期例外（material_id=%s）：%s",
                    job.get("material_id"),
                    exc,
                )
            finally:
                with self._lock:
                    self._scheduled_keys.discard(key)
                    if self._running_key == key:
                        self._running_key = None
                self._queue.task_done()

    def _process_job(self, job: Dict[str, Any]) -> None:
        from src.data.local_ocr_service import LocalOCRService
        from src.data.material_service import MaterialService, material_storage_scope

        storage_dir = job["storage_dir"]
        material_id = job["material_id"]
        dest_path = job["dest_path"]
        original_filename = job["original_filename"]

        if not os.path.isdir(storage_dir) or not os.path.isfile(dest_path):
            _logger.info(
                "[BgOCR] 目標目錄或實體檔案已不存在（可能已刪除或訪客重整清理），安全中止：material_id=%s",
                material_id,
            )
            return

        if self._ocr_runner is None and not LocalOCRService.is_available():
            _logger.warning("[BgOCR] RapidOCR 引擎不可用，保留 pending 狀態：material_id=%s", material_id)
            return

        with material_storage_scope(storage_dir):
            meta = MaterialService.get_material_by_id(material_id)
            content = MaterialService.get_material_content(material_id)
        if not meta or not isinstance(content, dict):
            return
        pages = content.get("pages")
        if not isinstance(pages, list) or not pages:
            return

        f_mtime = float(os.path.getmtime(dest_path)) if os.path.exists(dest_path) else None
        _logger.info(
            "[BgOCR] 開始背景逐頁 OCR：教材=%s, 總頁數=%d",
            original_filename,
            len(pages),
        )

        succeeded_cnt = 0
        failed_cnt = 0
        skipped_hit_cnt = 0

        for idx, p_obj in enumerate(pages):
            if self._stop_event.is_set():
                _logger.info("[BgOCR] 收到停止訊號，中斷背景 OCR（剩餘頁保留 pending）：material_id=%s", material_id)
                break
            # 每頁開始前確認該使用者／訪客目錄與實體檔案仍存在，避免訪客重整後重建已刪目錄
            if not os.path.isdir(storage_dir) or not os.path.isfile(dest_path):
                _logger.info("[BgOCR] 執行中偵測到目錄或檔案已移除，立即中止：material_id=%s", material_id)
                break
            if not isinstance(p_obj, dict):
                continue
            pnum = p_obj.get("page")
            if isinstance(pnum, bool) or not isinstance(pnum, int) or pnum < 1:
                continue
            if not LocalOCRService.needs_local_ocr(p_obj):
                continue

            with self.page_lock(storage_dir, material_id, pnum):
                if not os.path.isdir(storage_dir) or not os.path.isfile(dest_path):
                    break
                with material_storage_scope(storage_dir):
                    if MaterialService.get_material_by_id(material_id) is None:
                        _logger.info("[BgOCR] 教材已被使用者刪除，中止背景 OCR：material_id=%s", material_id)
                        return
                    cur_cache = MaterialService.get_page_parse_cache(material_id)
                    raw_txt = str(p_obj.get("raw_text") if "raw_text" in p_obj else p_obj.get("text") or "")
                    p_hash = MaterialService.compute_page_content_hash(
                        pnum,
                        raw_txt,
                        image_count=int(p_obj.get("image_count") or 0),
                        drawing_count=int(p_obj.get("drawing_count") or 0),
                        file_mtime=f_mtime,
                    )
                    hit_info = MaterialService.check_page_cache_hit(
                        cur_cache.get(pnum),
                        expected_hash=p_hash,
                        require_vision=False,
                    )
                    if hit_info.get("ocr_hit") or hit_info.get("vision_hit"):
                        skipped_hit_cnt += 1
                        continue

                _logger.info("[BgOCR] 開始辨識第 %d 頁（教材=%s）", pnum, original_filename)
                t0 = time.perf_counter()
                try:
                    if self._ocr_runner is not None:
                        ocr_res = self._ocr_runner(dest_path, pnum)
                    else:
                        ocr_res = LocalOCRService.ocr_pdf_page(dest_path, pnum)
                    elapsed = time.perf_counter() - t0

                    # 寫入前再次確認目錄未被訪客清理移除
                    if not os.path.isdir(storage_dir):
                        break

                    with material_storage_scope(storage_dir):
                        if ocr_res.get("success") and str(ocr_res.get("ocr_text") or "").strip():
                            ocr_txt = str(ocr_res["ocr_text"]).strip()
                            merged_txt = LocalOCRService.merge_text_and_ocr(raw_txt, ocr_txt)
                            MaterialService.upsert_page_parse_cache(material_id, [{
                                "page_num": pnum,
                                "text_content": raw_txt,
                                "ocr_text": ocr_txt,
                                "extraction_source": "local_ocr",
                                "extraction_status": "succeeded",
                                "content_hash": p_hash,
                            }])
                            all_c = MaterialService._load_contents()
                            doc_c = all_c.get(material_id)
                            if isinstance(doc_c, dict) and isinstance(doc_c.get("pages"), list) and idx < len(doc_c["pages"]):
                                doc_c["pages"][idx]["raw_text"] = raw_txt
                                doc_c["pages"][idx]["ocr_text"] = ocr_txt
                                doc_c["pages"][idx]["text"] = merged_txt
                                doc_c["pages"][idx]["char_count"] = len(merged_txt)
                                doc_c["char_count"] = sum(
                                    len(str(x.get("text") or "")) for x in doc_c["pages"] if isinstance(x, dict)
                                )
                                MaterialService._save_contents(all_c)
                            succeeded_cnt += 1
                            _logger.info(
                                "[BgOCR] 第 %d 頁完成：耗時=%.2fs, 辨識字數=%d",
                                pnum,
                                elapsed,
                                len(ocr_txt),
                            )
                        else:
                            err_reason = str(ocr_res.get("error") or "未辨識出任何文字")
                            MaterialService.upsert_page_parse_cache(material_id, [{
                                "page_num": pnum,
                                "text_content": raw_txt,
                                "extraction_source": "local_ocr",
                                "extraction_status": "failed",
                                "content_hash": p_hash,
                            }])
                            failed_cnt += 1
                            _logger.warning("[BgOCR] 第 %d 頁失敗（耗時=%.2fs）：%s", pnum, elapsed, err_reason)
                except Exception as exc:
                    elapsed = time.perf_counter() - t0
                    _logger.exception("[BgOCR] 第 %d 頁發生例外（耗時=%.2fs）：%s", pnum, elapsed, exc)
                    if os.path.isdir(storage_dir):
                        try:
                            with material_storage_scope(storage_dir):
                                MaterialService.upsert_page_parse_cache(material_id, [{
                                    "page_num": pnum,
                                    "text_content": raw_txt,
                                    "extraction_source": "local_ocr",
                                    "extraction_status": "failed",
                                    "content_hash": p_hash,
                                }])
                        except Exception as save_exc:
                            _logger.error("[BgOCR] 記錄第 %d 頁失敗狀態時發生例外：%s", pnum, save_exc)
                    failed_cnt += 1

        _logger.info(
            "[BgOCR] 背景 OCR 結束：教材=%s, 本次成功=%d, 失敗=%d, 快取命中略過=%d",
            original_filename,
            succeeded_cnt,
            failed_cnt,
            skipped_hit_cnt,
        )


GLOBAL_BACKGROUND_OCR_MANAGER = BackgroundOCRManager()
