# src/data/llm_client.py
"""平台統一 AI 呼叫服務 (Unified Multi-Provider LLM Client)

支援供應商：
- Google Gemini (GeminiProvider)
- OpenAI GPT (OpenAIProvider)
- Anthropic Claude (AnthropicProvider)

安全原則：
1. API Key 絕不回傳前端、絕不寫入日誌、絕不出現於錯誤訊息中。
2. 保留原本 Gemini 環境變數讀取方式與既有 LLMClient.generate() 呼叫相容性。
"""

import logging
import os
import re
import json
import threading
import time
import urllib.request
import urllib.error
from typing import Dict, Any, List, Optional, Tuple, Type

logger = logging.getLogger(__name__)


_SAFE_MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_SUPPORTED_PLATFORM_PROVIDERS = ("gemini", "openai", "anthropic")
_RETRYABLE_HTTP_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
_ALLOWED_IMAGE_MIME_TYPES = frozenset({"image/png", "image/jpeg", "image/webp"})
DEFAULT_MAX_RETRIES = 2
DEFAULT_RETRY_BACKOFF_BASE = 0.5
MAX_RETRY_TOTAL_WAIT_SECONDS = 12.0

_USAGE_TLS = threading.local()

# 2026 年 12 月官方核對之現行活躍推薦模型（絕不含已退役或 Deprecated 模型）
RECOMMENDED_ACTIVE_MODELS: Dict[str, List[str]] = {
    "gemini": ["gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-4-hydrogen"],
    "openai": ["gpt-6-luna", "gpt-6.1-terra", "gpt-6.2-sol"],
    "anthropic": ["claude-haiku-5-5", "claude-sonnet-5-5"],
}


def _set_last_usage(usage: Optional[Dict[str, Any]]) -> None:
    _USAGE_TLS.last_usage = dict(usage) if isinstance(usage, dict) else None


def _extract_usage_metadata(provider: str, model: str, data: Dict[str, Any]) -> Dict[str, Any]:
    """從三家供應商原始回應安全擷取標準化 usage metadata（絕不含金鑰或提示詞原文）。"""
    prov = str(provider or "").strip().lower()
    prompt_tok = 0
    output_tok = 0
    thought_tok = 0
    cached_tok = 0
    total_tok = 0
    raw_present = False

    def _safe_int(val: Any) -> int:
        if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
            return val
        return 0

    if prov == "gemini":
        um = data.get("usageMetadata") if isinstance(data.get("usageMetadata"), dict) else None
        if um:
            raw_present = True
            prompt_tok = _safe_int(um.get("promptTokenCount"))
            output_tok = _safe_int(um.get("candidatesTokenCount"))
            thought_tok = _safe_int(um.get("thoughtsTokenCount"))
            cached_tok = _safe_int(um.get("cachedContentTokenCount"))
            total_tok = _safe_int(um.get("totalTokenCount")) or (prompt_tok + output_tok + thought_tok)
    elif prov == "openai":
        u = data.get("usage") if isinstance(data.get("usage"), dict) else None
        if u:
            raw_present = True
            prompt_tok = _safe_int(u.get("prompt_tokens"))
            output_tok = _safe_int(u.get("completion_tokens"))
            comp_det = u.get("completion_tokens_details") if isinstance(u.get("completion_tokens_details"), dict) else {}
            thought_tok = _safe_int(comp_det.get("reasoning_tokens"))
            prompt_det = u.get("prompt_tokens_details") if isinstance(u.get("prompt_tokens_details"), dict) else {}
            cached_tok = _safe_int(prompt_det.get("cached_tokens"))
            total_tok = _safe_int(u.get("total_tokens")) or (prompt_tok + output_tok)
    elif prov == "anthropic":
        u = data.get("usage") if isinstance(data.get("usage"), dict) else None
        if u:
            raw_present = True
            prompt_tok = _safe_int(u.get("input_tokens"))
            output_tok = _safe_int(u.get("output_tokens"))
            cached_tok = _safe_int(u.get("cache_read_input_tokens"))
            total_tok = prompt_tok + output_tok

    return {
        "provider": prov,
        "model": str(model or ""),
        "usage_available": raw_present,
        "prompt_token_count": prompt_tok,
        "candidates_token_count": output_tok,
        "thoughts_token_count": thought_tok,
        "cached_content_token_count": cached_tok,
        "total_token_count": total_tok,
    }


class LLMCallBudgetExceededError(RuntimeError):
    """超過單次測試允許的最大雲端呼叫次數時拋出之受控例外"""


class LLMCallBudgetGuard:
    """單次雲端測試硬性預算守衛（嚴格限制呼叫次數、單次最大輸出 Token 與重試次數，並累積真實 usage）。"""

    def __init__(
        self,
        *,
        max_calls: int = 2,
        max_output_tokens_per_call: int = 1024,
        max_retries: int = 1,
    ) -> None:
        if isinstance(max_calls, bool) or not isinstance(max_calls, int) or max_calls < 1:
            raise ValueError("max_calls 必須為 >= 1 的整數")
        if isinstance(max_output_tokens_per_call, bool) or not isinstance(max_output_tokens_per_call, int) or max_output_tokens_per_call < 1:
            raise ValueError("max_output_tokens_per_call 必須為 >= 1 的整數")
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            raise ValueError("max_retries 必須為 >= 0 的整數")
        self.max_calls = max_calls
        self.max_output_tokens_per_call = max_output_tokens_per_call
        self.max_retries = min(2, max_retries)
        self.calls_made = 0
        self.records: List[Dict[str, Any]] = []

    def generate_json(
        self,
        prompt: str,
        *,
        provider: str,
        model: str,
        api_key: Optional[str] = None,
        images: Optional[List[Dict[str, Any]]] = None,
        max_tokens: Optional[int] = None,
        timeout: int = 60,
        response_json_mode: bool = True,
        expected_type: Optional[Type[Any]] = dict,
        label: str = "",
    ) -> Dict[str, Any]:
        if self.calls_made >= self.max_calls:
            raise LLMCallBudgetExceededError(
                f"已達本次測試最大呼叫次數上限（{self.max_calls} 次），已強制停止後續雲端請求。"
            )
        eff_max_tokens = (
            min(int(max_tokens), self.max_output_tokens_per_call)
            if max_tokens is not None
            else self.max_output_tokens_per_call
        )
        cap = LLMClient.get_model_capability(provider, model)
        eff_json_mode = bool(response_json_mode and cap.get("supports_json_mode", False))

        self.calls_made += 1
        try:
            result = LLMClient.generate_json_with_usage(
                prompt,
                provider=provider,
                model=model,
                api_key=api_key,
                images=images,
                max_tokens=eff_max_tokens,
                timeout=timeout,
                response_json_mode=eff_json_mode,
                max_retries=self.max_retries,
                expected_type=expected_type,
            )
        except Exception:
            last_usage = LLMClient.get_last_usage()
            if last_usage and last_usage.get("usage_available"):
                self.records.append({
                    "call_index": self.calls_made,
                    "label": label or f"call_{self.calls_made}",
                    "provider": last_usage.get("provider", cap["provider"]),
                    "model": last_usage.get("model", cap["model"]),
                    "max_tokens_requested": eff_max_tokens,
                    "images_count": len(images or []),
                    "ok": False,
                    "usage": last_usage,
                    "estimated_cost_usd": LLMClient.estimate_usage_cost_usd(last_usage),
                })
            raise
        rec = {
            "call_index": self.calls_made,
            "label": label or f"call_{self.calls_made}",
            "provider": result["provider"],
            "model": result["model"],
            "max_tokens_requested": eff_max_tokens,
            "images_count": len(images or []),
            "ok": True,
            "usage": result["usage"],
            "estimated_cost_usd": result["estimated_cost_usd"],
        }
        self.records.append(rec)
        return result

    def summary(self) -> Dict[str, Any]:
        tot_in = sum(r["usage"]["prompt_token_count"] for r in self.records)
        tot_out = sum(r["usage"]["candidates_token_count"] for r in self.records)
        tot_thought = sum(r["usage"]["thoughts_token_count"] for r in self.records)
        tot_all = sum(r["usage"]["total_token_count"] for r in self.records)
        tot_cost = round(sum(float(r["estimated_cost_usd"] or 0.0) for r in self.records), 6)
        return {
            "calls_made": self.calls_made,
            "max_calls": self.max_calls,
            "max_output_tokens_per_call": self.max_output_tokens_per_call,
            "max_retries": self.max_retries,
            "total_prompt_tokens": tot_in,
            "total_candidates_tokens": tot_out,
            "total_thoughts_tokens": tot_thought,
            "total_tokens": tot_all,
            "total_estimated_cost_usd": tot_cost,
            "records": list(self.records),
        }


def _validate_and_normalize_images(images: Optional[List[Dict[str, Any]]]) -> List[Dict[str, str]]:
    """驗證並正規化多模態圖片輸入（僅接受 PNG/JPEG/WebP base64，絕不將非法資料送出）。"""
    if not images:
        return []
    if not isinstance(images, list):
        raise ValueError("images 參數必須為 list")
    normalized: List[Dict[str, str]] = []
    for idx, item in enumerate(images):
        if not isinstance(item, dict):
            raise ValueError(f"images[{idx}] 必須為 dict")
        mime = str(item.get("mime_type") or "image/png").strip().lower()
        if mime not in _ALLOWED_IMAGE_MIME_TYPES:
            raise ValueError(f"不支援的圖片 MIME 類型：{mime!r}")
        raw_data = str(item.get("data") or item.get("base64") or "").strip()
        if not raw_data:
            raise ValueError(f"images[{idx}] 缺少 base64 圖片資料")
        label = str(item.get("label") or "").strip()
        normalized.append({
            "mime_type": mime,
            "data": raw_data,
            "label": label,
        })
    return normalized


class LLMJsonParseError(ValueError):
    """LLM 回應非合法結構化 JSON（或型別不符／含非法數值常數）時拋出的受控例外"""


def _validate_optional_max_tokens(max_tokens: Optional[int]) -> Optional[int]:
    if max_tokens is None:
        return None
    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 1:
        raise ValueError(f"max_tokens 必須為 >= 1 的正整數或 None：{max_tokens!r}")
    return max_tokens


def validate_model_name(model: Any) -> str:
    """驗證新 API 請求使用之模型名稱格式安全（不阻擋合法自訂模型，亦不回頭驗證歷史資料）

    拒絕：
    - 非字串、空字串、任何空白或控制字元
    - 路徑穿越（..、/、\\）與 URL 注入字元（?、#、&、%、@、= 等）
    """
    if not isinstance(model, str) or not model:
        raise ValueError("模型名稱不得為空，且必須為有效字串。")
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in model):
        raise ValueError("模型名稱格式無效：不可包含空白或控制字元。")
    if ".." in model or not _SAFE_MODEL_NAME_RE.match(model):
        raise ValueError("模型名稱格式無效：包含不允許的特殊字元或路徑／URL 符號。")
    return model


def _reject_non_finite_json_constant(token: str) -> Any:
    raise LLMJsonParseError(f"LLM 回應 JSON 包含非法數值常數：{token}")


class BaseLLMProvider:
    """AI 供應商統一抽象基底類別"""

    PROVIDER_NAME: str = "base"
    DEFAULT_MODEL: str = ""
    AVAILABLE_MODELS: List[str] = []

    @classmethod
    def _classify_http_error(cls, status_code: int) -> str:
        """將 HTTP 狀態碼分類為安全的繁體中文錯誤訊息（絕不洩漏 API Key）"""
        if status_code in (401, 403):
            return f"{cls.PROVIDER_NAME} API Key 無效或權限不足 (HTTP {status_code})"
        if status_code == 429:
            return f"{cls.PROVIDER_NAME} API 額度不足或請求過於頻繁 (HTTP 429)"
        if status_code in (500, 502, 503, 504):
            return f"{cls.PROVIDER_NAME} 服務暫時無法使用 (HTTP {status_code})"
        return f"{cls.PROVIDER_NAME} 服務連線異常 (HTTP {status_code})"

    @classmethod
    def _post_json(
        cls,
        url: str,
        payload: Dict[str, Any],
        headers: Dict[str, str],
        timeout: int = 20,
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_backoff_base: float = DEFAULT_RETRY_BACKOFF_BASE,
    ) -> Dict[str, Any]:
        """統一執行 JSON POST 請求並處理錯誤分類，針對 429/500/502/503/504 執行有限次退避重試。"""
        safe_retries = max(0, min(5, int(max_retries)))
        safe_backoff = max(0.0, min(5.0, float(retry_backoff_base)))
        encoded = json.dumps(payload).encode("utf-8")
        total_waited = 0.0

        for attempt in range(safe_retries + 1):
            req = urllib.request.Request(
                url,
                data=encoded,
                headers=headers,
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                status_code = getattr(e, "code", 0)
                if status_code in _RETRYABLE_HTTP_STATUS_CODES and attempt < safe_retries:
                    delay = safe_backoff * (2 ** attempt)
                    try:
                        hdrs = getattr(e, "headers", None)
                        retry_after = hdrs.get("Retry-After") if hdrs else None
                        if retry_after is not None:
                            delay = min(8.0, max(0.0, float(retry_after)))
                    except Exception:
                        pass
                    remaining_budget = max(0.0, MAX_RETRY_TOTAL_WAIT_SECONDS - total_waited)
                    delay = min(delay, remaining_budget)
                    logger.warning(
                        "[LLMClient] provider=%s http_status=%s transient error; retry %d/%d after %.2fs",
                        cls.PROVIDER_NAME,
                        status_code,
                        attempt + 1,
                        safe_retries,
                        delay,
                    )
                    if delay > 0:
                        time.sleep(delay)
                        total_waited += delay
                    continue
                raise RuntimeError(cls._classify_http_error(status_code)) from None
            except urllib.error.URLError:
                raise RuntimeError(f"{cls.PROVIDER_NAME} 網路連線失敗") from None
            except TimeoutError:
                raise RuntimeError(f"{cls.PROVIDER_NAME} 請求逾時（超過 {timeout} 秒）") from None
            except json.JSONDecodeError:
                raise RuntimeError(f"{cls.PROVIDER_NAME} 回應非合法 JSON 格式") from None
            except Exception as e:
                raise RuntimeError(f"{cls.PROVIDER_NAME} 回應處理異常 ({type(e).__name__})") from None

        raise RuntimeError(f"{cls.PROVIDER_NAME} 服務連線異常")

    @classmethod
    def generate(
        cls,
        prompt: str,
        api_key: str,
        model: Optional[str] = None,
        temperature: float = 0.2,
        timeout: int = 20,
        max_tokens: Optional[int] = None,
        images: Optional[List[Dict[str, Any]]] = None,
        response_json_mode: bool = False,
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_backoff_base: float = DEFAULT_RETRY_BACKOFF_BASE,
    ) -> str:
        raise NotImplementedError

    @classmethod
    def test_connection(
        cls,
        api_key: str,
        model: Optional[str] = None,
        timeout: int = 10,
    ) -> Dict[str, Any]:
        """測試供應商連線與金鑰有效性"""
        target_model = validate_model_name(cls.DEFAULT_MODEL if model is None else model)
        if not api_key or not api_key.strip():
            return {
                "ok": False,
                "provider": cls.PROVIDER_NAME,
                "model": target_model,
                "message": "未提供 API Key",
            }
        try:
            cls.generate(
                prompt="Reply with OK.",
                api_key=api_key,
                model=target_model,
                temperature=0.0,
                timeout=timeout,
            )
            return {
                "ok": True,
                "provider": cls.PROVIDER_NAME,
                "model": target_model,
                "message": "連線成功",
            }
        except Exception as e:
            return {
                "ok": False,
                "provider": cls.PROVIDER_NAME,
                "model": target_model,
                "message": str(e),
            }


class GeminiProvider(BaseLLMProvider):
    """Google Gemini 供應商"""

    PROVIDER_NAME = "gemini"
    DEFAULT_MODEL = "gemini-3.5-flash-lite"
    AVAILABLE_MODELS = ["gemini-3.5-flash-lite", "gemini-3.8-flash"]

    @classmethod
    def generate(
        cls,
        prompt: str,
        api_key: str,
        model: Optional[str] = None,
        temperature: float = 0.2,
        timeout: int = 20,
        max_tokens: Optional[int] = None,
        images: Optional[List[Dict[str, Any]]] = None,
        response_json_mode: bool = False,
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_backoff_base: float = DEFAULT_RETRY_BACKOFF_BASE,
    ) -> str:
        validated_max_tokens = _validate_optional_max_tokens(max_tokens)
        norm_images = _validate_and_normalize_images(images)
        target_model = validate_model_name(cls.DEFAULT_MODEL if model is None else model)
        endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{target_model}:generateContent"
        gen_config: Dict[str, Any] = {"temperature": temperature}
        if validated_max_tokens is not None:
            gen_config["maxOutputTokens"] = validated_max_tokens
        if response_json_mode:
            gen_config["responseMimeType"] = "application/json"

        parts: List[Dict[str, Any]] = [{"text": prompt}]
        for img in norm_images:
            if img["label"]:
                parts.append({"text": img["label"]})
            parts.append({
                "inlineData": {
                    "mimeType": img["mime_type"],
                    "data": img["data"],
                }
            })

        payload = {
            "contents": [{"parts": parts}],
            "generationConfig": gen_config,
        }
        data = cls._post_json(
            endpoint,
            payload=payload,
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": api_key.strip(),
            },
            timeout=timeout,
            max_retries=max_retries,
            retry_backoff_base=retry_backoff_base,
        )
        candidates = data.get("candidates") or []
        if not candidates:
            _set_last_usage(_extract_usage_metadata(cls.PROVIDER_NAME, target_model, data))
            raise RuntimeError("gemini 回傳空白候選結果（可能觸發安全過濾或額度限制）")
        finish_reason = str(candidates[0].get("finishReason") or "").strip()
        resp_parts = ((candidates[0].get("content") or {}).get("parts")) or []
        text_chunks = [
            str(p.get("text") or "")
            for p in resp_parts
            if isinstance(p, dict) and p.get("text") and not p.get("thought")
        ]
        if not text_chunks:
            text_chunks = [str(p.get("text") or "") for p in resp_parts if isinstance(p, dict) and p.get("text")]
        usage_meta = _extract_usage_metadata(cls.PROVIDER_NAME, target_model, data)
        usage_meta["finish_reason"] = finish_reason
        if not text_chunks:
            usage_meta["response_char_len"] = 0
            _set_last_usage(usage_meta)
            raise RuntimeError("gemini 回應未包含有效文字內容")
        joined = "\n".join(text_chunks).strip()
        usage_meta["response_char_len"] = len(joined)
        _set_last_usage(usage_meta)
        return joined


class OpenAIProvider(BaseLLMProvider):
    """OpenAI GPT 供應商"""

    PROVIDER_NAME = "openai"
    DEFAULT_MODEL = "gpt-6-luna"
    AVAILABLE_MODELS = ["gpt-6-luna", "gpt-6.1-terra", "gpt-6.2-sol"]

    @classmethod
    def generate(
        cls,
        prompt: str,
        api_key: str,
        model: Optional[str] = None,
        temperature: float = 0.2,
        timeout: int = 20,
        max_tokens: Optional[int] = None,
        images: Optional[List[Dict[str, Any]]] = None,
        response_json_mode: bool = False,
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_backoff_base: float = DEFAULT_RETRY_BACKOFF_BASE,
    ) -> str:
        validated_max_tokens = _validate_optional_max_tokens(max_tokens)
        norm_images = _validate_and_normalize_images(images)
        target_model = validate_model_name(cls.DEFAULT_MODEL if model is None else model)
        endpoint = "https://api.openai.com/v1/chat/completions"

        if norm_images:
            user_content: Any = [{"type": "text", "text": prompt}]
            for img in norm_images:
                if img["label"]:
                    user_content.append({"type": "text", "text": img["label"]})
                user_content.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{img['mime_type']};base64,{img['data']}",
                        "detail": "high",
                    },
                })
        else:
            user_content = prompt

        payload: Dict[str, Any] = {
            "model": target_model,
            "messages": [{"role": "user", "content": user_content}],
            "temperature": temperature,
        }
        if validated_max_tokens is not None:
            payload["max_tokens"] = validated_max_tokens
        if response_json_mode:
            payload["response_format"] = {"type": "json_object"}

        data = cls._post_json(
            endpoint,
            payload=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key.strip()}",
            },
            timeout=timeout,
            max_retries=max_retries,
            retry_backoff_base=retry_backoff_base,
        )
        _set_last_usage(_extract_usage_metadata(cls.PROVIDER_NAME, target_model, data))
        return data["choices"][0]["message"]["content"].strip()


class AnthropicProvider(BaseLLMProvider):
    """Anthropic Claude 供應商"""

    PROVIDER_NAME = "anthropic"
    DEFAULT_MODEL = "claude-haiku-5-5"
    AVAILABLE_MODELS = ["claude-haiku-5-5", "claude-sonnet-5-5"]

    @classmethod
    def generate(
        cls,
        prompt: str,
        api_key: str,
        model: Optional[str] = None,
        temperature: float = 0.2,
        timeout: int = 20,
        max_tokens: Optional[int] = None,
        images: Optional[List[Dict[str, Any]]] = None,
        response_json_mode: bool = False,
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_backoff_base: float = DEFAULT_RETRY_BACKOFF_BASE,
    ) -> str:
        validated_max_tokens = _validate_optional_max_tokens(max_tokens)
        norm_images = _validate_and_normalize_images(images)
        target_model = validate_model_name(cls.DEFAULT_MODEL if model is None else model)
        endpoint = "https://api.anthropic.com/v1/messages"

        if norm_images:
            user_content: Any = []
            for img in norm_images:
                if img["label"]:
                    user_content.append({"type": "text", "text": img["label"]})
                user_content.append({
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": img["mime_type"],
                        "data": img["data"],
                    },
                })
            user_content.append({"type": "text", "text": prompt})
        else:
            user_content = prompt

        payload = {
            "model": target_model,
            "max_tokens": validated_max_tokens if validated_max_tokens is not None else 2048,
            "temperature": temperature,
            "messages": [{"role": "user", "content": user_content}],
        }
        data = cls._post_json(
            endpoint,
            payload=payload,
            headers={
                "Content-Type": "application/json",
                "x-api-key": api_key.strip(),
                "anthropic-version": "2023-06-01",
            },
            timeout=timeout,
            max_retries=max_retries,
            retry_backoff_base=retry_backoff_base,
        )
        _set_last_usage(_extract_usage_metadata(cls.PROVIDER_NAME, target_model, data))
        blocks = data.get("content") or []
        text_chunks = [
            str(b.get("text") or "")
            for b in blocks
            if isinstance(b, dict) and b.get("text") and b.get("type", "text") == "text"
        ]
        if not text_chunks:
            text_chunks = [str(b.get("text") or "") for b in blocks if isinstance(b, dict) and b.get("text")]
        if not text_chunks:
            raise RuntimeError("anthropic 回應未包含有效文字內容")
        return "\n".join(text_chunks).strip()


class LLMClient:
    """平台統一雲端 AI 呼叫閘道"""

    DEFAULT_MODEL = GeminiProvider.DEFAULT_MODEL
    PROVIDERS: Dict[str, Type[BaseLLMProvider]] = {
        "gemini": GeminiProvider,
        "openai": OpenAIProvider,
        "anthropic": AnthropicProvider,
    }

    @classmethod
    def validate_model_name(cls, model: Any) -> str:
        """公開模型名稱安全格式驗證介面"""
        return validate_model_name(model)

    @classmethod
    def sanitize_error_message(
        cls,
        raw_error: Any,
        *,
        secret_key: Optional[str] = None,
        extra_secrets: Optional[List[str]] = None,
        default_message: str = "AI 服務暫時無法完成",
        max_len: Optional[int] = 200,
    ) -> str:
        """統一清洗錯誤訊息，移除個人 API Key、所有平台環境金鑰、Bearer Token、常見金鑰格式與完整 URL。"""
        text = str(raw_error or "").replace("\r", " ").replace("\n", " ").strip()
        if not text:
            return default_message

        secrets: List[str] = []
        if secret_key and str(secret_key).strip():
            secrets.append(str(secret_key).strip())
        for s in (extra_secrets or []):
            if s and str(s).strip():
                secrets.append(str(s).strip())
        for env_name in ("OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "ANTHROPIC_API_KEY"):
            val = os.environ.get(env_name, "").strip()
            if val:
                secrets.append(val)

        # 由長到短遮罩具體金鑰，避免短子串破壞長金鑰遮罩
        for secret in sorted(set(secrets), key=len, reverse=True):
            if len(secret) >= 4:
                text = text.replace(secret, "[REDACTED]")

        text = re.sub(r"https?://\S+", "[REDACTED_URL]", text, flags=re.IGNORECASE)
        text = re.sub(r"(?i)(bearer\s+)\S+", r"\1[REDACTED]", text)
        text = re.sub(
            r"(?i)(api[_-]?key|x-api-key|x-goog-api-key|key|token|authorization)\s*[:=]\s*['\"]?[^\s,'\";&]+",
            r"\1=[REDACTED]",
            text,
        )
        text = re.sub(r"\bsk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{6,}", "[REDACTED]", text)
        text = re.sub(r"\bAIza[0-9A-Za-z_-]{10,}", "[REDACTED]", text)
        text = re.sub(r"\bAQ\.[A-Za-z0-9._-]{12,}", "[REDACTED]", text)

        if max_len is not None and max_len > 0:
            text = text[:max_len]
        return text or default_message

    @classmethod
    def get_api_key(cls, provider: str = "gemini") -> str:
        """從後端環境變數安全讀取指定供應商之平台 API Key（不寫入日誌或回傳前端）"""
        key = (provider or "").strip().lower()
        if key == "openai":
            return os.environ.get("OPENAI_API_KEY", "").strip()
        if key == "anthropic":
            return os.environ.get("ANTHROPIC_API_KEY", "").strip()
        if key == "gemini":
            return (
                os.environ.get("GEMINI_API_KEY", "").strip()
                or os.environ.get("GOOGLE_API_KEY", "").strip()
            )
        return ""

    @classmethod
    def get_fallback_api_keys(cls, provider: str = "gemini") -> List[str]:
        """從後端環境變數安全讀取備援 API Key 清單（去重且不等於主 Key；絕不回傳前端或寫入日誌）。"""
        prov = (provider or "").strip().lower()
        primary = cls.get_api_key(provider=prov)
        candidates: List[str] = []
        if prov == "gemini":
            fb = os.environ.get("GEMINI_API_KEY_FALLBACK", "").strip()
            if fb:
                candidates.append(fb)
        out: List[str] = []
        seen = {primary} if primary else set()
        for k in candidates:
            if k and k not in seen:
                seen.add(k)
                out.append(k)
        return out

    @classmethod
    def is_configured(cls, provider: str = "gemini") -> bool:
        """檢查平台後端是否已設定指定供應商之有效 API Key"""
        return bool(cls.get_api_key(provider=provider))

    @classmethod
    def get_configured_platform_provider(cls) -> Optional[str]:
        """讀取環境變數 STUDYFLOW_PLATFORM_PROVIDER：
        - 未設定或空字串：回傳 None（改用自動偵測順序）。
        - 有效值（忽略大小寫與前後空白）：回傳 'gemini' | 'openai' | 'anthropic'。
        - 無效值：採 fail-closed 拋出安全 ValueError（絕不靜默回退、絕不包含敏感資訊）。
        """
        raw = os.environ.get("STUDYFLOW_PLATFORM_PROVIDER")
        if raw is None or raw == "":
            return None
        cleaned = raw.strip().lower()
        if not cleaned or cleaned not in _SUPPORTED_PLATFORM_PROVIDERS:
            raise ValueError(
                "無效的 STUDYFLOW_PLATFORM_PROVIDER 設定（僅支援 gemini、openai、anthropic）。"
            )
        return cleaned

    @classmethod
    def get_platform_model_override(cls) -> Optional[str]:
        """讀取環境變數 STUDYFLOW_PLATFORM_MODEL（僅供平台 AI 使用，不得影響個人 AI）：
        - 未設定或空字串：回傳 None。
        - 有設定值：去除前後空白後執行嚴格模型格式驗證；僅空白或格式不合法則 fail-closed 拋出 ValueError。
        """
        raw = os.environ.get("STUDYFLOW_PLATFORM_MODEL")
        if raw is None or raw == "":
            return None
        cleaned = raw.strip()
        if not cleaned:
            raise ValueError("STUDYFLOW_PLATFORM_MODEL 設定無效：不可為純空白字串。")
        return validate_model_name(cleaned)

    @classmethod
    def get_default_platform_provider(cls) -> str:
        """決定平台 AI 供應商：
        1. 若明確設定 STUDYFLOW_PLATFORM_PROVIDER，優先採用（無效值 fail-closed，絕不靜默切換）。
        2. 未設定時依自動偵測順序：openai -> gemini -> anthropic；皆無 Key 時預設 gemini。
        """
        explicit = cls.get_configured_platform_provider()
        if explicit is not None:
            return explicit
        if cls.is_configured("openai"):
            return "openai"
        if cls.is_configured("gemini"):
            return "gemini"
        if cls.is_configured("anthropic"):
            return "anthropic"
        return "gemini"

    @classmethod
    def get_provider(cls, provider_name: str = "gemini") -> Type[BaseLLMProvider]:
        key = (provider_name or "").strip().lower()
        if key not in cls.PROVIDERS:
            raise ValueError("不支援的 AI 供應商（僅支援 gemini、openai、anthropic）。")
        return cls.PROVIDERS[key]

    @classmethod
    def resolve_runtime_config(
        cls,
        *,
        ai_source: str = "platform",
        provider: Optional[str] = None,
        model: Optional[str] = None,
        personal_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """解析本次請求的 AI 執行期中繼組態（嚴格僅回傳安全中繼欄位，絕不包含任何 API Key 字串）"""
        active_source = "personal" if str(ai_source or "").strip().lower() == "personal" else "platform"
        if active_source == "personal":
            active_provider_name = (provider or "gemini").strip().lower()
            provider_cls = cls.get_provider(active_provider_name)
            has_key = bool(str(personal_key or "").strip())
            resolved_model = (
                validate_model_name(model)
                if model is not None
                else provider_cls.DEFAULT_MODEL
            )
        else:
            requested_provider = str(provider or "").strip().lower()
            active_provider_name = requested_provider or cls.get_default_platform_provider()
            provider_cls = cls.get_provider(active_provider_name)
            has_key = cls.is_configured(provider=provider_cls.PROVIDER_NAME)
            if model is not None:
                resolved_model = validate_model_name(model)
            else:
                platform_override = cls.get_platform_model_override()
                resolved_model = (
                    platform_override
                    if platform_override is not None
                    else provider_cls.DEFAULT_MODEL
                )

        return {
            "ai_source": active_source,
            "provider": provider_cls.PROVIDER_NAME,
            "model": resolved_model,
            "has_key": has_key,
        }

    @staticmethod
    def _repair_common_json_glitches(text: str) -> str:
        """安全修復 LLM 常見可逆 JSON 語法瑕疵（無效反斜線如 LaTeX \\sum、物件／陣列尾隨逗號），絕不補造內容。"""
        # 1. 修復無效反斜線跳脫（保留合法 JSON 跳脫 \" \\ \/ \b \f \n \r \t \uXXXX）
        repaired = re.sub(r'\\(?!["\\/bfnrtu])', r'\\\\', text)
        # 2. 移除 } 或 ] 前的尾隨逗號
        repaired = re.sub(r',\s*([}\]])', r'\1', repaired)
        return repaired

    @classmethod
    def parse_json_response(
        cls,
        raw_text: Any,
        *,
        expected_type: Optional[Type[Any]] = None,
    ) -> Any:
        """安全解析 LLM 回應中的結構化 JSON（支援剝除 markdown 程式碼圍欄、前後敘述容錯、無效反斜線與尾隨逗號修復，並拒絕 NaN/Infinity）"""
        if not isinstance(raw_text, str) or not raw_text.strip():
            raise LLMJsonParseError("LLM 回應為空，無法解析為 JSON")

        cleaned = raw_text.strip()
        # 若整段被 markdown code fence 包住，先擷取內部內容
        fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned, flags=re.IGNORECASE)
        candidates = [cleaned]
        if fence_match:
            candidates.insert(0, fence_match.group(1).strip())

        decoder = json.JSONDecoder(strict=False, parse_constant=_reject_non_finite_json_constant)
        parsed: Any = None
        parsed_ok = False
        last_decode_err: Optional[json.JSONDecodeError] = None

        for raw_cand in candidates:
            if not raw_cand:
                continue
            variants = [raw_cand]
            repaired = cls._repair_common_json_glitches(raw_cand)
            if repaired != raw_cand:
                variants.append(repaired)
            for text in variants:
                try:
                    parsed = json.loads(text, strict=False, parse_constant=_reject_non_finite_json_constant)
                    parsed_ok = True
                    break
                except LLMJsonParseError:
                    raise
                except json.JSONDecodeError as je:
                    last_decode_err = je

                # 容錯：嘗試從第一個 '{' 或 '[' 位置以 raw_decode 萃取最外層合法 JSON 物件／陣列
                start_indices = [idx for idx in (text.find("{"), text.find("[")) if idx >= 0]
                if start_indices:
                    first_idx = min(start_indices)
                    try:
                        parsed, _ = decoder.raw_decode(text, first_idx)
                        parsed_ok = True
                        break
                    except LLMJsonParseError:
                        raise
                    except json.JSONDecodeError as je:
                        last_decode_err = je
                        continue
            if parsed_ok:
                break

        if not parsed_ok:
            if last_decode_err is not None:
                logger.warning(
                    "[LLMClient] JSONDecodeError: %s at pos=%s (line=%s col=%s, raw_len=%d)",
                    last_decode_err.msg,
                    last_decode_err.pos,
                    last_decode_err.lineno,
                    last_decode_err.colno,
                    len(cleaned),
                )
            raise LLMJsonParseError("無法從 LLM 回應中解析合法的 JSON 結構")

        if expected_type is not None and not isinstance(parsed, expected_type):
            raise LLMJsonParseError(
                f"LLM 回應 JSON 型別不符預期：預期 {expected_type.__name__}，實際為 {type(parsed).__name__}"
            )

        return parsed

    @classmethod
    def get_recommended_models(cls, provider: Optional[str] = None) -> Any:
        """回傳 2026/12 現行活躍推薦模型清單（不含已退役／Deprecated 模型）。"""
        if provider is None:
            return {k: list(v) for k, v in RECOMMENDED_ACTIVE_MODELS.items()}
        prov = cls.get_provider(provider).PROVIDER_NAME
        return list(RECOMMENDED_ACTIVE_MODELS.get(prov, []))

    @classmethod
    def get_last_usage(cls) -> Optional[Dict[str, Any]]:
        """取得目前執行緒最近一次雲端呼叫的標準化 usage metadata（若無則回傳 None）。"""
        u = getattr(_USAGE_TLS, "last_usage", None)
        return dict(u) if isinstance(u, dict) else None

    @classmethod
    def estimate_usage_cost_usd(cls, usage: Optional[Dict[str, Any]]) -> Optional[float]:
        """依據模型能力表最新官方單價計算實際 usage 對應之預估 USD 費用（未知定價回傳 None）。"""
        if not isinstance(usage, dict) or not usage.get("usage_available"):
            return None
        prov = str(usage.get("provider") or "").strip().lower()
        model = str(usage.get("model") or "").strip()
        if not prov or not model:
            return None
        try:
            cap = cls.get_model_capability(prov, model)
        except Exception:
            return None
        p_in = cap.get("price_input_per_1m_usd")
        p_out = cap.get("price_output_per_1m_usd")
        if p_in is None or p_out is None:
            return None
        in_toks = int(usage.get("prompt_token_count") or 0)
        # Gemini 的 candidatesTokenCount 不含 thoughtsTokenCount（需相加）；
        # OpenAI 的 completion_tokens 與 Anthropic 的 output_tokens 已包含推理／思考 token，不得重複加計。
        if prov == "gemini":
            out_toks = int(usage.get("candidates_token_count") or 0) + int(usage.get("thoughts_token_count") or 0)
        else:
            out_toks = int(usage.get("candidates_token_count") or 0)
        return round((in_toks / 1_000_000.0) * float(p_in) + (out_toks / 1_000_000.0) * float(p_out), 6)

    @classmethod
    def get_model_capability(
        cls,
        provider: str = "gemini",
        model: Optional[str] = None,
    ) -> Dict[str, Any]:
        """依據 2026/12 官方模型狀態回傳保守能力表、退役標記（is_deprecated）與最新參考單價。
        - 絕不將已退役或標示 Deprecated 的模型（如 gemini-2.5-*、gpt-4o*、gpt-4.1*、gpt-5*、claude-3-5-*）標為推薦。
        - 未知／自訂模型採 fail-safe 保守預設（16K budget、supports_vision=False）。
        """
        provider_cls = cls.get_provider(provider)
        prov = provider_cls.PROVIDER_NAME
        resolved_model = validate_model_name(model) if model is not None else provider_cls.DEFAULT_MODEL
        ml = resolved_model.lower()

        profile: Dict[str, Any] = {
            "provider": prov,
            "model": resolved_model,
            "max_context_tokens": 32000,
            "effective_input_budget": 16000,
            "max_output_tokens": 4096,
            "default_timeout": 90,
            "supports_vision": False,
            "supports_json_mode": False,
            "is_known_model": False,
            "is_deprecated": False,
            "is_recommended": False,
            "deprecation_note": None,
            "price_input_per_1m_usd": None,
            "price_output_per_1m_usd": None,
            "pricing_note": None,
        }

        if prov == "gemini":
            if ml == "gemini-3.8-flash" or ml.startswith("gemini-3.8-flash-"):
                profile.update({
                    "max_context_tokens": 1000000,
                    "effective_input_budget": 45000,
                    "max_output_tokens": 6144,
                    "default_timeout": 120,
                    "supports_vision": True,
                    "supports_json_mode": True,
                    "is_known_model": True,
                    "is_recommended": True,
                    "price_input_per_1m_usd": 0.75,
                    "price_output_per_1m_usd": 3.75,
                    "pricing_note": "推廣價（至 2026/12/31；2027/01/01 起標準價 $1.50 / $7.50 per 1M tokens）",
                })
            elif ml in ("gemini-3.7-flash", "gemini-3.6-flash"):
                profile.update({
                    "max_context_tokens": 1000000,
                    "effective_input_budget": 45000,
                    "max_output_tokens": 6144,
                    "default_timeout": 120,
                    "supports_vision": True,
                    "supports_json_mode": True,
                    "is_known_model": True,
                    "price_input_per_1m_usd": 0.75,
                    "price_output_per_1m_usd": 3.75,
                    "pricing_note": "推廣價（至 2026/12/31）",
                })
            elif ml == "gemini-3.5-flash-lite" or ml.startswith("gemini-3.5-flash-lite-"):
                profile.update({
                    "max_context_tokens": 256000,
                    "effective_input_budget": 24000,
                    "max_output_tokens": 4096,
                    "default_timeout": 90,
                    "supports_vision": True,
                    "supports_json_mode": True,
                    "is_known_model": True,
                    "is_recommended": True,
                    "pricing_note": "請以 Google AI Studio 最新帳單單價為準",
                })
            elif ml.startswith("gemini-4-hydrogen"):
                profile.update({
                    "max_context_tokens": 1000000,
                    "effective_input_budget": 45000,
                    "max_output_tokens": 6144,
                    "default_timeout": 120,
                    "supports_vision": True,
                    "supports_json_mode": True,
                    "is_known_model": True,
                    "is_recommended": True,
                    "price_input_per_1m_usd": 1.50,
                    "price_output_per_1m_usd": 7.50,
                })
            elif ml.startswith("gemini-4-neon"):
                profile.update({
                    "max_context_tokens": 1000000,
                    "effective_input_budget": 45000,
                    "max_output_tokens": 6144,
                    "default_timeout": 120,
                    "supports_vision": True,
                    "supports_json_mode": True,
                    "is_known_model": True,
                    "price_input_per_1m_usd": 3.00,
                    "price_output_per_1m_usd": 15.00,
                })
            elif ml.startswith("gemini-4-carbon"):
                profile.update({
                    "max_context_tokens": 1000000,
                    "effective_input_budget": 45000,
                    "max_output_tokens": 6144,
                    "default_timeout": 120,
                    "supports_vision": True,
                    "supports_json_mode": True,
                    "is_known_model": True,
                    "price_input_per_1m_usd": 4.00,
                    "price_output_per_1m_usd": 20.00,
                })
            elif ml.startswith("gemini-3.1-pro"):
                profile.update({
                    "max_context_tokens": 1000000,
                    "effective_input_budget": 45000,
                    "max_output_tokens": 6144,
                    "default_timeout": 120,
                    "supports_vision": True,
                    "supports_json_mode": True,
                    "is_known_model": True,
                    "price_input_per_1m_usd": 2.00,
                    "price_output_per_1m_usd": 12.00,
                })
            elif ml.startswith(("gemini-2.5-", "gemini-2.0-", "gemini-1.5-")):
                profile.update({
                    "max_context_tokens": 128000,
                    "effective_input_budget": 24000,
                    "max_output_tokens": 4096,
                    "default_timeout": 90,
                    "supports_vision": True,
                    "supports_json_mode": True,
                    "is_known_model": True,
                    "is_deprecated": True,
                    "deprecation_note": "Google 已將 Gemini 1.5/2.0/2.5 標示為 Deprecated 或退役，請改用 gemini-3.8-flash。",
                })
        elif prov == "openai":
            if "gpt-6-luna" in ml:
                profile.update({
                    "max_context_tokens": 1050000,
                    "effective_input_budget": 28000,
                    "max_output_tokens": 4096,
                    "default_timeout": 90,
                    "supports_vision": True,
                    "supports_json_mode": True,
                    "is_known_model": True,
                    "is_recommended": True,
                    "price_input_per_1m_usd": 0.10,
                    "price_output_per_1m_usd": 0.50,
                })
            elif "gpt-6.1-terra" in ml:
                profile.update({
                    "max_context_tokens": 1050000,
                    "effective_input_budget": 45000,
                    "max_output_tokens": 6144,
                    "default_timeout": 120,
                    "supports_vision": True,
                    "supports_json_mode": True,
                    "is_known_model": True,
                    "is_recommended": True,
                    "price_input_per_1m_usd": 1.00,
                    "price_output_per_1m_usd": 5.00,
                })
            elif "gpt-6.2-sol" in ml:
                profile.update({
                    "max_context_tokens": 1050000,
                    "effective_input_budget": 45000,
                    "max_output_tokens": 6144,
                    "default_timeout": 120,
                    "supports_vision": True,
                    "supports_json_mode": True,
                    "is_known_model": True,
                    "is_recommended": True,
                    "price_input_per_1m_usd": 2.00,
                    "price_output_per_1m_usd": 10.00,
                })
            elif "gpt-6.3-astra" in ml or "gpt-6.2-astra" in ml:
                profile.update({
                    "max_context_tokens": 1050000,
                    "effective_input_budget": 45000,
                    "max_output_tokens": 6144,
                    "default_timeout": 120,
                    "supports_vision": True,
                    "supports_json_mode": True,
                    "is_known_model": True,
                    "price_input_per_1m_usd": 8.00,
                    "price_output_per_1m_usd": 40.00,
                })
            elif ml.startswith(("gpt-4o", "gpt-4.1", "gpt-5", "o3")):
                profile.update({
                    "max_context_tokens": 128000,
                    "effective_input_budget": 24000,
                    "max_output_tokens": 4096,
                    "default_timeout": 90,
                    "supports_vision": True,
                    "supports_json_mode": True,
                    "is_known_model": True,
                    "is_deprecated": True,
                    "deprecation_note": "OpenAI 已排定退役或關閉 GPT-4o / GPT-4.1 / GPT-5 / o3，請改用 GPT-6 系列（如 gpt-6-luna / gpt-6.1-terra）。",
                })
        elif prov == "anthropic":
            if "claude-haiku-5-5" in ml:
                profile.update({
                    "max_context_tokens": 1000000,
                    "effective_input_budget": 28000,
                    "max_output_tokens": 4096,
                    "default_timeout": 90,
                    "supports_vision": True,
                    "supports_json_mode": False,
                    "is_known_model": True,
                    "is_recommended": True,
                    "price_input_per_1m_usd": 0.10,
                    "price_output_per_1m_usd": 0.50,
                    "pricing_note": "<100K input tokens 單價（>100K 輸入為 $0.50 / 1M）",
                })
            elif "claude-sonnet-5-5" in ml:
                profile.update({
                    "max_context_tokens": 1000000,
                    "effective_input_budget": 45000,
                    "max_output_tokens": 6144,
                    "default_timeout": 120,
                    "supports_vision": True,
                    "supports_json_mode": False,
                    "is_known_model": True,
                    "is_recommended": True,
                    "price_input_per_1m_usd": 2.00,
                    "price_output_per_1m_usd": 10.00,
                })
            elif "claude-opus-5-5" in ml:
                profile.update({
                    "max_context_tokens": 1000000,
                    "effective_input_budget": 45000,
                    "max_output_tokens": 6144,
                    "default_timeout": 120,
                    "supports_vision": True,
                    "supports_json_mode": False,
                    "is_known_model": True,
                    "price_input_per_1m_usd": 4.00,
                    "price_output_per_1m_usd": 20.00,
                })
            elif "claude-3-5-" in ml or "claude-3-7-" in ml:
                profile.update({
                    "max_context_tokens": 200000,
                    "effective_input_budget": 24000,
                    "max_output_tokens": 4096,
                    "default_timeout": 90,
                    "supports_vision": True,
                    "supports_json_mode": False,
                    "is_known_model": True,
                    "is_deprecated": True,
                    "deprecation_note": "Anthropic 已退役 Claude 3.5 系列（呼叫將回傳 404），請改用 claude-haiku-5-5 或 claude-sonnet-5-5。",
                })

        # 允許開發者透過環境變數微調有效輸入預算（安全範圍 4000 ~ 120000）
        env_budget = os.environ.get("STUDYFLOW_MODEL_INPUT_BUDGET", "").strip()
        if env_budget.isdigit():
            val = int(env_budget)
            if 4000 <= val <= 120000:
                profile["effective_input_budget"] = min(val, profile["max_context_tokens"])

        return profile

    @classmethod
    def generate(
        cls,
        prompt: str,
        temperature: float = 0.2,
        model: Optional[str] = None,
        timeout: int = 20,
        provider: str = "gemini",
        api_key: Optional[str] = None,
        max_tokens: Optional[int] = None,
        images: Optional[List[Dict[str, Any]]] = None,
        response_json_mode: bool = False,
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_backoff_base: float = DEFAULT_RETRY_BACKOFF_BASE,
    ) -> str:
        """呼叫指定 AI 供應商生成回應（支援多模態圖片、JSON 模式與有限次退避重試，保持既有相容性）"""
        validated_max_tokens = _validate_optional_max_tokens(max_tokens)
        norm_images = _validate_and_normalize_images(images)
        provider_cls = cls.get_provider(provider)
        is_personal_call = bool((api_key or "").strip())
        resolved_key = (api_key or "").strip() if is_personal_call else cls.get_api_key(provider=provider_cls.PROVIDER_NAME)

        if model is not None:
            resolved_model = validate_model_name(model)
        elif not is_personal_call:
            platform_override = cls.get_platform_model_override()
            resolved_model = (
                platform_override
                if platform_override is not None
                else provider_cls.DEFAULT_MODEL
            )
        else:
            resolved_model = provider_cls.DEFAULT_MODEL

        if not resolved_key:
            raise ValueError(f"尚未設定 {provider_cls.PROVIDER_NAME} API Key。")

        call_kwargs: Dict[str, Any] = {
            "prompt": prompt,
            "api_key": resolved_key,
            "model": resolved_model,
            "temperature": temperature,
            "timeout": timeout,
        }
        if validated_max_tokens is not None:
            call_kwargs["max_tokens"] = validated_max_tokens
        if norm_images:
            call_kwargs["images"] = norm_images
        if response_json_mode:
            call_kwargs["response_json_mode"] = True
        if max_retries != DEFAULT_MAX_RETRIES:
            call_kwargs["max_retries"] = max_retries
        if retry_backoff_base != DEFAULT_RETRY_BACKOFF_BASE:
            call_kwargs["retry_backoff_base"] = retry_backoff_base

        return cls._generate_with_fallback(
            provider_cls=provider_cls,
            resolved_model=resolved_model,
            resolved_key=resolved_key,
            is_personal_call=is_personal_call,
            call_kwargs=call_kwargs,
        )

    @staticmethod
    def _is_transient_error(exc: Exception) -> bool:
        """判斷例外是否屬於適合切換備援模型的暫時性服務／限流錯誤（不對 400/401/403/404 切換）。"""
        msg = str(exc or "").lower()
        non_retryable_cues = ("401", "403", "400", "404", "金鑰無效", "權限不足", "請求參數錯誤", "找不到模型")
        if any(c in msg for c in non_retryable_cues):
            return False
        transient_cues = ("503", "429", "502", "504", "500", "暫時無法服務", "請求過於頻繁", "服務異常", "逾時")
        return any(c in msg for c in transient_cues)

    @classmethod
    def get_fallback_targets(
        cls,
        primary_provider: str,
        primary_model: str,
        *,
        is_personal_call: bool = False,
    ) -> List[Tuple[str, str]]:
        """解析已設定且具備有效 API Key 的備援 (provider, model) 清單（絕不假設未設定之供應商可用）。"""
        if is_personal_call:
            return []
        targets: List[Tuple[str, str]] = []
        seen = {(primary_provider, primary_model)}

        raw_env = str(os.getenv("STUDYFLOW_PLATFORM_FALLBACK_MODELS") or "").strip()
        if raw_env:
            for item in raw_env.split(","):
                tok = item.strip()
                if not tok:
                    continue
                if ":" in tok:
                    p_name, m_name = tok.split(":", 1)
                    p_name = p_name.strip().lower()
                    m_name = m_name.strip()
                else:
                    p_name = primary_provider
                    m_name = tok
                if p_name not in cls.PROVIDERS or not m_name:
                    continue
                try:
                    valid_m = validate_model_name(m_name)
                except ValueError:
                    continue
                if (p_name, valid_m) in seen:
                    continue
                if not cls.get_api_key(provider=p_name):
                    continue
                seen.add((p_name, valid_m))
                targets.append((p_name, valid_m))
            return targets

        # 未顯式設定環境變數時，僅檢查同一已設定供應商之其他可用模型
        prov_cls = cls.PROVIDERS.get(primary_provider)
        if prov_cls is not None and cls.get_api_key(provider=primary_provider):
            for cand_model in getattr(prov_cls, "AVAILABLE_MODELS", []):
                if (primary_provider, cand_model) not in seen:
                    seen.add((primary_provider, cand_model))
                    targets.append((primary_provider, cand_model))
        return targets

    @classmethod
    def _generate_with_fallback(
        cls,
        *,
        provider_cls: Type[BaseLLMProvider],
        resolved_model: str,
        resolved_key: str,
        is_personal_call: bool,
        call_kwargs: Dict[str, Any],
    ) -> str:
        try:
            return provider_cls.generate(**call_kwargs)
        except Exception as primary_exc:
            if not cls._is_transient_error(primary_exc):
                raise

            last_exc: Exception = primary_exc
            tried_labels: List[str] = []

            # 1. 先嘗試同一模型的備援 API Key（僅平台模式，且不對非暫時性錯誤切換）
            if not is_personal_call:
                fallback_keys = cls.get_fallback_api_keys(provider_cls.PROVIDER_NAME)
                for idx, fb_key in enumerate(fallback_keys, 1):
                    key_slot = f"fallback_{idx}"
                    tried_labels.append(f"{provider_cls.PROVIDER_NAME}/{resolved_model}[{key_slot}]")
                    logger.warning(
                        "[LLMClient] key_slot=primary provider=%s model=%s failed transiently; switching to key_slot=%s",
                        provider_cls.PROVIDER_NAME,
                        resolved_model,
                        key_slot,
                    )
                    fb_key_kwargs = dict(call_kwargs)
                    fb_key_kwargs["api_key"] = fb_key
                    try:
                        out = provider_cls.generate(**fb_key_kwargs)
                        logger.info(
                            "[LLMClient] key_slot=%s provider=%s model=%s succeeded after primary key failure",
                            key_slot,
                            provider_cls.PROVIDER_NAME,
                            resolved_model,
                        )
                        return out
                    except Exception as fb_key_exc:
                        last_exc = fb_key_exc
                        safe_fb_key_err = cls.sanitize_error_message(
                            cls.sanitize_error_message(fb_key_exc, secret_key=fb_key),
                            secret_key=resolved_key,
                        )
                        logger.warning(
                            "[LLMClient] key_slot=%s provider=%s model=%s failed (%s)",
                            key_slot,
                            provider_cls.PROVIDER_NAME,
                            resolved_model,
                            safe_fb_key_err,
                        )
                        if not cls._is_transient_error(fb_key_exc):
                            break

            # 2. 備援 Key 仍失敗（或未設定）時，再進入既有模型備援機制
            fallbacks = cls.get_fallback_targets(
                provider_cls.PROVIDER_NAME,
                resolved_model,
                is_personal_call=is_personal_call,
            )
            if not fallbacks:
                safe_primary = cls.sanitize_error_message(last_exc, secret_key=resolved_key)
                logger.warning(
                    "[LLMClient] primary %s/%s failed transiently (%s); no configured fallback available",
                    provider_cls.PROVIDER_NAME,
                    resolved_model,
                    safe_primary,
                )
                if tried_labels:
                    raise RuntimeError(
                        f"主要金鑰 {provider_cls.PROVIDER_NAME}/{resolved_model} 與備援（{', '.join(tried_labels)}）皆暫時無法完成：{safe_primary}"
                    ) from None
                raise

            for fb_provider, fb_model in fallbacks:
                fb_cls = cls.get_provider(fb_provider)
                fb_key = cls.get_api_key(provider=fb_provider)
                if not fb_key:
                    continue
                tried_labels.append(f"{fb_provider}/{fb_model}")
                logger.warning(
                    "[LLMClient] primary %s/%s failed transiently; switching to fallback %s/%s",
                    provider_cls.PROVIDER_NAME,
                    resolved_model,
                    fb_provider,
                    fb_model,
                )
                fb_kwargs = dict(call_kwargs)
                fb_kwargs["api_key"] = fb_key
                fb_kwargs["model"] = fb_model
                try:
                    out = fb_cls.generate(**fb_kwargs)
                    logger.info(
                        "[LLMClient] fallback %s/%s succeeded after primary %s/%s failure",
                        fb_provider,
                        fb_model,
                        provider_cls.PROVIDER_NAME,
                        resolved_model,
                    )
                    return out
                except Exception as fb_exc:
                    last_exc = fb_exc
                    safe_fb = cls.sanitize_error_message(fb_exc, secret_key=fb_key)
                    logger.warning(
                        "[LLMClient] fallback %s/%s also failed (%s)",
                        fb_provider,
                        fb_model,
                        safe_fb,
                    )

            safe_last = cls.sanitize_error_message(last_exc, secret_key=resolved_key)
            raise RuntimeError(
                f"主要模型 {provider_cls.PROVIDER_NAME}/{resolved_model} 與備援模型（{', '.join(tried_labels)}）皆暫時無法完成：{safe_last}"
            ) from None

    @classmethod
    def generate_json(
        cls,
        prompt: str,
        *,
        temperature: float = 0.2,
        model: Optional[str] = None,
        timeout: int = 30,
        provider: str = "gemini",
        api_key: Optional[str] = None,
        max_tokens: Optional[int] = None,
        expected_type: Optional[Type[Any]] = dict,
        images: Optional[List[Dict[str, Any]]] = None,
        response_json_mode: bool = False,
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_backoff_base: float = DEFAULT_RETRY_BACKOFF_BASE,
    ) -> Any:
        """透過既有 LLMClient.generate() 呼叫雲端 AI 並解析結構化 JSON（支援多模態圖片與原生 JSON 模式）"""
        gen_kwargs: Dict[str, Any] = {
            "prompt": prompt,
            "temperature": temperature,
            "model": model,
            "timeout": timeout,
            "provider": provider,
            "api_key": api_key,
            "max_tokens": max_tokens,
        }
        if images:
            gen_kwargs["images"] = images
        if response_json_mode:
            gen_kwargs["response_json_mode"] = True
        if max_retries != DEFAULT_MAX_RETRIES:
            gen_kwargs["max_retries"] = max_retries
        if retry_backoff_base != DEFAULT_RETRY_BACKOFF_BASE:
            gen_kwargs["retry_backoff_base"] = retry_backoff_base

        raw_text = cls.generate(**gen_kwargs)
        try:
            return cls.parse_json_response(raw_text, expected_type=expected_type)
        except LLMJsonParseError as first_err:
            # 僅對可修復的格式錯誤（非型別不符）或輸出截斷執行至多 1 次格式修復重試
            is_type_mismatch = "型別不符預期" in str(first_err)
            if is_type_mismatch or max_retries <= 0:
                raise

            last_usage = cls.get_last_usage() or {}
            finish_reason = str(last_usage.get("finish_reason") or "").upper()
            is_truncated = finish_reason in ("MAX_TOKENS", "LENGTH")
            cur_max_tok = int(gen_kwargs.get("max_tokens") or 4096)

            logger.warning(
                "[LLMClient] generate_json parse failed on %s/%s (%s; finish_reason=%s, resp_len=%d, out_tokens=%s, max_tokens=%d); performing 1 bounded format-repair retry",
                provider,
                model or "default",
                first_err,
                finish_reason or "unknown",
                len(raw_text or ""),
                last_usage.get("candidates_token_count"),
                cur_max_tok,
            )
            repair_kwargs = dict(gen_kwargs)
            repair_kwargs["temperature"] = 0.0
            if is_truncated:
                repair_kwargs["max_tokens"] = min(8192, max(cur_max_tok * 2, 8192))
            repair_kwargs["prompt"] = (
                f"{prompt}\n\n"
                "【重要格式修正要求】請僅輸出單一完整且合法的 JSON，所有反斜線（如 LaTeX 公式）須雙重跳脫（例如 \\\\sum），不得包含多餘說明文字或未閉合括號。"
                + ("請精簡冗長重複敘述，確保完整輸出所有必填欄位並正確閉合 JSON 結尾。" if is_truncated else "")
            )
            try:
                repaired_raw = cls.generate(**repair_kwargs)
                return cls.parse_json_response(repaired_raw, expected_type=expected_type)
            except LLMJsonParseError as retry_err:
                # 修復重試仍失敗時，若為平台模式且有已設定之備援模型，嘗試切換備援模型（完整保留 images 等參數並放寬備援 max_tokens）
                is_personal = bool((api_key or "").strip())
                prov_cls = cls.get_provider(provider)
                eff_model = model or cls.get_platform_model_override() or prov_cls.DEFAULT_MODEL
                fallbacks = cls.get_fallback_targets(
                    prov_cls.PROVIDER_NAME,
                    eff_model,
                    is_personal_call=is_personal,
                )
                for fb_prov, fb_model in fallbacks:
                    fb_cap = cls.get_model_capability(fb_prov, fb_model)
                    fb_max_tok = max(cur_max_tok, int(fb_cap.get("max_output_tokens") or 6144))
                    if is_truncated:
                        fb_max_tok = min(8192, max(fb_max_tok, 8192))
                    logger.warning(
                        "[LLMClient] generate_json format-repair failed on %s/%s; switching to fallback %s/%s (max_tokens=%d)",
                        prov_cls.PROVIDER_NAME,
                        eff_model,
                        fb_prov,
                        fb_model,
                        fb_max_tok,
                    )
                    fb_kwargs = dict(gen_kwargs)
                    fb_kwargs["provider"] = fb_prov
                    fb_kwargs["model"] = fb_model
                    fb_kwargs["api_key"] = None
                    fb_kwargs["max_tokens"] = fb_max_tok
                    try:
                        fb_raw = cls.generate(**fb_kwargs)
                        return cls.parse_json_response(fb_raw, expected_type=expected_type)
                    except Exception:
                        continue
                raise retry_err

    @classmethod
    def generate_json_with_usage(
        cls,
        prompt: str,
        *,
        temperature: float = 0.2,
        model: Optional[str] = None,
        timeout: int = 30,
        provider: str = "gemini",
        api_key: Optional[str] = None,
        max_tokens: Optional[int] = None,
        expected_type: Optional[Type[Any]] = dict,
        images: Optional[List[Dict[str, Any]]] = None,
        response_json_mode: bool = False,
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_backoff_base: float = DEFAULT_RETRY_BACKOFF_BASE,
    ) -> Dict[str, Any]:
        """執行結構化 JSON 請求並同步回傳該次呼叫之實際 usage metadata 與預估 USD 費用。"""
        _set_last_usage(None)
        parsed = cls.generate_json(
            prompt,
            temperature=temperature,
            model=model,
            timeout=timeout,
            provider=provider,
            api_key=api_key,
            max_tokens=max_tokens,
            expected_type=expected_type,
            images=images,
            response_json_mode=response_json_mode,
            max_retries=max_retries,
            retry_backoff_base=retry_backoff_base,
        )
        usage = cls.get_last_usage() or {
            "provider": str(provider or "").lower(),
            "model": str(model or ""),
            "usage_available": False,
            "prompt_token_count": 0,
            "candidates_token_count": 0,
            "thoughts_token_count": 0,
            "cached_content_token_count": 0,
            "total_token_count": 0,
        }
        return {
            "data": parsed,
            "provider": usage["provider"],
            "model": usage["model"],
            "usage": usage,
            "estimated_cost_usd": cls.estimate_usage_cost_usd(usage),
        }

    @classmethod
    def test_connection(
        cls,
        provider: str = "gemini",
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout: int = 10,
        ai_source: Optional[str] = None,
    ) -> Dict[str, Any]:
        """測試指定供應商連線狀態（嚴格隔離平台 AI 與個人 AI，個人模式空白 Key 絕不誤用平台環境金鑰）"""
        src_norm = str(ai_source or "").strip().lower() or None

        if src_norm == "personal":
            try:
                provider_cls = cls.get_provider(provider)
                resolved_model = (
                    validate_model_name(model)
                    if model is not None
                    else provider_cls.DEFAULT_MODEL
                )
            except Exception as exc:
                return {
                    "ok": False,
                    "ai_source": "personal",
                    "provider": str(provider or "").strip().lower() or "gemini",
                    "model": str(model or ""),
                    "message": cls.sanitize_error_message(
                        exc, secret_key=api_key, default_message="個人 AI 設定無效"
                    ),
                }
            personal_clean = str(api_key or "").strip()
            if not personal_clean:
                return {
                    "ok": False,
                    "ai_source": "personal",
                    "provider": provider_cls.PROVIDER_NAME,
                    "model": resolved_model,
                    "message": "未提供個人 API Key，請先輸入您的個人 API Key。",
                }
            res = provider_cls.test_connection(
                api_key=personal_clean,
                model=resolved_model,
                timeout=timeout,
            )
            res["ai_source"] = "personal"
            if not res.get("ok"):
                res["message"] = cls.sanitize_error_message(
                    res.get("message"), secret_key=personal_clean, default_message="個人 AI 連線失敗"
                )
            return res

        if src_norm == "platform":
            try:
                rt = cls.resolve_runtime_config(ai_source="platform")
                provider_cls = cls.get_provider(rt["provider"])
                resolved_model = rt["model"]
            except Exception as exc:
                return {
                    "ok": False,
                    "ai_source": "platform",
                    "provider": str(provider or "").strip().lower() or "gemini",
                    "model": "",
                    "message": cls.sanitize_error_message(
                        exc, default_message="平台 AI 環境設定無效"
                    ),
                }
            platform_key = cls.get_api_key(provider=provider_cls.PROVIDER_NAME)
            if not platform_key:
                return {
                    "ok": False,
                    "ai_source": "platform",
                    "provider": provider_cls.PROVIDER_NAME,
                    "model": resolved_model,
                    "message": f"尚未設定平台 {provider_cls.PROVIDER_NAME} API Key（請檢查環境變數或 .env）。",
                }
            res = provider_cls.test_connection(
                api_key=platform_key,
                model=resolved_model,
                timeout=timeout,
            )
            res["ai_source"] = "platform"
            if not res.get("ok"):
                res["message"] = cls.sanitize_error_message(
                    res.get("message"), secret_key=platform_key, default_message="平台 AI 連線失敗"
                )
            return res

        # 向後相容未傳入 ai_source 的既有呼叫
        provider_cls = cls.get_provider(provider)
        is_personal_call = bool((api_key or "").strip())
        resolved_key = (api_key or "").strip() if is_personal_call else cls.get_api_key(provider=provider_cls.PROVIDER_NAME)
        if model is not None:
            resolved_model = validate_model_name(model)
        elif not is_personal_call:
            platform_override = cls.get_platform_model_override()
            resolved_model = (
                platform_override
                if platform_override is not None
                else provider_cls.DEFAULT_MODEL
            )
        else:
            resolved_model = provider_cls.DEFAULT_MODEL
        return provider_cls.test_connection(
            api_key=resolved_key,
            model=resolved_model,
            timeout=timeout,
        )
