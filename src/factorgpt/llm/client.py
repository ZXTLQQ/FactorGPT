"""使用标准库 urllib 的 OpenAI-compatible HTTP 客户端。"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from typing import Any

from .provenance import ProvenanceLogger
from .schemas import ResearchBrief


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Prevent bearer credentials from crossing a redirect target."""

    def redirect_request(
        self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str
    ) -> None:
        return None


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirectHandler)


def _open_no_redirect(request: urllib.request.Request, timeout: float) -> Any:
    return _NO_REDIRECT_OPENER.open(request, timeout=timeout)


class LLMUnavailable(RuntimeError):
    """缺少密钥、超时或网络/服务端失败；绝不触发模板兜底。"""


class LLMResponseError(RuntimeError):
    """HTTP 成功但响应结构或内容不合法。"""


class OpenAICompatibleClient:
    """温度固定为 0、有限重试且不记录秘密的聊天客户端。

    API key 优先取显式 ``api_key``，否则在每次调用时读取 ``api_key_env``。
    ``repr`` 和 provenance 均不包含 key。``max_retries`` 表示首次请求之外最多
    重试的次数，仅网络错误、超时、HTTP 429 和部分 5xx 可重试。
    """

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        provider: str,
        api_key: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        timeout: float = 30.0,
        max_retries: int = 2,
        backoff_seconds: float = 0.1,
        provenance: ProvenanceLogger | None = None,
        max_response_bytes: int = 4 * 1024 * 1024,
    ) -> None:
        parsed = urllib.parse.urlsplit(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("base_url 必须是完整的 HTTP(S) URL")
        if parsed.scheme == "http" and parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("非本地 LLM 端点必须使用 HTTPS")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("base_url 不能包含用户信息、查询串或 fragment")
        if not model or not provider:
            raise ValueError("model 和 provider 不能为空")
        if not 0 < timeout <= 300:
            raise ValueError("timeout 必须位于 (0, 300] 秒")
        if isinstance(max_retries, bool) or not 0 <= max_retries <= 5:
            raise ValueError("max_retries 必须位于 0..5")
        if not 0 <= backoff_seconds <= 10:
            raise ValueError("backoff_seconds 必须位于 0..10")
        if max_response_bytes < 1024:
            raise ValueError("max_response_bytes 过小")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.provider = provider
        self._explicit_api_key = api_key
        self.api_key_env = api_key_env
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)
        self.backoff_seconds = float(backoff_seconds)
        self.provenance = provenance
        self.max_response_bytes = int(max_response_bytes)

    def __repr__(self) -> str:
        """返回不包含 API key 的安全表示。"""

        return (
            f"{type(self).__name__}(base_url={self.base_url!r}, model={self.model!r}, "
            f"provider={self.provider!r}, timeout={self.timeout!r})"
        )

    def _api_key(self) -> str:
        key = self._explicit_api_key or os.getenv(self.api_key_env, "")
        if not key or not key.strip():
            raise LLMUnavailable(f"LLM 不可用：未提供 API key，且环境变量 {self.api_key_env} 为空")
        return key.strip()

    def _endpoint(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return f"{self.base_url}/chat/completions"

    @staticmethod
    def _is_retryable_http(status: int) -> bool:
        return status == 429 or 500 <= status <= 504

    def _send(self, request: urllib.request.Request) -> bytes:
        with _open_no_redirect(request, timeout=self.timeout) as response:
            status = getattr(response, "status", 200)
            if status >= 400:
                raise LLMResponseError(f"LLM HTTP 状态异常: {status}")
            payload = response.read(self.max_response_bytes + 1)
        if len(payload) > self.max_response_bytes:
            raise LLMResponseError("LLM 响应超过配置的大小上限")
        return payload

    def _record_failure(self, payload: dict[str, Any], trials: int, error: Exception) -> None:
        if self.provenance is not None:
            self.provenance.record(
                request=payload,
                response=None,
                model=self.model,
                provider=self.provider,
                trial_count=trials,
                success=False,
                error_type=type(error).__name__,
            )

    def chat(self, messages: Sequence[dict[str, str]]) -> str:
        """调用 ``/chat/completions`` 并返回文本，失败显式抛出。"""

        if not isinstance(messages, Sequence) or not messages:
            raise ValueError("messages 必须是非空消息序列")
        normalized_messages: list[dict[str, str]] = []
        for message in messages:
            if not isinstance(message, dict) or set(message) != {"role", "content"}:
                raise ValueError("每条消息必须且只能包含 role 和 content")
            if message["role"] not in {"system", "user", "assistant"}:
                raise ValueError("消息 role 不合法")
            if not isinstance(message["content"], str) or not message["content"]:
                raise ValueError("消息 content 必须是非空字符串")
            normalized_messages.append(dict(message))

        key = self._api_key()
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": normalized_messages,
            "temperature": 0,
        }
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        trials = self.max_retries + 1
        for attempt in range(1, trials + 1):
            request = urllib.request.Request(
                self._endpoint(),
                data=body,
                method="POST",
                headers={
                    "Authorization": f"Bearer {key}",
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                    "User-Agent": "factorgpt-research-copilot/1",
                },
            )
            try:
                raw = self._send(request)
            except urllib.error.HTTPError as exc:
                retryable = self._is_retryable_http(exc.code)
                if attempt < trials and retryable:
                    if self.backoff_seconds:
                        time.sleep(self.backoff_seconds * attempt)
                    continue
                self._record_failure(payload, attempt, exc)
                raise LLMUnavailable(f"LLM HTTP 请求失败（状态 {exc.code}）") from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                if attempt < trials:
                    if self.backoff_seconds:
                        time.sleep(self.backoff_seconds * attempt)
                    continue
                self._record_failure(payload, attempt, exc)
                raise LLMUnavailable("LLM 网络请求失败或超时") from exc
            except LLMResponseError as exc:
                self._record_failure(payload, attempt, exc)
                raise

            try:
                decoded = json.loads(raw.decode("utf-8"))
                content = decoded["choices"][0]["message"]["content"]
                if not isinstance(content, str) or not content:
                    raise TypeError("empty content")
            except (
                UnicodeDecodeError,
                json.JSONDecodeError,
                KeyError,
                IndexError,
                TypeError,
            ) as exc:
                error = LLMResponseError("LLM 响应不是合法的 OpenAI chat completion")
                self._record_failure(payload, attempt, error)
                raise error from exc
            if self.provenance is not None:
                self.provenance.record(
                    request=payload,
                    response=content,
                    model=self.model,
                    provider=self.provider,
                    trial_count=attempt,
                    success=True,
                )
            return content
        raise LLMUnavailable("LLM 请求在有限重试后失败")

    def complete(self, *, system: str, user: str) -> str:
        """以 system/user 两条消息发起确定性请求。"""

        return self.chat(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ]
        )

    def generate_brief(self, *, system: str, user: str) -> ResearchBrief:
        """请求并严格解析 ``ResearchBrief``，不提供模板或离线伪响应。"""

        return ResearchBrief.from_json(self.complete(system=system, user=user))


__all__ = ["LLMResponseError", "LLMUnavailable", "OpenAICompatibleClient"]
