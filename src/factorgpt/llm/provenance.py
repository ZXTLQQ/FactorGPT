"""仅记录哈希的 append-only JSONL 研究审计日志。"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _sha256(value: str | bytes) -> str:
    data = value.encode("utf-8") if isinstance(value, str) else value
    return hashlib.sha256(data).hexdigest()


def request_summary(request: dict[str, Any] | str | bytes) -> str:
    """对请求做 SHA-256 摘要；返回值不含原始私有文本。"""

    if isinstance(request, dict):
        canonical = json.dumps(
            request,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        return _sha256(canonical)
    if isinstance(request, (str, bytes)):
        return _sha256(request)
    raise TypeError("request 必须是字典、字符串或 bytes")


@dataclass(frozen=True)
class ProvenanceRecord:
    """一次 LLM 交换的不可逆审计记录。"""

    request_hash: str
    response_hash: str | None
    model: str
    provider: str
    created_at: str
    trial_count: int
    success: bool
    error_type: str | None = None

    def __post_init__(self) -> None:
        if len(self.request_hash) != 64 or not self.request_hash.isalnum():
            raise ValueError("request_hash 必须是 SHA-256 摘要")
        if self.response_hash is not None and (
            len(self.response_hash) != 64 or not self.response_hash.isalnum()
        ):
            raise ValueError("response_hash 必须是 SHA-256 摘要")
        if not self.model or not self.provider:
            raise ValueError("model 和 provider 不能为空")
        if isinstance(self.trial_count, bool) or self.trial_count <= 0:
            raise ValueError("trial_count 必须是正整数")

    def to_dict(self) -> dict[str, Any]:
        """返回可直接写入 JSONL 的记录。"""

        return {
            "request_hash": self.request_hash,
            "response_hash": self.response_hash,
            "model": self.model,
            "provider": self.provider,
            "created_at": self.created_at,
            "trial_count": self.trial_count,
            "success": self.success,
            "error_type": self.error_type,
        }


class ProvenanceLogger:
    """使用单个 ``O_APPEND`` 写入系统调用追加 JSONL。

    每次记录都很短且只执行一次 ``os.write``，避免读写改写和多进程日志行交叉；
    进程内另以锁保护。日志内容没有 API key、prompt 或响应原文。
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def append(self, record: ProvenanceRecord) -> None:
        """原子追加一条记录并同步到磁盘，不截断既有日志。"""

        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = (
            json.dumps(
                record.to_dict(),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8")
        flags = os.O_APPEND | os.O_CREAT | os.O_WRONLY
        if hasattr(os, "O_BINARY"):
            flags |= os.O_BINARY
        with self._lock:
            descriptor = os.open(self.path, flags, 0o600)
            try:
                written = os.write(descriptor, line)
                if written != len(line):
                    raise OSError("provenance JSONL 追加不完整")
                os.fsync(descriptor)
            finally:
                os.close(descriptor)

    def record(
        self,
        *,
        request: dict[str, Any] | str | bytes,
        response: str | bytes | None,
        model: str,
        provider: str,
        trial_count: int,
        success: bool,
        error_type: str | None = None,
        created_at: str | None = None,
    ) -> ProvenanceRecord:
        """生成哈希记录并追加；只有响应原文的 SHA-256 会落盘。"""

        record = ProvenanceRecord(
            request_hash=request_summary(request),
            response_hash=None if response is None else _sha256(response),
            model=model,
            provider=provider,
            created_at=created_at or datetime.now(UTC).isoformat(),
            trial_count=trial_count,
            success=success,
            error_type=error_type,
        )
        self.append(record)
        return record


__all__ = ["ProvenanceLogger", "ProvenanceRecord", "request_summary"]
