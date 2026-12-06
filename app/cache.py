"""Redis answer cache.

Answers are keyed by the normalised question plus a "corpus version" that
changes whenever documents are added or removed, so a cached answer is never
served for a different set of documents. If Redis is unreachable the cache
silently turns itself off and the API keeps working.
"""

from __future__ import annotations

import hashlib
import json
import logging

import redis

logger = logging.getLogger(__name__)

PREFIX = "documind"
VERSION_KEY = f"{PREFIX}:corpus_version"


class AnswerCache:
    def __init__(self, client: redis.Redis | None, ttl_seconds: int = 86400):
        self.client = client
        self.ttl = ttl_seconds

    @classmethod
    def from_url(cls, url: str, ttl_seconds: int = 86400) -> AnswerCache:
        try:
            client = redis.Redis.from_url(url, socket_connect_timeout=2, decode_responses=True)
            client.ping()
            return cls(client, ttl_seconds)
        except redis.RedisError as exc:
            logger.warning("Redis unavailable (%s); answer caching disabled", exc)
            return cls(None, ttl_seconds)

    @property
    def enabled(self) -> bool:
        return self.client is not None

    def _key(self, question: str) -> str:
        version = self.client.get(VERSION_KEY) or "0"
        normalised = " ".join(question.lower().split())
        digest = hashlib.sha256(normalised.encode()).hexdigest()
        return f"{PREFIX}:answer:v{version}:{digest}"

    def get(self, question: str) -> dict | None:
        if not self.enabled:
            return None
        try:
            raw = self.client.get(self._key(question))
            return json.loads(raw) if raw else None
        except redis.RedisError as exc:
            logger.warning("Cache read failed: %s", exc)
            return None

    def set(self, question: str, answer: dict) -> None:
        if not self.enabled:
            return
        try:
            self.client.set(self._key(question), json.dumps(answer), ex=self.ttl)
        except redis.RedisError as exc:
            logger.warning("Cache write failed: %s", exc)

    def invalidate(self) -> None:
        """Call when the document set changes; old answers become unreachable."""
        if not self.enabled:
            return
        try:
            self.client.incr(VERSION_KEY)
        except redis.RedisError as exc:
            logger.warning("Cache invalidation failed: %s", exc)
