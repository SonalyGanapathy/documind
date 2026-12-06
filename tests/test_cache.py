from app.cache import AnswerCache

ANSWER = {"answer": "24 days", "citations": ["handbook.md"], "grounded": True, "rewrites": 0}


def test_round_trip(cache):
    cache.set("How much leave?", ANSWER)
    assert cache.get("How much leave?") == ANSWER


def test_question_is_normalised(cache):
    cache.set("How much   LEAVE?", ANSWER)
    assert cache.get("how much leave?") == ANSWER


def test_invalidate_hides_old_answers(cache):
    cache.set("How much leave?", ANSWER)
    cache.invalidate()
    assert cache.get("How much leave?") is None


def test_disabled_cache_is_a_no_op():
    cache = AnswerCache(None)
    cache.set("q", ANSWER)
    cache.invalidate()
    assert cache.enabled is False
    assert cache.get("q") is None


def test_unreachable_redis_disables_cache():
    cache = AnswerCache.from_url("redis://localhost:1/0")
    assert cache.enabled is False
