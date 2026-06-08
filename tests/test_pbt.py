"""Property-based tests for diskcache using Hypothesis."""

import tempfile
from contextlib import contextmanager

from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.stateful import Bundle, RuleBasedStateMachine, initialize, invariant, rule

import diskcache as dc

keys = st.one_of(st.integers(), st.text(), st.binary(), st.floats(allow_nan=False))
values = st.one_of(st.integers(), st.text(), st.binary(), st.none(), st.booleans(), st.floats(allow_nan=False))


@contextmanager
def fresh_cache(**kwargs):
    with tempfile.TemporaryDirectory() as d:
        with dc.Cache(d, **kwargs) as cache:
            yield cache


@contextmanager
def fresh_fanout(**kwargs):
    with tempfile.TemporaryDirectory() as d:
        with dc.FanoutCache(d, **kwargs) as cache:
            yield cache


# ── set / get ────────────────────────────────────────────────────────────────

@given(key=keys, value=values)
def test_set_then_get(key, value):
    with fresh_cache() as cache:
        cache[key] = value
        assert cache[key] == value


@given(key=keys, v1=values, v2=values)
def test_set_overwrites(key, v1, v2):
    with fresh_cache() as cache:
        cache[key] = v1
        cache[key] = v2
        assert cache[key] == v2


@given(key=keys)
def test_get_missing_returns_default(key):
    with fresh_cache() as cache:
        assert cache.get(key) is None
        assert cache.get(key, default=42) == 42


# ── __contains__ ─────────────────────────────────────────────────────────────

@given(key=keys, value=values)
def test_contains_after_set(key, value):
    with fresh_cache() as cache:
        assert key not in cache
        cache[key] = value
        assert key in cache


@given(key=keys, value=values)
def test_not_contains_after_delete(key, value):
    with fresh_cache() as cache:
        cache[key] = value
        del cache[key]
        assert key not in cache


# ── len ──────────────────────────────────────────────────────────────────────

@given(st.lists(keys, min_size=1, max_size=20, unique=True))
def test_len_matches_unique_keys(unique_keys):
    with fresh_cache() as cache:
        for k in unique_keys:
            cache[k] = 0
        assert len(cache) == len(unique_keys)


# ── add ──────────────────────────────────────────────────────────────────────

@given(key=keys, v1=values, v2=values)
def test_add_does_not_overwrite(key, v1, v2):
    with fresh_cache() as cache:
        cache[key] = v1
        cache.add(key, v2)
        assert cache[key] == v1


@given(key=keys, value=values)
def test_add_on_missing_key_sets_value(key, value):
    with fresh_cache() as cache:
        assert cache.add(key, value)
        assert cache[key] == value


# ── incr / decr ──────────────────────────────────────────────────────────────

@given(key=keys, delta=st.integers(min_value=-1000, max_value=1000))
def test_incr_then_decr_roundtrip(key, delta):
    with fresh_cache() as cache:
        cache[key] = 0
        cache.incr(key, delta)
        cache.decr(key, delta)
        assert cache[key] == 0


@given(key=keys, steps=st.lists(st.integers(min_value=1, max_value=100), min_size=1, max_size=10))
def test_incr_accumulates(key, steps):
    with fresh_cache() as cache:
        cache[key] = 0
        for step in steps:
            cache.incr(key, step)
        assert cache[key] == sum(steps)


# ── pop ──────────────────────────────────────────────────────────────────────

@given(key=keys, value=values)
def test_pop_returns_value_and_removes(key, value):
    with fresh_cache() as cache:
        cache[key] = value
        assert cache.pop(key) == value
        assert key not in cache


@given(key=keys)
def test_pop_missing_returns_default(key):
    with fresh_cache() as cache:
        assert cache.pop(key, default='sentinel') == 'sentinel'


# ── push / pull ───────────────────────────────────────────────────────────────

@given(items=st.lists(values, min_size=1, max_size=20))
def test_push_pull_fifo(items):
    with fresh_cache() as cache:
        for item in items:
            cache.push(item)
        pulled = [cache.pull()[1] for _ in items]
        assert pulled == items


@given(items=st.lists(values, min_size=1, max_size=20))
def test_push_pull_lifo(items):
    with fresh_cache() as cache:
        for item in items:
            cache.push(item, side='back')
        pulled = [cache.pull(side='back')[1] for _ in items]
        assert pulled == list(reversed(items))


# ── evict ────────────────────────────────────────────────────────────────────

@given(
    tagged=st.lists(st.tuples(keys, values), min_size=1, max_size=10, unique_by=lambda x: x[0]),
    other=st.lists(st.tuples(keys, values), min_size=0, max_size=5, unique_by=lambda x: x[0]),
)
def test_evict_removes_only_tagged(tagged, other):
    with fresh_cache(tag_index=True) as cache:
        tagged_keys = {k for k, _ in tagged}
        other_keys = {k for k, _ in other} - tagged_keys
        for k, v in tagged:
            cache.set(k, v, tag='to_evict')
        for k, v in other:
            if k not in tagged_keys:
                cache.set(k, v)
        cache.evict('to_evict')
        for k in tagged_keys:
            assert k not in cache
        for k in other_keys:
            assert k in cache


# ── clear ────────────────────────────────────────────────────────────────────

@given(st.lists(st.tuples(keys, values), min_size=1, max_size=20, unique_by=lambda x: x[0]))
def test_clear_empties_cache(items):
    with fresh_cache() as cache:
        for k, v in items:
            cache[k] = v
        cache.clear()
        assert len(cache) == 0


# ── FanoutCache ───────────────────────────────────────────────────────────────

@given(key=keys, value=values)
def test_fanout_set_get(key, value):
    with fresh_fanout() as cache:
        cache[key] = value
        assert cache[key] == value


@given(key=keys, value=values)
def test_fanout_delete(key, value):
    with fresh_fanout() as cache:
        cache[key] = value
        del cache[key]
        assert key not in cache


# ── Stateful: Cache behaves like a dict ───────────────────────────────────────

class CacheStateMachine(RuleBasedStateMachine):
    """Model-based test: cache must behave like a plain dict."""

    def __init__(self):
        super().__init__()
        self._tmpdir = tempfile.mkdtemp()
        self._cache = dc.Cache(self._tmpdir)
        self._model: dict = {}

    def teardown(self):
        self._cache.close()
        import shutil
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    stored = Bundle('stored')

    @rule(target=stored, key=keys, value=values)
    def put(self, key, value):
        self._cache[key] = value
        self._model[key] = value
        return key

    @rule(key=stored)
    def get(self, key):
        if key in self._model:
            assert self._cache[key] == self._model[key]

    @rule(key=stored)
    def delete(self, key):
        if key in self._model:
            del self._cache[key]
            del self._model[key]

    @invariant()
    def length_matches(self):
        assert len(self._cache) == len(self._model)


CacheTest = CacheStateMachine.TestCase
