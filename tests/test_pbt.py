"""Property-based tests for diskcache using Hypothesis."""

import shutil
import tempfile
from contextlib import contextmanager

from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, rule, invariant, initialize

import diskcache as dc

# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

keys = st.one_of(st.integers(), st.text(), st.binary(), st.floats(allow_nan=False))
values = st.one_of(st.integers(), st.text(), st.binary(), st.floats(allow_nan=False), st.none())


@contextmanager
def tmp_cache(**kwargs):
    d = tempfile.mkdtemp()
    try:
        with dc.Cache(d, **kwargs) as c:
            yield c
    finally:
        shutil.rmtree(d, ignore_errors=True)


@contextmanager
def tmp_fanout(**kwargs):
    d = tempfile.mkdtemp()
    try:
        with dc.FanoutCache(d, **kwargs) as c:
            yield c
    finally:
        shutil.rmtree(d, ignore_errors=True)


# ---------------------------------------------------------------------------
# Cache – basic CRUD properties
# ---------------------------------------------------------------------------

@given(k=keys, v=values)
def test_set_then_get_returns_value(k, v):
    with tmp_cache() as c:
        c[k] = v
        assert c[k] == v


@given(k=keys, v=values)
def test_set_makes_key_present(k, v):
    with tmp_cache() as c:
        c[k] = v
        assert k in c


@given(k=keys, v=values)
def test_delete_removes_key(k, v):
    with tmp_cache() as c:
        c[k] = v
        del c[k]
        assert k not in c


@given(k=keys, v=values)
def test_get_missing_returns_default(k, v):
    with tmp_cache() as c:
        assert c.get(k, default=v) == v


@given(k=keys, v=values)
def test_pop_returns_value_and_removes(k, v):
    with tmp_cache() as c:
        c[k] = v
        assert c.pop(k) == v
        assert k not in c


@given(k=keys, v1=values, v2=values)
def test_overwrite_replaces_value(k, v1, v2):
    with tmp_cache() as c:
        c[k] = v1
        c[k] = v2
        assert c[k] == v2


@given(k=keys, v=values)
def test_add_only_when_absent(k, v):
    with tmp_cache() as c:
        assert c.add(k, v) is True
        assert c.add(k, v) is False


@given(k=keys, delta=st.integers(min_value=-100, max_value=100))
def test_incr_decr_inverse(k, delta):
    with tmp_cache() as c:
        c[k] = 0
        c.incr(k, delta)
        c.decr(k, delta)
        assert c[k] == 0


@given(items=st.lists(st.tuples(keys, values), min_size=1))
def test_len_matches_unique_keys(items):
    with tmp_cache() as c:
        for k, v in items:
            c[k] = v
        assert len(c) == len({k for k, _ in items})


@given(items=st.lists(st.tuples(keys, values), min_size=1))
def test_clear_empties_cache(items):
    with tmp_cache() as c:
        for k, v in items:
            c[k] = v
        c.clear()
        assert len(c) == 0


# ---------------------------------------------------------------------------
# Push / pull queue semantics
# ---------------------------------------------------------------------------

@given(vals=st.lists(values, min_size=1, max_size=20))
def test_push_pull_fifo(vals):
    with tmp_cache() as c:
        for v in vals:
            c.push(v, side='back')
        assert [c.pull()[1] for _ in vals] == vals


@given(vals=st.lists(values, min_size=1, max_size=20))
def test_push_pull_lifo(vals):
    with tmp_cache() as c:
        for v in vals:
            c.push(v, side='back')
        assert [c.pull(side='back')[1] for _ in vals] == list(reversed(vals))


# ---------------------------------------------------------------------------
# FanoutCache mirrors Cache contract
# ---------------------------------------------------------------------------

@given(k=keys, v=values)
def test_fanout_set_get_roundtrip(k, v):
    with tmp_fanout() as c:
        c[k] = v
        assert c[k] == v


@given(k=keys, v=values)
def test_fanout_delete_removes_key(k, v):
    with tmp_fanout() as c:
        c[k] = v
        del c[k]
        assert k not in c


# ---------------------------------------------------------------------------
# Stateful: model-based test comparing Cache to a plain dict
# ---------------------------------------------------------------------------

class CacheVsDict(RuleBasedStateMachine):
    """Verify Cache behaves like a dict for set/get/delete/len."""

    def __init__(self):
        super().__init__()
        self._dir = tempfile.mkdtemp()
        self.cache = dc.Cache(self._dir)
        self.model: dict = {}

    def teardown(self):
        self.cache.close()
        shutil.rmtree(self._dir, ignore_errors=True)

    @rule(k=keys, v=values)
    def set_item(self, k, v):
        self.cache[k] = v
        self.model[k] = v

    @rule(k=keys)
    def delete_if_present(self, k):
        if k in self.model:
            del self.cache[k]
            del self.model[k]

    @invariant()
    def lengths_match(self):
        assert len(self.cache) == len(self.model)

    @invariant()
    def all_keys_readable(self):
        for k, v in self.model.items():
            assert self.cache[k] == v


TestCacheVsDict = CacheVsDict.TestCase
