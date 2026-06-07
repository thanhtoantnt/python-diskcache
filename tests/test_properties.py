"""Property-based tests for diskcache serialization (Disk and JSONDisk)."""
import shutil
import sqlite3
import tempfile
from contextlib import contextmanager

import pytest
from hypothesis import HealthCheck, given, settings, example
from hypothesis import strategies as st

import diskcache as dc
from diskcache.core import Disk, JSONDisk, MODE_BINARY, MODE_TEXT

pytestmark = pytest.mark.filterwarnings("ignore", category=dc.EmptyDirWarning)

# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

raw_keys = st.one_of(
    st.binary(),
    st.text(),
    st.integers(min_value=-9223372036854775808, max_value=9223372036854775807),
    st.floats(allow_nan=False),
)

complex_keys = st.one_of(
    st.tuples(st.integers(), st.text()),
    st.lists(st.integers(), max_size=10),
    st.frozensets(st.integers(), max_size=10),
)

all_keys = st.one_of(raw_keys, complex_keys)

inline_values = st.one_of(
    st.integers(min_value=-9223372036854775808, max_value=9223372036854775807),
    st.floats(allow_nan=False),
    st.binary(),
    st.tuples(st.integers(), st.text()),
    st.lists(st.integers(), max_size=10),
)

json_values = st.recursive(
    st.one_of(st.none(), st.booleans(), st.integers(), st.floats(allow_nan=False), st.text()),
    lambda children: st.one_of(
        st.lists(children, max_size=5),
        st.dictionaries(st.text(), children, max_size=5),
    ),
    max_leaves=20,
)

_suppress = [HealthCheck.function_scoped_fixture]


@contextmanager
def tmp_disk(**kwargs):
    d = tempfile.mkdtemp()
    try:
        yield Disk(d, **kwargs)
    finally:
        shutil.rmtree(d, ignore_errors=True)


@contextmanager
def tmp_json_disk(**kwargs):
    d = tempfile.mkdtemp()
    try:
        yield JSONDisk(d, **kwargs)
    finally:
        shutil.rmtree(d, ignore_errors=True)


# ---------------------------------------------------------------------------
# Disk.put / Disk.get roundtrip
# ---------------------------------------------------------------------------

@given(raw_keys)
@example(b"")
@example("")
@example(0)
@example(0.0)
@settings(suppress_health_check=_suppress)
def test_disk_raw_key_roundtrip(key):
    """put then get returns the original raw key."""
    with tmp_disk(min_file_size=0) as disk:
        db_key, raw = disk.put(key)
        assert raw is True
        result = disk.get(db_key, raw)
        assert result == key
        assert type(result) == type(key)


@given(complex_keys)
@example(())
@example([])
@settings(suppress_health_check=_suppress)
def test_disk_complex_key_roundtrip(key):
    """Pickled keys round-trip through put/get."""
    with tmp_disk(min_file_size=0) as disk:
        db_key, raw = disk.put(key)
        assert raw is False
        assert isinstance(db_key, sqlite3.Binary)
        assert disk.get(db_key, raw) == key


@given(all_keys)
@settings(suppress_health_check=_suppress)
def test_disk_put_raw_flag_consistent(key):
    """raw is True iff key is a native SQLite type."""
    with tmp_disk(min_file_size=0) as disk:
        _, raw = disk.put(key)
        assert raw == (type(key) in (bytes, str, int, float))


# ---------------------------------------------------------------------------
# Disk.store / Disk.fetch roundtrip
# ---------------------------------------------------------------------------

@given(inline_values)
@example(b"")
@example(0)
@example(0.0)
@example([])
@settings(suppress_health_check=_suppress)
def test_disk_inline_value_roundtrip(value):
    """store then fetch returns original value (inline storage)."""
    with tmp_disk(min_file_size=0) as disk:
        size, mode, filename, db_value = disk.store(value, read=False)
        assert disk.fetch(mode, filename, db_value, read=False) == value


@given(st.text())
@example("")
@settings(suppress_health_check=_suppress)
def test_disk_text_value_roundtrip(value):
    """String values stored as MODE_TEXT files round-trip correctly."""
    with tmp_disk(min_file_size=0) as disk:
        size, mode, filename, db_value = disk.store(value, read=False)
        assert mode == MODE_TEXT
        assert disk.fetch(mode, filename, db_value, read=False) == value


@given(st.binary(min_size=1))
@settings(suppress_health_check=_suppress)
def test_disk_bytes_file_roundtrip(value):
    """Bytes above min_file_size stored as MODE_BINARY files round-trip correctly."""
    with tmp_disk(min_file_size=1) as disk:
        size, mode, filename, db_value = disk.store(value, read=False)
        assert mode == MODE_BINARY
        assert disk.fetch(mode, filename, db_value, read=False) == value


# ---------------------------------------------------------------------------
# Disk.hash determinism
# ---------------------------------------------------------------------------

@given(all_keys)
@settings(suppress_health_check=_suppress)
def test_disk_hash_deterministic(key):
    """hash(key) is deterministic."""
    with tmp_disk(min_file_size=0) as disk:
        assert disk.hash(key) == disk.hash(key)


@given(all_keys)
@settings(suppress_health_check=_suppress)
def test_disk_hash_uint32(key):
    """hash result fits in a 32-bit unsigned integer."""
    with tmp_disk(min_file_size=0) as disk:
        assert 0 <= disk.hash(key) <= 0xFFFFFFFF


# ---------------------------------------------------------------------------
# JSONDisk roundtrip
# ---------------------------------------------------------------------------

@given(json_values)
@example(None)
@example("")
@example([])
@example({})
@settings(suppress_health_check=_suppress)
def test_jsondisk_key_roundtrip(key):
    """JSONDisk put/get round-trips any JSON-serializable key."""
    with tmp_json_disk(min_file_size=0) as disk:
        db_key, raw = disk.put(key)
        assert disk.get(db_key, raw) == key


@given(json_values)
@example(None)
@example(0)
@example([1, 2, 3])
@settings(suppress_health_check=_suppress)
def test_jsondisk_value_roundtrip(value):
    """JSONDisk store/fetch round-trips any JSON-serializable value."""
    with tmp_json_disk(min_file_size=0) as disk:
        size, mode, filename, db_value = disk.store(value, read=False)
        assert disk.fetch(mode, filename, db_value, read=False) == value


# ---------------------------------------------------------------------------
# Cache.set / Cache.get roundtrip (end-to-end)
# ---------------------------------------------------------------------------

@pytest.fixture
def cache(tmp_path):
    with dc.Cache(str(tmp_path)) as c:
        yield c


@given(all_keys, inline_values)
@settings(max_examples=100, suppress_health_check=_suppress)
def test_cache_set_get_roundtrip(cache, key, value):
    """Cache.set followed by Cache.get returns the original value."""
    cache.set(key, value)
    assert cache.get(key) == value


@given(all_keys, inline_values)
@settings(max_examples=50, suppress_health_check=_suppress)
def test_cache_delete_miss(cache, key, value):
    """After delete, get returns the default."""
    cache.set(key, value)
    cache.delete(key)
    assert cache.get(key, default="MISS") == "MISS"


@given(all_keys, inline_values, inline_values)
@settings(max_examples=50, suppress_health_check=_suppress)
def test_cache_overwrite_returns_latest(cache, key, value1, value2):
    """Setting the same key twice returns the second value."""
    cache.set(key, value1)
    cache.set(key, value2)
    assert cache.get(key) == value2
