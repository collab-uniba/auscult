"""Tests for SeriesBuffer and ReferenceBuffer."""

from __future__ import annotations

import pytest

from ros2_anomaly.detectors.step.buffer import ReferenceBuffer, SeriesBuffer


class TestSeriesBuffer:
    def test_add_and_size(self):
        buf = SeriesBuffer(capacity=10)
        assert buf.size() == 0
        assert buf.is_empty()

        for i in range(5):
            buf.add(float(i), int(i * 1_000_000_000))
        assert buf.size() == 5
        assert not buf.is_empty()

    def test_values_preserve_insertion_order(self):
        buf = SeriesBuffer(capacity=10)
        for v in [3.0, 1.0, 4.0, 1.0, 5.0]:
            buf.add(v, 0)
        assert buf.values() == [3.0, 1.0, 4.0, 1.0, 5.0]

    def test_fifo_eviction_when_full(self):
        buf = SeriesBuffer(capacity=3)
        for v in [1.0, 2.0, 3.0, 4.0, 5.0]:
            buf.add(v, 0)
        assert buf.size() == 3
        assert buf.values() == [3.0, 4.0, 5.0]

    def test_span_seconds_is_zero_when_empty_or_single(self):
        buf = SeriesBuffer(capacity=5)
        assert buf.span_seconds() == 0.0
        buf.add(1.0, 100_000_000_000)
        assert buf.span_seconds() == 0.0

    def test_span_seconds_computes_delta(self):
        buf = SeriesBuffer(capacity=10)
        # 0 to 30 seconds.
        buf.add(1.0, 0)
        buf.add(2.0, 15_000_000_000)
        buf.add(3.0, 30_000_000_000)
        assert buf.span_seconds() == pytest.approx(30.0)

    def test_capacity_must_be_positive(self):
        with pytest.raises(ValueError):
            SeriesBuffer(capacity=0)
        with pytest.raises(ValueError):
            SeriesBuffer(capacity=-1)

    def test_iter_values_matches_values(self):
        buf = SeriesBuffer(capacity=10)
        for v in [1.0, 2.0, 3.0]:
            buf.add(v, 0)
        assert list(buf.iter_values()) == buf.values()

    def test_clear(self):
        buf = SeriesBuffer(capacity=10)
        for v in [1.0, 2.0, 3.0]:
            buf.add(v, 0)
        buf.clear()
        assert buf.is_empty()

    def test_oldest_and_newest_timestamps(self):
        buf = SeriesBuffer(capacity=10)
        assert buf.oldest_timestamp_ns() is None
        buf.add(1.0, 100)
        buf.add(2.0, 200)
        buf.add(3.0, 300)
        assert buf.oldest_timestamp_ns() == 100
        assert buf.newest_timestamp_ns() == 300


class TestReferenceBuffer:
    def test_lazy_series_creation(self):
        ref = ReferenceBuffer(capacity=5)
        assert ref.series_keys() == []
        ref.add("a::x", 1.0, 0)
        ref.add("b::y", 2.0, 0)
        assert set(ref.series_keys()) == {"a::x", "b::y"}

    def test_series_are_isolated(self):
        ref = ReferenceBuffer(capacity=5)
        for v in [1.0, 2.0, 3.0]:
            ref.add("a", v, 0)
        for v in [10.0, 20.0]:
            ref.add("b", v, 0)
        assert ref.get_values("a") == [1.0, 2.0, 3.0]
        assert ref.get_values("b") == [10.0, 20.0]
        assert ref.size("a") == 3
        assert ref.size("b") == 2

    def test_missing_series_returns_empty(self):
        ref = ReferenceBuffer(capacity=5)
        assert ref.get_values("nothing") == []
        assert ref.size("nothing") == 0
        assert ref.span_seconds("nothing") == 0.0

    def test_total_samples(self):
        ref = ReferenceBuffer(capacity=100)
        for v in range(10):
            ref.add("a", float(v), 0)
        for v in range(5):
            ref.add("b", float(v), 0)
        assert ref.total_samples() == 15

    def test_capacity_is_per_series(self):
        ref = ReferenceBuffer(capacity=3)
        for v in range(10):
            ref.add("a", float(v), 0)
        assert ref.size("a") == 3
        # "b" still empty despite "a" being full.
        ref.add("b", 100.0, 0)
        assert ref.size("b") == 1
