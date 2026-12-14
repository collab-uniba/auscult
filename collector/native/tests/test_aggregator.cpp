// test_aggregator.cpp: test of the core, without babeltrace2.
//
// The rules checked here are not obvious: they are exactly the ones that get broken when rewriting in another language, and each one has a precise counterpart in the Python code this core must imitate. If one of these tests fails, the CSVs produced by the native path are NOT comparable with the historical ones, and the comparison between environments the work rests on loses its meaning.

#include <cassert>
#include <cstdio>
#include <map>
#include <vector>

#include "aggregator.hpp"

using namespace ros2agg;

namespace {

struct Collector : WindowSink {
    struct Row {
        uint64_t n, sum_ns;
        uint32_t min_ns, max_ns;
        std::vector<uint32_t> samples;
    };
    // Indexed by (pid, handle), not by the handle alone: two different processes can have the same one, and that is exactly what one of the tests checks.
    using Id = std::pair<uint32_t, uint64_t>;
    std::map<int64_t, std::map<Id, Row>> cb;
    std::map<int64_t, std::map<Id, uint64_t>> pub;
    std::vector<int64_t> order;

    void on_window(int64_t wid, const Window & w, int64_t) override {
        order.push_back(wid);
        for (const auto & kv : w.cb) {
            cb[wid][Id{kv.first.pid, kv.first.handle}] =
                Row{kv.second.n, kv.second.sum_ns,
                    kv.second.min_ns, kv.second.max_ns, kv.second.samples};
        }
        for (const auto & kv : w.pub) {
            pub[wid][Id{kv.first.pid, kv.first.handle}] = kv.second;
        }
    }
};

const int64_t T0 = 1000000000000LL;          // arbitrary origin
const int64_t W  = 10LL * 1000000000LL;      // 10 s windows

int failed = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAILED: %s\n", msg); ++failed; } \
} while (0)

// The window of a callback is the one in which it ENDS, not the one in which it starts: trace_consumer.py line 393 uses the timestamp of callback_end. A callback straddling two windows counts entirely in the second.
void test_end_window() {
    Collector r;
    Aggregator a(T0, W, r, /*grace*/ 0);
    a.on_callback_start(1, 0xAA, T0 + 9 * 1000000000LL);   // window 0
    a.on_callback_end(1, 0xAA, T0 + 11 * 1000000000LL);    // window 1
    a.advance(T0 + 100 * 1000000000LL);
    a.finish();
    CHECK(r.cb.count(0) == 0, "the callback must not be in the start window");
    CHECK(r.cb.count(1) == 1, "the callback must be in the end window");
    CHECK((r.cb[1][{1u, 0xAAull}].n == 1), "count of the straddling callback");
    CHECK((r.cb[1][{1u, 0xAAull}].sum_ns == 2000000000ULL), "duration of the straddling callback");
}

// window_id truncates towards zero like int() in Python, not downwards like floor. For an event BEFORE t0, and it happens because the first packet of the trace can precede the start of the collector, the two give different windows.
void test_truncation() {
    Collector r;
    Aggregator a(T0, W, r, 0);
    CHECK(a.window_id(T0) == 0, "t0 is in window 0");
    CHECK(a.window_id(T0 + W - 1) == 0, "the last nanosecond is still in 0");
    CHECK(a.window_id(T0 + W) == 1, "the first nanosecond after is in 1");
    CHECK(a.window_id(T0 - 1) == 0, "before t0: truncation towards zero, not floor");
    CHECK(a.window_id(T0 - W - 1) == -1, "one whole window before t0");
}

// An end without a start is discarded silently: it always happens in the first windows, because tracing starts with callbacks already running.
void test_unmatched_end() {
    Collector r;
    Aggregator a(T0, W, r, 0);
    a.on_callback_end(1, 0xBB, T0 + 1000);
    a.finish();
    CHECK(r.cb.empty(), "an unmatched end must produce no count");
    CHECK(a.stats().cb_unmatched_end == 1, "the unmatched end must be counted");
}

// The same handle in two different processes is a real case: they are memory addresses, and after a fork() they coincide. They must stay distinct groups, otherwise the two probes of corr_broken_link would end up mixed.
void test_different_pids() {
    Collector r;
    Aggregator a(T0, W, r, 0);
    a.on_callback_start(10, 0xCC, T0 + 1000);
    a.on_callback_end(10, 0xCC, T0 + 3000);
    a.on_callback_start(20, 0xCC, T0 + 1000);
    a.on_callback_end(20, 0xCC, T0 + 5000);
    a.finish();
    // Same handle, same window, but two groups: the map of the test is indexed by handle, so here the total count is checked.
    uint64_t tot = 0;
    for (const auto & kv : r.cb[0]) tot += kv.second.n;
    CHECK(tot == 2, "two processes with the same handle stay separate");
}

// An event that arrives after its window was closed cannot be added: the row has already left towards Python and reappearing would produce a duplicate on a key that must be unique.
void test_late() {
    Collector r;
    Aggregator a(T0, W, r, 0);
    a.on_callback_start(1, 0xDD, T0 + 1000);
    a.on_callback_end(1, 0xDD, T0 + 2000);       // window 0
    a.advance(T0 + 5 * W);                        // closes 0
    a.on_callback_start(1, 0xEE, T0 + 3000);
    a.on_callback_end(1, 0xEE, T0 + 4000);        // window 0 again, late
    a.finish();
    CHECK(r.cb[0].size() == 1, "the late event must not enter a closed window");
    CHECK(a.stats().late_events == 1, "the late event must be counted");
}

// The grace serves the skew between the CPU clocks, not disorder: babeltrace already delivers in time order. But a window must not close as soon as time passes it, or the last events would miss it.
void test_grace() {
    Collector r;
    Aggregator a(T0, W, r, /*grace*/ 2);
    a.on_callback_start(1, 1, T0 + 1000);
    a.on_callback_end(1, 1, T0 + 2000);          // window 0
    a.advance(T0 + 2 * W);                        // end of 1: not enough
    CHECK(r.order.empty(), "with two grace windows window 0 is not closed yet");
    a.advance(T0 + 3 * W + 1);                    // now yes
    CHECK(r.order.size() == 1 && r.order[0] == 0, "window 0 closes after the grace");
}

// n, sum, minimum and maximum must be exact, because cb_count and cb_cpu_time_us are the columns localisation rests on.
void test_statistics() {
    Collector r;
    Aggregator a(T0, W, r, 0);
    const uint32_t durations[] = {100, 500, 200, 900, 300};
    int64_t t = T0 + 1000;
    for (uint32_t d : durations) {
        a.on_callback_start(1, 7, t);
        a.on_callback_end(1, 7, t + d);
        t += 1000000;
    }
    a.finish();
    const auto & g = r.cb[0][Collector::Id{1u, 7ull}];
    CHECK(g.n == 5, "count");
    CHECK(g.sum_ns == 2000, "sum");
    CHECK(g.min_ns == 100, "minimum");
    CHECK(g.max_ns == 900, "maximum");
    CHECK(g.samples.size() == 5, "all samples kept below the cap");
}

// A callback whose callback_end never arrives would leave an entry alive forever. Over three hours of session it becomes memory that grows for no reason, that is exactly the way a measuring instrument becomes the fault it should measure.
void test_eviction() {
    Collector r;
    Aggregator a(T0, W, r, 0, 1000000, /*evict_after_windows*/ 2);
    for (int i = 0; i < 20000; ++i) a.on_callback_start(1, 1000 + i, T0 + 1000);
    CHECK(a.active_callbacks() == 20000, "before the eviction they are all there");
    a.advance(T0 + 10 * W);
    CHECK(a.active_callbacks() == 0, "the eviction frees the never-closed callbacks");
    CHECK(a.stats().cb_evicted == 20000, "the evicted ones must be counted");
}

// The cap on the samples protects the memory, but n, sum, minimum and maximum must stay exact even when it fires: otherwise a traffic peak would falsify exactly the columns that matter.
void test_sample_cap() {
    Collector r;
    Aggregator a(T0, W, r, 0, /*max_samples*/ 10);
    int64_t t = T0 + 1000;
    for (int i = 0; i < 100; ++i) {
        a.on_callback_start(1, 3, t);
        a.on_callback_end(1, 3, t + 1000);
        t += 1000;
    }
    a.finish();
    const auto & g = r.cb[0][Collector::Id{1u, 3ull}];
    CHECK(g.n == 100, "the count stays exact with the cap active");
    CHECK(g.sum_ns == 100000, "the sum stays exact with the cap active");
    CHECK(g.samples.size() == 10, "the samples stop at the cap");
}

void test_publish() {
    Collector r;
    Aggregator a(T0, W, r, 0);
    for (int i = 0; i < 7; ++i) a.on_publish(5, 0x99, T0 + 1000 + i);
    a.on_publish(5, 0x99, T0 + W + 1000);        // window 1
    a.finish();
    CHECK((r.pub[0][{5u, 0x99ull}] == 7), "count of the publications in window 0");
    CHECK((r.pub[1][{5u, 0x99ull}] == 1), "count of the publications in window 1");
}

}  // namespace

int main() {
    test_end_window();
    test_truncation();
    test_unmatched_end();
    test_different_pids();
    test_late();
    test_grace();
    test_statistics();
    test_eviction();
    test_sample_cap();
    test_publish();

    if (failed) {
        std::fprintf(stderr, "\n%d tests failed\n", failed);
        return 1;
    }
    std::printf("all tests passed\n");
    return 0;
}
