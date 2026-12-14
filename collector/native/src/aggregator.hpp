// aggregator.hpp: the aggregation core, without babeltrace2.
//
// ############################################################################
// # WHY IT EXISTS                                                            #
// ############################################################################
// The Python path decodes every event one by one: for each it creates a Python object, reads its fields across the C-Python boundary, takes a lock and updates some dictionaries. A simulation container can emit about 227,000 events per second and the collector digests a third of them, so it accumulates twenty seconds of lag every thirty. The LTTng channel is in --overwrite, so the lag does not stay just lag: when the ring fills up the events are thrown away, and the CSV shows counts lower than the truth without anything signalling it.
//
// This core does the per-event work in C++ and hands Python ONE ROW per window and per group instead of every event.
//
// ############################################################################
// # WHAT IT DOES, AND ABOVE ALL WHAT IT DOES NOT DO                          #
// ############################################################################
// It does only the hot path:
//   - pairs callback_start with callback_end by (pid, callback_handle)
//   - measures the duration and puts it in the bucket of the END window
//   - counts the publications by (pid, publisher_handle)
//
// It does NOT resolve the node names. That logic lives in Python (get_node_for_event, publisher_map, the timer and subscription chains, the ambiguous PIDs) and is full of subtleties paid for with discarded runs. Rewriting it here would mean keeping two copies aligned, and the first time they diverge they produce two different numbers without anybody noticing. Here the groups stay identified by the raw handles, and Python resolves them once per window instead of once per event: a few hundred resolutions every ten seconds instead of two million.
//
// ############################################################################
// # THE WINDOW OF A CALLBACK IS THE END ONE                                  #
// ############################################################################
// trace_consumer.py line 393 computes wid from the timestamp of callback_END, not of start. A callback that starts in window N and ends in N+1 counts entirely in N+1. It is not obvious and it is easy to get wrong when rewriting: here it is replicated as it is, because the goal is not to do better, it is to do IDENTICAL.

#pragma once

#include <cstdint>
#include <cstddef>
#include <map>
#include <unordered_map>
#include <vector>

namespace ros2agg {

// ── Group key ───────────────────────────────────────────────────────────────
// (pid, handle). The pid is needed because two different processes can have the same handle: they are memory addresses, and after a fork() or for two processes of the same binary they often coincide. Python resolves the node name from the handle alone, but keeps the pid as a fallback, so we pass both.
struct Key {
    uint32_t pid;
    uint64_t handle;
    bool operator==(const Key & o) const noexcept {
        return pid == o.pid && handle == o.handle;
    }
};

struct KeyHash {
    size_t operator()(const Key & k) const noexcept {
        // splitmix64 on the handle, then mixed with the pid. The handles are pointers aligned to 8 or 16 bytes: the low bits are almost always zero, and an identity hash would pile them all into the same bucket.
        uint64_t x = k.handle + 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        x = x ^ (x >> 31);
        return static_cast<size_t>(x ^ (static_cast<uint64_t>(k.pid) * 0x9E3779B1ULL));
    }
};

// ── A group of callbacks inside a window ────────────────────────────────────
// n, sum, min and max are EXACT and stay exact even if the samples are truncated so as not to blow the memory: this way cb_count and cb_cpu_time_us, which are the columns localisation rests on, never degrade. Only the standard deviation and the percentiles rely on the samples.
struct CbGroup {
    uint64_t n = 0;
    uint64_t sum_ns = 0;
    uint32_t min_ns = UINT32_MAX;
    uint32_t max_ns = 0;
    std::vector<uint32_t> samples;   // durations in nanoseconds
};

struct Window {
    std::unordered_map<Key, CbGroup, KeyHash> cb;
    std::unordered_map<Key, uint64_t, KeyHash> pub;
    uint64_t saturated = 0;   // durations above 4.29 s that hit the uint32 ceiling
    uint64_t dropped_samples = 0;   // samples not kept because of the memory cap
    int64_t ts_max = 0;
};

// Who receives the closed windows. Separated from the aggregator so the core can be tested without writing anything on stdout.
class WindowSink {
public:
    virtual ~WindowSink() = default;
    virtual void on_window(int64_t wid, const Window & w, int64_t watermark) = 0;
};

struct AggregatorStats {
    uint64_t cb_started = 0;
    uint64_t cb_ended = 0;
    uint64_t cb_unmatched_end = 0;   // end without start: normal at the start of the trace
    uint64_t cb_evicted = 0;         // start without end, thrown away by the sweeper
    uint64_t publishes = 0;
    uint64_t late_events = 0;        // arrived after their window was closed
    uint64_t windows_closed = 0;
    size_t   active_peak = 0;
};

class Aggregator {
public:
    // t0_ns and window_ns must be THE SAME as SharedState in Python, otherwise the windows of the trace and those of psutil do not overlap and every CSV row mixes two different instants.
    Aggregator(int64_t t0_ns, int64_t window_ns, WindowSink & sink,
               int64_t grace_windows = 2,
               size_t max_samples_per_window = 1000000,
               int64_t evict_after_windows = 4)
        : t0_(t0_ns), window_ns_(window_ns), sink_(sink),
          grace_ns_(grace_windows * window_ns),
          max_samples_(max_samples_per_window),
          evict_ns_(evict_after_windows * window_ns) {
        active_.reserve(4096);
    }

    // Identical to SharedState.window_id: floating point division and truncation towards zero. It is not a floor: for an event BEFORE t0 (it happens, the first packet of the trace can precede the start of the collector) int() in Python gives 0 where floor would give -1. Replicated as it is.
    int64_t window_id(int64_t ts_ns) const noexcept {
        return static_cast<int64_t>(
            static_cast<double>(ts_ns - t0_) / static_cast<double>(window_ns_));
    }

    void on_callback_start(uint32_t pid, uint64_t cbh, int64_t ts_ns) {
        advance(ts_ns);
        active_[Key{pid, cbh}] = ts_ns;
        ++stats_.cb_started;
        if (active_.size() > stats_.active_peak) stats_.active_peak = active_.size();
    }

    void on_callback_end(uint32_t pid, uint64_t cbh, int64_t ts_ns) {
        advance(ts_ns);
        auto it = active_.find(Key{pid, cbh});
        if (it == active_.end()) {
            // No matching start. It always happens in the first windows, because tracing starts with callbacks already running. Python does the same: it discards silently.
            ++stats_.cb_unmatched_end;
            return;
        }
        const int64_t dur = ts_ns - it->second;
        active_.erase(it);
        ++stats_.cb_ended;

        Window * w = window_for(ts_ns);
        if (!w) { ++stats_.late_events; return; }

        uint32_t dur_ns;
        if (dur < 0) {
            dur_ns = 0;   // clocks not monotonic across CPUs: better zero than a huge number
        } else if (dur > static_cast<int64_t>(UINT32_MAX)) {
            dur_ns = UINT32_MAX;
            ++w->saturated;
        } else {
            dur_ns = static_cast<uint32_t>(dur);
        }

        CbGroup & g = w->cb[Key{pid, cbh}];
        ++g.n;
        g.sum_ns += dur_ns;
        if (dur_ns < g.min_ns) g.min_ns = dur_ns;
        if (dur_ns > g.max_ns) g.max_ns = dur_ns;
        if (samples_in_window_ < max_samples_) {
            g.samples.push_back(dur_ns);
            ++samples_in_window_;
        } else {
            ++w->dropped_samples;
        }
    }

    void on_publish(uint32_t pid, uint64_t pubh, int64_t ts_ns) {
        advance(ts_ns);
        Window * w = window_for(ts_ns);
        if (!w) { ++stats_.late_events; return; }
        ++w->pub[Key{pid, pubh}];
        ++stats_.publishes;
    }

    // To be called also on the events we do not count (the *_init ones), so the watermark advances even in a stretch of trace made only of metadata and the windows do not stay open for nothing.
    void advance(int64_t ts_ns) {
        if (ts_ns > watermark_) watermark_ = ts_ns;
        // Close everything below the watermark minus the grace. babeltrace2 delivers the messages in time order across all the streams, so two grace windows are plenty; they cover the skew between the CPU clocks, not disorder.
        while (!open_.empty()) {
            auto it = open_.begin();
            const int64_t w_end = t0_ + (it->first + 1) * window_ns_;
            if (watermark_ < w_end + grace_ns_) break;
            close_front();
        }
        maybe_evict(ts_ns);
    }

    // Close everything: at the end of the trace, or when the caller stops.
    void finish() {
        while (!open_.empty()) close_front();
    }

    const AggregatorStats & stats() const noexcept { return stats_; }
    size_t open_windows() const noexcept { return open_.size(); }
    size_t active_callbacks() const noexcept { return active_.size(); }
    int64_t watermark() const noexcept { return watermark_; }

private:
    Window * window_for(int64_t ts_ns) {
        const int64_t wid = window_id(ts_ns);
        if (wid <= highest_closed_) return nullptr;   // window already delivered
        Window & w = open_[wid];
        if (ts_ns > w.ts_max) w.ts_max = ts_ns;
        return &w;
    }

    void close_front() {
        auto it = open_.begin();
        // The count of the samples is global over the open windows, so it must be decreased when one leaves, otherwise after a while the cap fires forever and we no longer keep any sample.
        for (const auto & kv : it->second.cb) samples_in_window_ -= kv.second.samples.size();
        sink_.on_window(it->first, it->second, watermark_);
        highest_closed_ = it->first;
        ++stats_.windows_closed;
        open_.erase(it);
    }

    // A callback whose callback_end never arrives leaves an entry in active_ forever. On a three-hour session it becomes memory that grows for no reason, and that is exactly how a measuring instrument becomes the fault it should measure. The sweeper runs only when the map is big, so in the normal case it costs nothing.
    void maybe_evict(int64_t now_ns) {
        if (active_.size() < 8192) return;
        // The comparison must be made only if a sweep has already run: at the first call last_evict_ns_ is INT64_MIN and the subtraction overflows, the result comes out negative and the sweeper NEVER runs. The test test_eviction caught it: 20000 never-closed callbacks stayed alive.
        if (swept_once_ && now_ns - last_evict_ns_ < window_ns_) return;
        swept_once_ = true;
        last_evict_ns_ = now_ns;
        const int64_t threshold = now_ns - evict_ns_;
        for (auto it = active_.begin(); it != active_.end();) {
            if (it->second < threshold) { it = active_.erase(it); ++stats_.cb_evicted; }
            else ++it;
        }
    }

    int64_t t0_;
    int64_t window_ns_;
    WindowSink & sink_;
    int64_t grace_ns_;
    size_t  max_samples_;
    int64_t evict_ns_;

    std::unordered_map<Key, int64_t, KeyHash> active_;
    std::map<int64_t, Window> open_;      // ordered: closing always starts from the oldest
    int64_t watermark_ = INT64_MIN;
    int64_t highest_closed_ = INT64_MIN;
    int64_t last_evict_ns_ = INT64_MIN;
    bool    swept_once_ = false;
    size_t  samples_in_window_ = 0;
    AggregatorStats stats_;
};

}  // namespace ros2agg
