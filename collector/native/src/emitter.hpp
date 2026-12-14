// emitter.hpp: the protocol towards Python.
//
// ############################################################################
// # FORMAT                                                                   #
// ############################################################################
// Lines on stdout, a type letter, a space, a JSON object, a newline. The only record that carries raw bytes with it is the window one: after its newline follow exactly "nb" bytes, which are the durations in nanoseconds as little endian uint32, in the order of the groups of the "cb" array. Python reads the line, then reads exactly nb bytes and passes them to numpy.frombuffer without copying them.
//
//   H {"v":1,"t0":..,"win_ns":..,"offset":..,"src":".."}   once, at startup
//   M {"n":"ros2:rcl_node_init","pid":..,"tid":..,"ts":..,"f":{..}}
//   W {"wid":..,"wm":..,"cb":[[pid,h,n,sum,min,max,ns],..],"pub":[[pid,h,c],..],"nb":..}
//   S {"ev":..,"cb":..,"pub":..,"open":..,"active":..,"late":..,"blocked_ms":..}
//   E {"reason":".."}
//
// Why JSON for the header and binary for the durations: the header has a few hundred entries per window and JSON makes it readable by eye when something does not add up, which on this project happened often enough to be worth the price. The durations instead are hundreds of thousands of numbers: in JSON they would be a megabyte of text to parse every ten seconds, and that is exactly the per-sample cost we are trying to remove.
//
// ############################################################################
// # BACKPRESSURE                                                             #
// ############################################################################
// If Python reads slowly, the pipe fills up and the write blocks. Blocking here means stopping consuming the trace, and with the LTTng ring in --overwrite it means losing events silently. So the time spent inside the write is measured and declared: if it grows, whoever reads the log sees it before finding out from the holes in the data.

#pragma once

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <chrono>

#include "aggregator.hpp"

namespace ros2agg {

inline void json_escape(std::string & out, const char * s) {
    for (const char * p = s; *p; ++p) {
        const unsigned char c = static_cast<unsigned char>(*p);
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[7];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out += static_cast<char>(c);
                }
        }
    }
}

inline void json_u64(std::string & out, uint64_t v) {
    char buf[24];
    int n = std::snprintf(buf, sizeof(buf), "%llu", static_cast<unsigned long long>(v));
    out.append(buf, n);
}

inline void json_i64(std::string & out, int64_t v) {
    char buf[24];
    int n = std::snprintf(buf, sizeof(buf), "%lld", static_cast<long long>(v));
    out.append(buf, n);
}

class Emitter : public WindowSink {
public:
    explicit Emitter(std::FILE * out) : out_(out) {
        // A big buffer reduces the system calls; we flush ourselves at the end of each record, so Python is never left with half a line.
        std::setvbuf(out_, nullptr, _IOFBF, 1 << 20);
        line_.reserve(1 << 16);
        blob_.reserve(1 << 20);
    }

    void header(int64_t t0, int64_t win_ns, int64_t offset, const char * src) {
        line_.clear();
        line_ += "H {\"v\":1,\"t0\":";      json_i64(line_, t0);
        line_ += ",\"win_ns\":";            json_i64(line_, win_ns);
        line_ += ",\"offset\":";            json_i64(line_, offset);
        line_ += ",\"src\":\"";             json_escape(line_, src);
        line_ += "\"}\n";
        write_line();
    }

    // A metadata event, forwarded as it is. They are rare (a few thousand at startup, then almost zero), so here readability is worth more than speed: the payload is serialised generically, without this program knowing anything about the ROS fields. This way a different version of tracetools that adds or removes a field does not require recompiling anything: Python decides what to do with it.
    // The fields arrive already serialised, without the outer braces. They are built beforehand so their fingerprint can be computed and duplicates skipped: see the comment on deduplication in main.cpp.
    void meta(const char * name, uint32_t pid, uint32_t tid, int64_t ts,
              const std::string & fields) {
        line_.clear();
        line_ += "M {\"n\":\"";  json_escape(line_, name);
        line_ += "\",\"pid\":";  json_u64(line_, pid);
        line_ += ",\"tid\":";    json_u64(line_, tid);
        line_ += ",\"ts\":";     json_i64(line_, ts);
        line_ += ",\"f\":{";
        line_ += fields;
        line_ += "}}\n";
        write_line();
        ++meta_written_;
    }

    uint64_t meta_written() const noexcept { return meta_written_; }

    void on_window(int64_t wid, const Window & w, int64_t watermark) override {
        line_.clear();
        blob_.clear();

        line_ += "W {\"wid\":";  json_i64(line_, wid);
        line_ += ",\"wm\":";     json_i64(line_, watermark);
        line_ += ",\"ts_max\":"; json_i64(line_, w.ts_max);
        line_ += ",\"cb\":[";
        bool first = true;
        for (const auto & kv : w.cb) {
            if (!first) line_ += ',';
            first = false;
            const CbGroup & g = kv.second;
            // [pid, handle, n, sum_ns, min_ns, max_ns, n_samples]
            line_ += '[';  json_u64(line_, kv.first.pid);
            line_ += ',';  json_u64(line_, kv.first.handle);
            line_ += ',';  json_u64(line_, g.n);
            line_ += ',';  json_u64(line_, g.sum_ns);
            line_ += ',';  json_u64(line_, g.n ? g.min_ns : 0);
            line_ += ',';  json_u64(line_, g.max_ns);
            line_ += ',';  json_u64(line_, g.samples.size());
            line_ += ']';
            const size_t bytes = g.samples.size() * sizeof(uint32_t);
            if (bytes) {
                const size_t at = blob_.size();
                blob_.resize(at + bytes);
                std::memcpy(blob_.data() + at, g.samples.data(), bytes);
            }
        }
        line_ += "],\"pub\":[";
        first = true;
        for (const auto & kv : w.pub) {
            if (!first) line_ += ',';
            first = false;
            line_ += '[';  json_u64(line_, kv.first.pid);
            line_ += ',';  json_u64(line_, kv.first.handle);
            line_ += ',';  json_u64(line_, kv.second);
            line_ += ']';
        }
        line_ += "],\"sat\":";   json_u64(line_, w.saturated);
        line_ += ",\"drop\":";   json_u64(line_, w.dropped_samples);
        line_ += ",\"nb\":";     json_u64(line_, blob_.size());
        line_ += "}\n";

        const auto t0 = std::chrono::steady_clock::now();
        std::fwrite(line_.data(), 1, line_.size(), out_);
        if (!blob_.empty()) std::fwrite(blob_.data(), 1, blob_.size(), out_);
        std::fflush(out_);
        const auto t1 = std::chrono::steady_clock::now();
        blocked_us_ += std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
        ++windows_written_;
        bytes_written_ += line_.size() + blob_.size();
    }

    void stats_line(const AggregatorStats & s, size_t open, size_t active,
                    uint64_t events, double ev_per_s) {
        line_.clear();
        line_ += "S {\"ev\":";        json_u64(line_, events);
        line_ += ",\"ev_s\":";        json_i64(line_, static_cast<int64_t>(ev_per_s));
        line_ += ",\"cb\":";          json_u64(line_, s.cb_ended);
        line_ += ",\"cb_unmatched\":";json_u64(line_, s.cb_unmatched_end);
        line_ += ",\"cb_evicted\":";  json_u64(line_, s.cb_evicted);
        line_ += ",\"pub\":";         json_u64(line_, s.publishes);
        line_ += ",\"late\":";        json_u64(line_, s.late_events);
        line_ += ",\"open\":";        json_u64(line_, open);
        line_ += ",\"active\":";      json_u64(line_, active);
        line_ += ",\"active_peak\":"; json_u64(line_, s.active_peak);
        line_ += ",\"blocked_ms\":";  json_u64(line_, blocked_us_ / 1000);
        line_ += ",\"out_mb\":";      json_i64(line_, static_cast<int64_t>(bytes_written_ >> 20));
        line_ += "}\n";
        write_line();
    }

    void end(const char * reason) {
        line_.clear();
        line_ += "E {\"reason\":\""; json_escape(line_, reason);
        line_ += "\"}\n";
        write_line();
    }

    uint64_t blocked_us() const noexcept { return blocked_us_; }

private:
    void write_line() {
        std::fwrite(line_.data(), 1, line_.size(), out_);
        std::fflush(out_);
        bytes_written_ += line_.size();
    }

    std::FILE * out_;
    std::string line_;
    std::vector<uint8_t> blob_;
    uint64_t meta_written_ = 0;
    uint64_t blocked_us_ = 0;
    uint64_t windows_written_ = 0;
    uint64_t bytes_written_ = 0;
};

}  // namespace ros2agg
