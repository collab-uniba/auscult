// main.cpp: ros2_trace_agg, the ROS 2 trace aggregator, in C++.
//
// ############################################################################
// # WHAT IT IS FOR                                                           #
// ############################################################################
// It reads an LTTng trace, live or from disk, and hands Python one row per window and per group instead of every single event.
//
// The number that justifies everything: a simulation container can emit about 227,000 events per second. The Python path digests a third of them, so the collector accumulates twenty seconds of lag every thirty, and since the LTTng ring is in --overwrite the lag becomes silent loss of events. Here the per-event work is a few tens of nanoseconds and Python receives a few hundred rows every ten seconds.
//
// ############################################################################
// # USAGE                                                                    #
// ############################################################################
//   ros2_trace_agg --ctf /path/ctf --t0-ns N --window-ns N
//   ros2_trace_agg --live net://localhost/host/HOST/SESSION --t0-ns N --window-ns N
//
// t0-ns and window-ns must be the same as SharedState in Python: if the two origins do not coincide, the windows of the trace and those of psutil do not overlap and every CSV row mixes two different instants.
//
// ############################################################################
// # WHAT IT DOES NOT DO                                                      #
// ############################################################################
// It does not resolve the node names. See the comment at the top of aggregator.hpp: the resolution stays in Python, in a single copy.

#include <babeltrace2/babeltrace.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <thread>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <csignal>
#include <filesystem>
#include <algorithm>
#include <system_error>
#include <vector>

#include "aggregator.hpp"
#include "emitter.hpp"

using namespace ros2agg;

namespace {

// Orderly stop. Without it, a SIGTERM kills the process and the last open windows are never delivered: in the CSV the last rows would come out with cb_count at zero and the psutil columns full, which cannot be told apart from a robot that stopped working.
volatile std::sig_atomic_t g_stop = 0;
extern "C" void handle_signal(int) { g_stop = 1; }

// ── Command-line configuration ──────────────────────────────────────────────
struct Opts {
    std::string ctf_dir;
    std::string live_url;
    int64_t t0_ns = 0;
    int64_t window_ns = 10LL * 1000000000LL;
    int64_t grace_windows = 2;
    size_t  max_samples = 1000000;
    double  stats_seconds = 30.0;
    // Clock calibration. "auto" chooses as Python does: live it compares with the wall time, from disk it compares with t0.
    std::string calibrate = "auto";
    int64_t offset_ns = 0;
    bool    offset_given = false;
};

// ── Event types of the hot path ─────────────────────────────────────────────
enum class Kind : uint8_t {
    Other = 0,       // metadata: forwarded as it is to Python
    CbStart,
    CbEnd,
    RclPublish,
    RclcppPublish,
    Ignored,         // tracepoint that Python would receive only to throw it away
};

struct EvInfo {
    Kind kind = Kind::Other;
    // Index of the member in the payload, resolved ONCE per event class. Looking it up by name at every event would mean a string comparison for 227,000 events per second, which is exactly the cost we are removing from Python.
    int64_t idx_handle = -1;
    std::string name;
    uint64_t name_fingerprint = 0;   // seed for the deduplication of the metadata
};

struct CtxInfo {
    int64_t idx_vpid = -1;
    int64_t idx_vtid = -1;
};

// ── State of the sink component ─────────────────────────────────────────────
struct SinkData {
    Aggregator * agg = nullptr;
    Emitter * emit = nullptr;
    bt_message_iterator * it = nullptr;

    std::unordered_map<const void *, EvInfo> ev_cache;
    std::unordered_map<const void *, CtxInfo> ctx_cache;

    // Deduplication of the metadata: fingerprints already forwarded.
    std::unordered_set<uint64_t> meta_seen;
    std::string fields;
    uint64_t meta_duplicates = 0;
    uint64_t meta_ignored = 0;

    // Check that time does not go back. If it happens, the muxer is not doing its job and the pairing of the callbacks is meaningless: it is the defect that made the first version of this file read a twentieth of the trace, and it must be shouted, not inferred.
    int64_t last_ts = INT64_MIN;
    uint64_t out_of_order = 0;

    bool calibrated = false;
    int64_t offset_ns = 0;
    const Opts * opts = nullptr;

    // Latch so as not to count the publications twice when tracetools emits both rcl_publish and rclcpp_publish. Identical to _rcl_publish_seen in trace_consumer.py.
    bool saw_rcl_publish = false;

    uint64_t events = 0;
    std::chrono::steady_clock::time_point t_start;
    std::chrono::steady_clock::time_point t_last_stats;
    uint64_t events_at_last_stats = 0;
};

// ── Field helpers ───────────────────────────────────────────────────────────

int64_t member_index(const bt_field_class * fc, const char * name) {
    if (!fc) return -1;
    if (bt_field_class_get_type(fc) != BT_FIELD_CLASS_TYPE_STRUCTURE) return -1;
    const uint64_t n = bt_field_class_structure_get_member_count(fc);
    for (uint64_t i = 0; i < n; ++i) {
        const bt_field_class_structure_member * m =
            bt_field_class_structure_borrow_member_by_index_const(fc, i);
        if (std::strcmp(bt_field_class_structure_member_get_name(m), name) == 0) {
            return static_cast<int64_t>(i);
        }
    }
    return -1;
}

uint64_t field_u64(const bt_field * f) {
    const bt_field_class_type t = bt_field_get_class_type(f);
    if (t & BT_FIELD_CLASS_TYPE_UNSIGNED_INTEGER) {
        return bt_field_integer_unsigned_get_value(f);
    }
    if (t & BT_FIELD_CLASS_TYPE_SIGNED_INTEGER) {
        const int64_t v = bt_field_integer_signed_get_value(f);
        return v < 0 ? 0 : static_cast<uint64_t>(v);
    }
    return 0;
}

// The payload of a metadata event, serialised generically. This program knows nothing about the ROS fields: it just copies them. This way a different version of tracetools that adds or removes a field does not require recompiling anything, and Python decides what to do with it.
void dump_payload(std::string & out, const bt_field * payload) {
    out.clear();
    if (!payload) return;
    if (bt_field_get_class_type(payload) != BT_FIELD_CLASS_TYPE_STRUCTURE) return;
    const bt_field_class * fc = bt_field_borrow_class_const(payload);
    const uint64_t n = bt_field_class_structure_get_member_count(fc);
    bool first = true;
    for (uint64_t i = 0; i < n; ++i) {
        const bt_field_class_structure_member * m =
            bt_field_class_structure_borrow_member_by_index_const(fc, i);
        const char * key = bt_field_class_structure_member_get_name(m);
        const bt_field * f =
            bt_field_structure_borrow_member_field_by_index_const(payload, i);
        const bt_field_class_type t = bt_field_get_class_type(f);
        std::string value;
        if (t & BT_FIELD_CLASS_TYPE_STRING) {
            value += '"';
            json_escape(value, bt_field_string_get_value(f));
            value += '"';
        } else if (t & BT_FIELD_CLASS_TYPE_UNSIGNED_INTEGER) {
            json_u64(value, bt_field_integer_unsigned_get_value(f));
        } else if (t & BT_FIELD_CLASS_TYPE_SIGNED_INTEGER) {
            json_i64(value, bt_field_integer_signed_get_value(f));
        } else {
            // The other types (arrays, variants) do not appear in the ROS 2 tracepoints and serve none of the resolution maps: they are skipped instead of inventing a representation.
            continue;
        }
        if (!first) out += ',';
        first = false;
        out += '"';
        json_escape(out, key);
        out += "\":";
        out += value;
    }
}

// 64-bit fingerprint of a string. It serves the deduplication of the metadata.
uint64_t fingerprint(const std::string & s, uint64_t seed) {
    uint64_t h = seed ^ 0xcbf29ce484222325ULL;
    for (unsigned char c : s) {
        h ^= c;
        h *= 0x100000001b3ULL;
    }
    return h;
}

const EvInfo & classify(SinkData * sd, const bt_event_class * ec) {
    auto it = sd->ev_cache.find(ec);
    if (it != sd->ev_cache.end()) return it->second;

    EvInfo info;
    info.name = bt_event_class_get_name(ec) ? bt_event_class_get_name(ec) : "";
    const bt_field_class * pfc = bt_event_class_borrow_payload_field_class_const(ec);

    if (info.name == "ros2:callback_start") {
        info.kind = Kind::CbStart;
        info.idx_handle = member_index(pfc, "callback");
    } else if (info.name == "ros2:callback_end") {
        info.kind = Kind::CbEnd;
        info.idx_handle = member_index(pfc, "callback");
    } else if (info.name == "ros2:rcl_publish") {
        info.kind = Kind::RclPublish;
        info.idx_handle = member_index(pfc, "publisher_handle");
    } else if (info.name == "ros2:rclcpp_publish") {
        info.kind = Kind::RclcppPublish;
        info.idx_handle = member_index(pfc, "publisher_handle");
    } else if (info.name == "ros2:rcl_timer_init") {
        // _handle_timer_init in trace_consumer.py does nothing: the chain is driven by rclcpp_timer_link_node. On a robot trace they are 475,375 records and 55 MB serialised, sent and parsed only to be thrown away.
        info.kind = Kind::Ignored;
    }
    // If the handle is not in the payload, the tracepoint is not the one we think: it is downgraded to metadata instead of silently counting zeros.
    if (info.kind != Kind::Other && info.kind != Kind::Ignored &&
        info.idx_handle < 0) {
        info.kind = Kind::Other;
    }
    info.name_fingerprint = fingerprint(info.name, 0);

    return sd->ev_cache.emplace(ec, std::move(info)).first->second;
}

const CtxInfo & ctx_indices(SinkData * sd, const bt_field * ctx) {
    const bt_field_class * fc = bt_field_borrow_class_const(ctx);
    auto it = sd->ctx_cache.find(fc);
    if (it != sd->ctx_cache.end()) return it->second;
    CtxInfo ci;
    ci.idx_vpid = member_index(fc, "vpid");
    ci.idx_vtid = member_index(fc, "vtid");
    return sd->ctx_cache.emplace(fc, ci).first->second;
}

// Same heuristic as trace_consumer.py: if the first timestamp is close to the wall time, babeltrace is already giving absolute timestamps and the offset is zero; otherwise they are monotonic and the difference is needed. From disk the wall time is the one of the ANALYSIS, not of the capture, so there the comparison must be made with t0 and the threshold is one year: postprocess.py does this, and getting it wrong shifts every event by about fifty years.
void calibrate(SinkData * sd, int64_t first_ts) {
    sd->calibrated = true;
    const Opts & o = *sd->opts;
    if (o.offset_given) { sd->offset_ns = o.offset_ns; return; }

    const bool live_mode = (o.calibrate == "live") ||
                           (o.calibrate == "auto" && !o.live_url.empty());
    if (live_mode) {
        const int64_t now = static_cast<int64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::system_clock::now().time_since_epoch()).count());
        sd->offset_ns = (std::llabs(first_ts - now) < 60LL * 1000000000LL)
                        ? 0 : (now - first_ts);
    } else {
        const int64_t year_ns = 365LL * 24 * 3600 * 1000000000LL;
        sd->offset_ns = (std::llabs(first_ts - o.t0_ns) < year_ns)
                        ? 0 : (o.t0_ns - first_ts);
    }
    std::fprintf(stderr, "[agg] clock calibration: offset=%lld ns\n",
                 static_cast<long long>(sd->offset_ns));
}

// ── Methods of the sink component ───────────────────────────────────────────

bt_component_class_initialize_method_status sink_init(
        bt_self_component_sink * self,
        bt_self_component_sink_configuration *,
        const bt_value *, void * init_data) {
    if (bt_self_component_sink_add_input_port(self, "in", nullptr, nullptr) !=
        BT_SELF_COMPONENT_ADD_PORT_STATUS_OK) {
        return BT_COMPONENT_CLASS_INITIALIZE_METHOD_STATUS_ERROR;
    }
    bt_self_component_set_data(
        bt_self_component_sink_as_self_component(self), init_data);
    return BT_COMPONENT_CLASS_INITIALIZE_METHOD_STATUS_OK;
}

bt_component_class_sink_graph_is_configured_method_status sink_configured(
        bt_self_component_sink * self) {
    SinkData * sd = static_cast<SinkData *>(bt_self_component_get_data(
        bt_self_component_sink_as_self_component(self)));
    bt_self_component_port_input * port =
        bt_self_component_sink_borrow_input_port_by_name(self, "in");
    if (bt_message_iterator_create_from_sink_component(self, port, &sd->it) !=
        BT_MESSAGE_ITERATOR_CREATE_FROM_SINK_COMPONENT_STATUS_OK) {
        return BT_COMPONENT_CLASS_SINK_GRAPH_IS_CONFIGURED_METHOD_STATUS_ERROR;
    }
    sd->t_start = std::chrono::steady_clock::now();
    sd->t_last_stats = sd->t_start;
    return BT_COMPONENT_CLASS_SINK_GRAPH_IS_CONFIGURED_METHOD_STATUS_OK;
}

void process_event(SinkData * sd, const bt_message * msg) {
    const bt_event * ev = bt_message_event_borrow_event_const(msg);
    const bt_clock_snapshot * cs =
        bt_message_event_borrow_default_clock_snapshot_const(msg);
    int64_t ts_raw = 0;
    if (bt_clock_snapshot_get_ns_from_origin(cs, &ts_raw) !=
        BT_CLOCK_SNAPSHOT_GET_NS_FROM_ORIGIN_STATUS_OK) {
        return;
    }
    if (!sd->calibrated) calibrate(sd, ts_raw);
    const int64_t ts = ts_raw + sd->offset_ns;

    // Time must not go back. If it does, the muxer is not merging the streams and the start/end pairing measures the distance between events of different CPUs, that is meaningless numbers that look plausible.
    if (ts < sd->last_ts) ++sd->out_of_order;
    sd->last_ts = ts;

    // vpid and vtid are in the common context, not in the payload: LTTng adds them with add-context. Without them every event would arrive with pid 0 and the whole attribution would collapse onto a single node.
    uint32_t pid = 0, tid = 0;
    const bt_field * ctx = bt_event_borrow_common_context_field_const(ev);
    if (ctx && bt_field_get_class_type(ctx) == BT_FIELD_CLASS_TYPE_STRUCTURE) {
        const CtxInfo & ci = ctx_indices(sd, ctx);
        if (ci.idx_vpid >= 0) {
            pid = static_cast<uint32_t>(field_u64(
                bt_field_structure_borrow_member_field_by_index_const(
                    ctx, static_cast<uint64_t>(ci.idx_vpid))));
        }
        if (ci.idx_vtid >= 0) {
            tid = static_cast<uint32_t>(field_u64(
                bt_field_structure_borrow_member_field_by_index_const(
                    ctx, static_cast<uint64_t>(ci.idx_vtid))));
        }
    }

    const bt_event_class * ec = bt_event_borrow_class_const(ev);
    const EvInfo & info = classify(sd, ec);
    const bt_field * payload = bt_event_borrow_payload_field_const(ev);

    switch (info.kind) {
    case Kind::CbStart: {
        const uint64_t h = field_u64(
            bt_field_structure_borrow_member_field_by_index_const(
                payload, static_cast<uint64_t>(info.idx_handle)));
        sd->agg->on_callback_start(pid, h, ts);
        break;
    }
    case Kind::CbEnd: {
        const uint64_t h = field_u64(
            bt_field_structure_borrow_member_field_by_index_const(
                payload, static_cast<uint64_t>(info.idx_handle)));
        sd->agg->on_callback_end(pid, h, ts);
        break;
    }
    case Kind::RclPublish: {
        sd->saw_rcl_publish = true;
        const uint64_t h = field_u64(
            bt_field_structure_borrow_member_field_by_index_const(
                payload, static_cast<uint64_t>(info.idx_handle)));
        sd->agg->on_publish(pid, h, ts);
        break;
    }
    case Kind::RclcppPublish: {
        // Fallback: counted only if rcl_publish never arrives. Identical to the _rcl_publish_seen latch of trace_consumer.py, which exists so as not to count the same message twice when tracetools emits both tracepoints.
        if (!sd->saw_rcl_publish) {
            const uint64_t h = field_u64(
                bt_field_structure_borrow_member_field_by_index_const(
                    payload, static_cast<uint64_t>(info.idx_handle)));
            sd->agg->on_publish(pid, h, ts);
        }
        break;
    }
    case Kind::Ignored:
        // Tracepoint that Python would receive only to throw it away. It only advances the watermark.
        sd->agg->advance(ts);
        ++sd->meta_ignored;
        break;

    case Kind::Other:
        // Metadata: it advances the watermark and is forwarded whole.
        //
        // But only if we have not already sent an identical one. Measured on a robot trace: the timer chain emits about 1,500 records per second continuously, not in a burst at startup, and makes 65-71% of the bytes that cross the pipe. The distinct handles, however, are 16,131 out of 1,258,133 records: the rest are identical repetitions.
        //
        // The handlers in Python are idempotent assignments on dictionaries, so sending an identical record again changes no map. The deduplication is on the WHOLE payload, not on the key alone: if a timer were reused for a different node, the payload would change and the record would pass.
        sd->agg->advance(ts);
        dump_payload(sd->fields, payload);
        {
            const uint64_t h = fingerprint(sd->fields, info.name_fingerprint);
            if (sd->meta_seen.insert(h).second) {
                sd->emit->meta(info.name.c_str(), pid, tid, ts, sd->fields);
            } else {
                ++sd->meta_duplicates;
            }
            // Safety cap: if the distinct handles exploded, better start sending everything again than let the memory grow without end. It is declared, because from that moment the pipe fills up.
            if (sd->meta_seen.size() > 2000000) {
                std::fprintf(stderr, "[agg] two million distinct metadata records: "
                             "resetting the deduplication, the traffic towards "
                             "Python will be high again\n");
                sd->meta_seen.clear();
            }
        }
        break;
    }
}

bt_component_class_sink_consume_method_status sink_consume(
        bt_self_component_sink * self) {
    SinkData * sd = static_cast<SinkData *>(bt_self_component_get_data(
        bt_self_component_sink_as_self_component(self)));

    if (g_stop) {
        // Deliver what is there and close: the open windows are not thrown away.
        sd->agg->finish();
        std::fprintf(stderr, "[agg] signal received: windows delivered\n");
        return BT_COMPONENT_CLASS_SINK_CONSUME_METHOD_STATUS_END;
    }

    bt_message_array_const msgs;
    uint64_t count = 0;
    const bt_message_iterator_next_status st =
        bt_message_iterator_next(sd->it, &msgs, &count);

    switch (st) {
    case BT_MESSAGE_ITERATOR_NEXT_STATUS_OK:
        break;
    case BT_MESSAGE_ITERATOR_NEXT_STATUS_END:
        sd->agg->finish();
        return BT_COMPONENT_CLASS_SINK_CONSUME_METHOD_STATUS_END;
    case BT_MESSAGE_ITERATOR_NEXT_STATUS_AGAIN:
        return BT_COMPONENT_CLASS_SINK_CONSUME_METHOD_STATUS_AGAIN;
    default:
        return BT_COMPONENT_CLASS_SINK_CONSUME_METHOD_STATUS_ERROR;
    }

    for (uint64_t i = 0; i < count; ++i) {
        if (bt_message_get_type(msgs[i]) == BT_MESSAGE_TYPE_EVENT) {
            process_event(sd, msgs[i]);
            ++sd->events;
        }
        bt_message_put_ref(msgs[i]);
    }

    // Heartbeat: the pace and the lag must be declared, not inferred from the holes in the data. On this project three silent defects produced data that looked healthy and were useless.
    const auto now = std::chrono::steady_clock::now();
    const double since = std::chrono::duration<double>(now - sd->t_last_stats).count();
    if (since >= sd->opts->stats_seconds) {
        const double rate = (sd->events - sd->events_at_last_stats) / since;
        sd->emit->stats_line(sd->agg->stats(), sd->agg->open_windows(),
                             sd->agg->active_callbacks(), sd->events, rate);
        sd->t_last_stats = now;
        sd->events_at_last_stats = sd->events;
    }
    return BT_COMPONENT_CLASS_SINK_CONSUME_METHOD_STATUS_OK;
}

// The folders babeltrace can open are those that contain `metadata`. Equivalent of find_trace_dirs in postprocess.py: if the given folder already contains it, it is itself a trace, otherwise the search descends.
std::vector<std::string> find_trace_dirs(const std::string & root) {
    std::vector<std::string> out;
    std::error_code ec;
    if (std::filesystem::exists(std::filesystem::path(root) / "metadata", ec)) {
        out.push_back(root);
        return out;
    }
    for (auto it = std::filesystem::recursive_directory_iterator(
             root, std::filesystem::directory_options::skip_permission_denied, ec);
         it != std::filesystem::recursive_directory_iterator(); it.increment(ec)) {
        if (ec) break;
        if (it->is_regular_file(ec) && it->path().filename() == "metadata") {
            out.push_back(it->path().parent_path().string());
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

// ── Graph construction ──────────────────────────────────────────────────────
//
// The CTF source creates ONE PORT PER STREAM, that is one per CPU: a recorded simulation baseline has twenty. Connecting only one of them reads 1,003,348 events out of 17,494,869, and the program ends without saying anything: so every port is connected, and the program stops if one is not.
//
// Between source and sink there is therefore flt.utils.muxer, which besides collecting them all merges them IN TIME ORDER. The order is not a luxury: the aggregator closes a window when the watermark passes it, and with twenty unordered streams it would close windows that are still receiving events.

struct Wiring {
    bt_graph * graph = nullptr;
    const bt_component_filter * muxer = nullptr;
    uint64_t connected = 0;
};

// Connect an output port of the source to the first free port of the muxer. The muxer adds a new one every time the last one is connected, so there is always one available.
bool connect_to_muxer(Wiring * c, const bt_port_output * out) {
    const uint64_t n = bt_component_filter_get_input_port_count(c->muxer);
    for (uint64_t i = 0; i < n; ++i) {
        const bt_port_input * in =
            bt_component_filter_borrow_input_port_by_index_const(c->muxer, i);
        if (bt_port_is_connected(bt_port_input_as_port_const(in))) continue;
        if (bt_graph_connect_ports(c->graph, out, in, nullptr)
            != BT_GRAPH_CONNECT_PORTS_STATUS_OK) {
            return false;
        }
        ++c->connected;
        return true;
    }
    std::fprintf(stderr, "[agg] no free port on the muxer\n");
    return false;
}

// With lttng-live the streams appear while the session runs: the new ports must be connected when they are born, or those streams would never be read.
bt_graph_listener_func_status port_added(
        const bt_component_source *, const bt_port_output * port,
        void * user_data) {
    Wiring * c = static_cast<Wiring *>(user_data);
    if (bt_port_is_connected(bt_port_output_as_port_const(port))) {
        return BT_GRAPH_LISTENER_FUNC_STATUS_OK;
    }
    return connect_to_muxer(c, port)
        ? BT_GRAPH_LISTENER_FUNC_STATUS_OK
        : BT_GRAPH_LISTENER_FUNC_STATUS_ERROR;
}


bool build_and_run(const Opts & o, SinkData & sd) {
    const bt_plugin * ctf_plugin = nullptr;
    if (bt_plugin_find("ctf", BT_TRUE, BT_TRUE, BT_TRUE, BT_TRUE, BT_TRUE,
                       &ctf_plugin) != BT_PLUGIN_FIND_STATUS_OK) {
        std::fprintf(stderr, "[agg] ctf plugin not found\n");
        return false;
    }

    const char * src_name = o.live_url.empty() ? "fs" : "lttng-live";
    const bt_component_class_source * src_cls =
        bt_plugin_borrow_source_component_class_by_name_const(ctf_plugin, src_name);
    if (!src_cls) {
        std::fprintf(stderr, "[agg] source class ctf.%s not found\n", src_name);
        return false;
    }

    bt_value * params = bt_value_map_create();
    bt_value * inputs = bt_value_array_create();
    if (o.live_url.empty()) {
        // ctf.fs wants the folders that really contain a `metadata` file, not the root: under ctf/ there are ust/uid/1000/64-bit and who knows how many other levels, which change with the LTTng version. find_trace_dirs in postprocess.py does the same with a recursive glob, and the two ways must find the same folders or the two paths would analyse different traces.
        const std::vector<std::string> dirs = find_trace_dirs(o.ctf_dir);
        if (dirs.empty()) {
            std::fprintf(stderr, "[agg] no metadata file under %s: "
                                 "it is not a CTF trace\n", o.ctf_dir.c_str());
            return false;
        }
        for (const std::string & d : dirs) {
            bt_value_array_append_string_element(inputs, d.c_str());
        }
        std::fprintf(stderr, "[agg] %zu traces found under %s\n",
                     dirs.size(), o.ctf_dir.c_str());
    } else {
        bt_value_array_append_string_element(inputs, o.live_url.c_str());
    }
    bt_value_map_insert_entry(params, "inputs", inputs);
    if (!o.live_url.empty()) {
        // If the session disappears the graph ends instead of spinning idle: it is how the collector notices that LTTng has stopped.
        bt_value_map_insert_string_entry(params, "session-not-found-action", "end");
    }

    bt_component_class_sink * sink_cls =
        bt_component_class_sink_create("agg", sink_consume);
    bt_component_class_sink_set_initialize_method(sink_cls, sink_init);
    bt_component_class_sink_set_graph_is_configured_method(sink_cls, sink_configured);

    const bt_plugin * utils_plugin = nullptr;
    if (bt_plugin_find("utils", BT_TRUE, BT_TRUE, BT_TRUE, BT_TRUE, BT_TRUE,
                       &utils_plugin) != BT_PLUGIN_FIND_STATUS_OK) {
        std::fprintf(stderr, "[agg] utils plugin not found\n");
        return false;
    }
    const bt_component_class_filter * mux_cls =
        bt_plugin_borrow_filter_component_class_by_name_const(utils_plugin, "muxer");
    if (!mux_cls) {
        std::fprintf(stderr, "[agg] class flt.utils.muxer not found\n");
        return false;
    }

    bt_graph * graph = bt_graph_create(0);
    Wiring cab;
    cab.graph = graph;

    const bt_component_filter * mux_comp = nullptr;
    if (bt_graph_add_filter_component(graph, mux_cls, "mux", nullptr,
                                      BT_LOGGING_LEVEL_WARNING, &mux_comp)
        != BT_GRAPH_ADD_COMPONENT_STATUS_OK) {
        std::fprintf(stderr, "[agg] cannot add the muxer\n");
        return false;
    }
    cab.muxer = mux_comp;

    // The listener must be registered BEFORE adding the source: this way it covers both the ports born at once and those that appear later with lttng-live, and there is no moment in which a port can slip through.
    if (bt_graph_add_source_component_output_port_added_listener(
            graph, port_added, &cab, nullptr)
        != BT_GRAPH_ADD_LISTENER_STATUS_OK) {
        std::fprintf(stderr, "[agg] cannot register the listener\n");
        return false;
    }

    const bt_component_source * src_comp = nullptr;
    if (bt_graph_add_source_component(graph, src_cls, "src", params,
                                      BT_LOGGING_LEVEL_WARNING, &src_comp)
        != BT_GRAPH_ADD_COMPONENT_STATUS_OK) {
        std::fprintf(stderr, "[agg] cannot add the source\n");
        return false;
    }

    // Safety net: if the listener had not been called for some port already present, it is connected here. Better twice than never.
    const uint64_t n_out = bt_component_source_get_output_port_count(src_comp);
    for (uint64_t i = 0; i < n_out; ++i) {
        const bt_port_output * p =
            bt_component_source_borrow_output_port_by_index_const(src_comp, i);
        if (!bt_port_is_connected(bt_port_output_as_port_const(p))) {
            if (!connect_to_muxer(&cab, p)) return false;
        }
    }
    std::fprintf(stderr, "[agg] %llu streams connected to the muxer over %llu ports\n",
                 static_cast<unsigned long long>(cab.connected),
                 static_cast<unsigned long long>(n_out));
    if (cab.connected != n_out) {
        // Connecting only some of them and ending without an error is exactly how the first version of this file was born: it read a twentieth of the trace and printed a self-confident summary.
        std::fprintf(stderr, "[agg] connected %llu ports out of %llu: stopping "
                     "instead of reading a partial trace\n",
                     static_cast<unsigned long long>(cab.connected),
                     static_cast<unsigned long long>(n_out));
        return false;
    }
    if (cab.connected == 0) {
        std::fprintf(stderr, "[agg] no stream: the trace is empty or the "
                             "path is wrong\n");
        return false;
    }

    const bt_component_sink * sink_comp = nullptr;
    if (bt_graph_add_sink_component_with_initialize_method_data(
            graph, sink_cls, "agg", nullptr, &sd,
            BT_LOGGING_LEVEL_WARNING, &sink_comp)
        != BT_GRAPH_ADD_COMPONENT_STATUS_OK) {
        std::fprintf(stderr, "[agg] cannot add the sink\n");
        return false;
    }

    const bt_port_output * mux_out =
        bt_component_filter_borrow_output_port_by_name_const(mux_comp, "out");
    const bt_port_input * in_port =
        bt_component_sink_borrow_input_port_by_name_const(sink_comp, "in");
    if (!mux_out || !in_port ||
        bt_graph_connect_ports(graph, mux_out, in_port, nullptr)
        != BT_GRAPH_CONNECT_PORTS_STATUS_OK) {
        std::fprintf(stderr, "[agg] cannot connect muxer and sink\n");
        return false;
    }

    // bt_graph_run returns AGAIN when the source has no data at this instant. With a trace on disk it never happens; with lttng-live it happens all the time and is normal: it means the relay has nothing to deliver yet. Treating it as an error would make the aggregator exit one second after startup, with zero events and code 1, while the collector keeps writing CSVs with the callback columns empty; the tests on recorded traces would not show it.
    //
    // The pause is short also because it is the reaction time to a signal.
    bool ok = false;
    for (;;) {
        const bt_graph_run_status rs = bt_graph_run(graph);
        if (rs == BT_GRAPH_RUN_STATUS_OK) { ok = true; break; }
        if (rs == BT_GRAPH_RUN_STATUS_AGAIN) {
            if (g_stop) { ok = true; break; }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            continue;
        }
        std::fprintf(stderr, "[agg] bt_graph_run returned %d\n",
                     static_cast<int>(rs));
        break;
    }
    bt_value_put_ref(inputs);
    bt_value_put_ref(params);
    bt_graph_put_ref(graph);
    bt_component_class_sink_put_ref(sink_cls);
    bt_plugin_put_ref(ctf_plugin);
    // OK means the graph reached the end by itself: it is the sink that closes, returning END from the consume method. There is no BT_GRAPH_RUN_STATUS_END.
    return ok;
}

void usage(const char * argv0) {
    std::fprintf(stderr,
        "usage: %s (--ctf DIR | --live URL) --t0-ns N [options]\n"
        "  --window-ns N       window duration (default 10e9)\n"
        "  --grace-windows N   windows of wait before closing (default 2)\n"
        "  --max-samples N     cap on the durations kept per window (default 1e6)\n"
        "  --stats-seconds S   how often to emit the heartbeat (default 30)\n"
        "  --calibrate MODE    auto|live|t0|none (default auto)\n"
        "  --offset-ns N       explicit offset, skips the calibration\n",
        argv0);
}

}  // namespace

int main(int argc, char ** argv) {
    Opts o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](std::string & dst) { if (i + 1 < argc) dst = argv[++i]; };
        auto nexti = [&](int64_t & dst) { if (i + 1 < argc) dst = std::atoll(argv[++i]); };
        if (a == "--ctf") next(o.ctf_dir);
        else if (a == "--live") next(o.live_url);
        else if (a == "--t0-ns") nexti(o.t0_ns);
        else if (a == "--window-ns") nexti(o.window_ns);
        else if (a == "--grace-windows") nexti(o.grace_windows);
        else if (a == "--max-samples") { int64_t v = 0; nexti(v); o.max_samples = static_cast<size_t>(v); }
        else if (a == "--stats-seconds") { if (i + 1 < argc) o.stats_seconds = std::atof(argv[++i]); }
        else if (a == "--calibrate") next(o.calibrate);
        else if (a == "--offset-ns") { nexti(o.offset_ns); o.offset_given = true; }
        else if (a == "-h" || a == "--help") { usage(argv[0]); return 0; }
        else { std::fprintf(stderr, "unknown option: %s\n", a.c_str()); usage(argv[0]); return 2; }
    }
    if (o.ctf_dir.empty() == o.live_url.empty()) {
        std::fprintf(stderr, "exactly one of --ctf and --live is required\n");
        usage(argv[0]);
        return 2;
    }
    if (o.t0_ns == 0) {
        std::fprintf(stderr, "--t0-ns is mandatory: it must be the same as SharedState\n");
        return 2;
    }
    if (o.window_ns <= 0) {
        std::fprintf(stderr, "--window-ns must be positive\n");
        return 2;
    }

    std::signal(SIGTERM, handle_signal);
    std::signal(SIGINT, handle_signal);

    Emitter emitter(stdout);
    Aggregator agg(o.t0_ns, o.window_ns, emitter, o.grace_windows, o.max_samples);

    SinkData sd;
    sd.agg = &agg;
    sd.emit = &emitter;
    sd.opts = &o;

    emitter.header(o.t0_ns, o.window_ns, 0,
                   o.live_url.empty() ? o.ctf_dir.c_str() : o.live_url.c_str());

    const bool ok = build_and_run(o, sd);
    agg.finish();

    const AggregatorStats & s = agg.stats();
    std::fprintf(stderr,
        "[agg] end: events=%llu callback=%llu pub=%llu windows=%llu "
        "without_start=%llu evicted=%llu late=%llu blocked_ms=%llu "
        "meta_sent=%llu meta_duplicates=%llu meta_ignored=%llu "
        "out_of_order=%llu\n",
        static_cast<unsigned long long>(sd.events),
        static_cast<unsigned long long>(s.cb_ended),
        static_cast<unsigned long long>(s.publishes),
        static_cast<unsigned long long>(s.windows_closed),
        static_cast<unsigned long long>(s.cb_unmatched_end),
        static_cast<unsigned long long>(s.cb_evicted),
        static_cast<unsigned long long>(s.late_events),
        static_cast<unsigned long long>(emitter.blocked_us() / 1000),
        static_cast<unsigned long long>(emitter.meta_written()),
        static_cast<unsigned long long>(sd.meta_duplicates),
        static_cast<unsigned long long>(sd.meta_ignored),
        static_cast<unsigned long long>(sd.out_of_order));
    if (sd.out_of_order) {
        std::fprintf(stderr, "[agg] WARNING: %llu events out of time "
                     "order. The callback durations are NOT reliable.\n",
                     static_cast<unsigned long long>(sd.out_of_order));
    }

    // The reason token of the E record is part of the stdout protocol and stays unchanged.
    emitter.end(ok ? "ok" : "error");
    return ok ? 0 : 1;
}
