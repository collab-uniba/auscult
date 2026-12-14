"""Unit tests for topic-based node attribution.

These tests exercise the resolution path added for multi-node
processes (typical case: ros2_control controllers running inside
gzserver). When several ROS 2 nodes share a PID, pid_node_map alone
cannot disambiguate them. The collector therefore inspects the topic
name carried by publishers / subscriptions and derives the owning
controller from its '/<name>_controller' or '/<name>_broadcaster'
prefix.

Run with: PYTHONPATH=src python3 -m pytest tests/test_topic_attribution.py -v
"""

import pytest

from ros2_collector.config import DEFAULT_CONFIG
from ros2_collector.state import SharedState


class FakeEvent(dict):
    """Minimal stand-in for a bt2 event field view.

    bt2 events expose their payload via __getitem__; a plain dict
    subclass with the expected keys is enough for exercising the
    handlers in isolation.
    """


# ═══════════════════════════════════════════════════════════
# controller_from_topic
# ═══════════════════════════════════════════════════════════

class TestControllerFromTopic:
    def setup_method(self):
        self.state = SharedState(DEFAULT_CONFIG)

    @pytest.mark.parametrize("topic, expected", [
        ("/head_controller/controller_state",          "/head_controller"),
        ("/head_controller/joint_trajectory",          "/head_controller"),
        ("/torso_controller/controller_state",         "/torso_controller"),
        ("/arm_left_controller/controller_state",      "/arm_left_controller"),
        ("/arm_right_controller/controller_state",     "/arm_right_controller"),
        ("/gripper_left_controller/joint_trajectory",  "/gripper_left_controller"),
        ("/gripper_right_controller/joint_trajectory", "/gripper_right_controller"),
        ("/joint_state_broadcaster/transition_event",  "/joint_state_broadcaster"),
        # Nested action-server endpoints still resolve to the controller.
        ("/head_controller/follow_joint_trajectory/_action/status",
         "/head_controller"),
    ])
    def test_known_controller_prefixes(self, topic, expected):
        assert self.state.controller_from_topic(topic) == expected

    @pytest.mark.parametrize("topic", [
        "/tf",
        "/tf_static",
        "/clock",
        "/rosout",
        "/parameter_events",
        "/joint_states",              # shared topic, owned by no single controller
        "/diagnostics",
        "/scan",
    ])
    def test_unrelated_topics_return_none(self, topic):
        assert self.state.controller_from_topic(topic) is None

    def test_empty_topic_returns_none(self):
        assert self.state.controller_from_topic("") is None

    def test_non_absolute_topic_returns_none(self):
        # Topic names without a leading '/' are not valid ROS 2 fully
        # qualified names; reject them explicitly.
        assert self.state.controller_from_topic("head_controller/state") is None

    def test_root_only_returns_none(self):
        assert self.state.controller_from_topic("/") is None


# ═══════════════════════════════════════════════════════════
# register_node_for_pid
# ═══════════════════════════════════════════════════════════

class TestRegisterNodeForPid:
    def setup_method(self):
        self.state = SharedState(DEFAULT_CONFIG)

    def test_first_registration_records_mapping(self):
        self.state.register_node_for_pid(1234, "/gazebo")
        assert self.state.pid_node_map[1234] == "/gazebo"
        assert 1234 not in self.state.ambiguous_pids

    def test_second_distinct_node_marks_pid_ambiguous(self):
        self.state.register_node_for_pid(1234, "/gazebo")
        self.state.register_node_for_pid(1234, "/head_controller")
        # The first writer wins on pid_node_map, but the PID is now
        # flagged so that resolvers prefer the topic-based path.
        assert 1234 in self.state.ambiguous_pids
        assert self.state.pid_node_map[1234] == "/gazebo"

    def test_same_node_registered_twice_stays_unambiguous(self):
        self.state.register_node_for_pid(1234, "/gazebo")
        self.state.register_node_for_pid(1234, "/gazebo")
        assert 1234 not in self.state.ambiguous_pids

    def test_different_pids_are_independent(self):
        self.state.register_node_for_pid(1, "/node_a")
        self.state.register_node_for_pid(2, "/node_b")
        assert self.state.ambiguous_pids == set()

    def test_three_nodes_one_pid_still_ambiguous(self):
        self.state.register_node_for_pid(1234, "/gazebo")
        self.state.register_node_for_pid(1234, "/head_controller")
        self.state.register_node_for_pid(1234, "/torso_controller")
        assert 1234 in self.state.ambiguous_pids


# ═══════════════════════════════════════════════════════════
# get_node_for_event: topic-based resolution
# ═══════════════════════════════════════════════════════════

class TestGetNodeForEventTopic:
    def setup_method(self):
        self.state = SharedState(DEFAULT_CONFIG)

    def test_topic_hint_wins_over_ambiguous_pid(self):
        # Two nodes share PID 9000: /gazebo registered first, then
        # /head_controller. The PID is marked ambiguous, so a
        # controller topic hint must win over pid_node_map.
        self.state.register_node_for_pid(9000, "/gazebo")
        self.state.register_node_for_pid(9000, "/head_controller")

        resolved = self.state.get_node_for_event(
            pid=9000,
            topic_hint="/head_controller/controller_state",
        )
        assert resolved == "/head_controller"

    def test_topic_hint_also_wins_for_unambiguous_pid(self):
        # Even when the PID only hosts one node, a matching controller
        # topic takes precedence. This keeps attribution correct if
        # the second rcl_node_init is still pending when the first
        # publish fires.
        self.state.register_node_for_pid(9001, "/gazebo")
        resolved = self.state.get_node_for_event(
            pid=9001,
            topic_hint="/torso_controller/controller_state",
        )
        assert resolved == "/torso_controller"

    def test_non_controller_topic_falls_back_to_pid(self):
        self.state.register_node_for_pid(9002, "/gazebo")
        self.state.register_node_for_pid(9002, "/head_controller")
        # /clock doesn't match the controller pattern → fall back to
        # pid_node_map (even for ambiguous PIDs, to avoid dropping
        # the event entirely).
        resolved = self.state.get_node_for_event(
            pid=9002,
            topic_hint="/clock",
        )
        assert resolved == "/gazebo"

    def test_callback_handle_takes_priority_over_topic(self):
        # When both a handle and a topic are available, the
        # handle-based resolution wins because it is the most
        # specific. This preserves the existing timer/subscription
        # chain semantics.
        self.state.callback_node_map[42] = "/explicit_node"
        resolved = self.state.get_node_for_event(
            pid=9003,
            callback_handle=42,
            topic_hint="/head_controller/controller_state",
        )
        assert resolved == "/explicit_node"

    def test_callback_topic_map_used_when_no_explicit_hint(self):
        # Topic hint can also come from callback_topic_map, populated
        # via the subscription chain. Only consulted if the callback
        # is NOT already in callback_node_map.
        self.state.register_node_for_pid(9004, "/gazebo")
        self.state.register_node_for_pid(9004, "/arm_left_controller")
        self.state.callback_topic_map[77] = "/arm_left_controller/joint_trajectory"
        resolved = self.state.get_node_for_event(
            pid=9004, callback_handle=77,
        )
        assert resolved == "/arm_left_controller"

    def test_no_topic_no_callback_unambiguous_pid(self):
        # Single-node-per-PID: plain PID resolution still works.
        self.state.register_node_for_pid(9005, "/some_node")
        assert self.state.get_node_for_event(9005) == "/some_node"

    def test_unknown_pid_fallback(self):
        # Preserve the legacy "unknown_<pid>" sentinel for events
        # from PIDs that never emitted rcl_node_init.
        assert self.state.get_node_for_event(12345) == "unknown_12345"

    def test_ambiguous_pid_with_no_topic_still_returns_pid_entry(self):
        # Ambiguous PID without a usable topic hint must still resolve
        # (legacy fallback in step 4 of the resolver). The first
        # registered node is returned, which is better than losing
        # the event entirely.
        self.state.register_node_for_pid(9006, "/gazebo")
        self.state.register_node_for_pid(9006, "/head_controller")
        assert self.state.get_node_for_event(9006) == "/gazebo"


# ═══════════════════════════════════════════════════════════
# End-to-end: simulated LTTng event sequence
# ═══════════════════════════════════════════════════════════

class TestEndToEndTopicAttribution:
    def setup_method(self):
        from ros2_collector.trace_consumer import TraceConsumer
        self.state = SharedState(DEFAULT_CONFIG)
        # TraceConsumer.__init__ only stores its two arguments; we
        # never start the thread, so live_url is irrelevant.
        self.consumer = TraceConsumer(self.state, live_url="net://ignored")

    def test_publish_resolves_to_controller_not_gazebo(self):
        """Realistic TIAGo/Gazebo startup sequence.

        Sequence:
            1. /gazebo      registers first on PID 5000.
            2. /head_controller also registers on PID 5000
               (same process hosts both nodes).
            3. A publisher is created on /head_controller/controller_state,
               bound to the shared PID.
            4. An rclcpp_publish fires from that publisher.

        Without topic-based attribution the publish would be
        credited to /gazebo (the first node on PID 5000). The new
        resolution path must credit it to /head_controller.
        """
        pid = 5000

        # 1 + 2. Two rcl_node_init events on the same PID.
        self.consumer._handle_node_init(
            FakeEvent(node_name="gazebo", namespace="/", node_handle=1001),
            pid=pid,
        )
        self.consumer._handle_node_init(
            FakeEvent(node_name="head_controller", namespace="/",
                      node_handle=1002),
            pid=pid,
        )
        assert pid in self.state.ambiguous_pids, \
            "PID should be flagged ambiguous after the second node"

        # 3. Publisher creation. Topic carries the controller prefix.
        self.consumer._handle_publisher_init(
            FakeEvent(publisher_handle=123,
                      topic_name="/head_controller/controller_state"),
            pid=pid,
        )
        assert self.state.publisher_topic_map[123] == \
            "/head_controller/controller_state"

        # 4. A publish event from that publisher.
        ts_wall = self.state.t0 + 1_000_000_000  # 1s into window 0
        self.consumer._handle_publish(
            FakeEvent(publisher_handle=123),
            pid=pid, ts_wall=ts_wall,
        )

        # Attribution must credit /head_controller, not /gazebo.
        wid = self.state.window_id(ts_wall)
        assert "/head_controller" in self.state.windows[wid], (
            f"Expected /head_controller in window, "
            f"got {list(self.state.windows[wid])}"
        )
        assert self.state.windows[wid]["/head_controller"].pub_count == 1
        # /gazebo must NOT have received this publish. (It may not
        # appear in the dict at all, which is equally fine.)
        gazebo_count = (
            self.state.windows[wid]["/gazebo"].pub_count
            if "/gazebo" in self.state.windows[wid] else 0
        )
        assert gazebo_count == 0

    def test_multiple_controllers_on_same_pid_each_get_credit(self):
        """Three controllers sharing gzserver each keep their publishes."""
        pid = 5010
        for name, handle in [
            ("gazebo", 7001),
            ("head_controller", 7002),
            ("torso_controller", 7003),
            ("arm_left_controller", 7004),
        ]:
            self.consumer._handle_node_init(
                FakeEvent(node_name=name, namespace="/", node_handle=handle),
                pid=pid,
            )

        topics = {
            201: "/head_controller/controller_state",
            202: "/torso_controller/controller_state",
            203: "/arm_left_controller/controller_state",
        }
        for pub_handle, topic in topics.items():
            self.consumer._handle_publisher_init(
                FakeEvent(publisher_handle=pub_handle, topic_name=topic),
                pid=pid,
            )

        ts_wall = self.state.t0 + 2_000_000_000
        for pub_handle in topics:
            self.consumer._handle_publish(
                FakeEvent(publisher_handle=pub_handle),
                pid=pid, ts_wall=ts_wall,
            )

        wid = self.state.window_id(ts_wall)
        assert self.state.windows[wid]["/head_controller"].pub_count == 1
        assert self.state.windows[wid]["/torso_controller"].pub_count == 1
        assert self.state.windows[wid]["/arm_left_controller"].pub_count == 1

    def test_single_node_per_pid_keeps_pid_attribution(self):
        """No regression for the common single-node-per-process case."""
        pid = 6000
        self.consumer._handle_node_init(
            FakeEvent(node_name="amcl", namespace="/", node_handle=3001),
            pid=pid,
        )
        self.consumer._handle_publisher_init(
            FakeEvent(publisher_handle=700, topic_name="/amcl/parameter_events"),
            pid=pid,
        )

        ts_wall = self.state.t0 + 1_000_000_000
        self.consumer._handle_publish(
            FakeEvent(publisher_handle=700),
            pid=pid, ts_wall=ts_wall,
        )

        wid = self.state.window_id(ts_wall)
        assert "/amcl" in self.state.windows[wid]
        assert self.state.windows[wid]["/amcl"].pub_count == 1
        assert pid not in self.state.ambiguous_pids

    def test_subscription_chain_populates_topic_map(self):
        """The subscription-callback chain must record the topic too.

        This is the data plumbing that feeds callback_topic_map, which
        get_node_for_event consults as a fallback when
        callback_node_map is absent. We verify the maps are set up
        correctly; downstream attribution is covered by the
        get_node_for_event tests above.
        """
        pid = 5020
        self.consumer._handle_node_init(
            FakeEvent(node_name="head_controller", namespace="/",
                      node_handle=4001),
            pid=pid,
        )
        self.consumer._handle_subscription_init(
            FakeEvent(subscription_handle=555,
                      topic_name="/head_controller/joint_trajectory"),
            pid=pid,
        )
        self.consumer._handle_subscription_callback_added(
            FakeEvent(subscription_handle=555, callback=999),
        )

        assert self.state.subscription_topic_map[555] == \
            "/head_controller/joint_trajectory"
        assert self.state.callback_topic_map[999] == \
            "/head_controller/joint_trajectory"
        # Handle-based map is also populated for the direct path.
        assert self.state.callback_node_map[999] == "/head_controller"


# ═══════════════════════════════════════════════════════════
# resolve_for_registration
# ═══════════════════════════════════════════════════════════

class TestResolveForRegistration:
    """Covers the sim-friendly fix applied at subscription/publisher
    registration time. Without it, subscription_node_map and
    publisher_map would inherit the first-registered node in a
    multi-node PID, poisoning every downstream resolution.
    """

    def setup_method(self):
        self.state = SharedState(DEFAULT_CONFIG)

    def _register(self, node_name: str, pid: int) -> None:
        """Replicate what _handle_node_init does on SharedState."""
        self.state.node_pid_map[node_name] = pid
        self.state.register_node_for_pid(pid, node_name)

    def test_controller_on_same_pid_wins_over_first_registered(self):
        # /gazebo registers first on PID 100; /head_controller follows
        # on the same PID. A subscription is created on
        # /head_controller/joint_trajectory: it must be attributed to
        # /head_controller, not /gazebo.
        self._register("/gazebo", 100)
        self._register("/head_controller", 100)
        resolved = self.state.resolve_for_registration(
            100, "/head_controller/joint_trajectory",
        )
        assert resolved == "/head_controller"

    def test_unrelated_topic_falls_back_to_pid_map(self):
        # A topic that doesn't match the controller pattern (/tf)
        # falls back to pid_node_map: whichever node was registered
        # first. Better than losing the event entirely.
        self._register("/gazebo", 100)
        self._register("/head_controller", 100)
        resolved = self.state.resolve_for_registration(100, "/tf")
        assert resolved == "/gazebo"

    def test_external_publisher_on_controller_topic_stays_external(self):
        """Critical correctness guard.

        An external driver (e.g. baseline_orchestrator) publishes on
        /head_controller/joint_trajectory from its own PID (200). The
        controller /head_controller lives on a DIFFERENT PID (100).
        The publisher must be attributed to the driver, NOT to the
        controller, otherwise pub_count would be double-counted and
        a detector would see phantom anomalies on the controller.
        """
        self._register("/head_controller", 100)
        self._register("/baseline_orchestrator", 200)
        resolved = self.state.resolve_for_registration(
            200, "/head_controller/joint_trajectory",
        )
        assert resolved == "/baseline_orchestrator"

    def test_controller_topic_but_controller_not_yet_registered(self):
        # Defensive: controller name is derivable from topic, but the
        # controller's rcl_node_init hasn't fired yet (unusual ordering).
        # node_pid_map doesn't know where /head_controller lives, so
        # we cannot safely claim that the sub belongs to it. Fall back
        # to the PID-based lookup (same behaviour as before the fix).
        self._register("/gazebo", 100)
        resolved = self.state.resolve_for_registration(
            100, "/head_controller/controller_state",
        )
        assert resolved == "/gazebo"

    def test_unknown_pid_returns_sentinel(self):
        # No node registered at all on this PID → unknown_<pid>.
        resolved = self.state.resolve_for_registration(999, "/tf")
        assert resolved == "unknown_999"

    def test_broadcaster_pattern_supported_too(self):
        self._register("/gazebo", 100)
        self._register("/joint_state_broadcaster", 100)
        resolved = self.state.resolve_for_registration(
            100, "/joint_state_broadcaster/transition_event",
        )
        assert resolved == "/joint_state_broadcaster"


# ═══════════════════════════════════════════════════════════
# End-to-end: callbacks in sim-like Gazebo setup
# ═══════════════════════════════════════════════════════════

class TestEndToEndCallbacksInSim:
    """These scenarios reproduce the gazebo_ros2_control layout: many
    controllers share the gzserver PID. Without the registration-time
    fix, every callback would be credited to /gazebo. With the fix,
    each controller collects its own cb_count and latency statistics.
    """

    def setup_method(self):
        from ros2_collector.trace_consumer import TraceConsumer
        self.state = SharedState(DEFAULT_CONFIG)
        self.consumer = TraceConsumer(self.state, live_url="net://ignored")

    def _emit_node_init(self, node_name: str, pid: int, node_handle: int):
        self.consumer._handle_node_init(
            FakeEvent(node_name=node_name, namespace="/",
                      node_handle=node_handle),
            pid=pid,
        )

    def test_callback_attributed_to_controller_not_gazebo(self):
        """Gazebo-style end-to-end:

        1. /gazebo registers first on shared PID 8000.
        2. /head_controller registers on the same PID.
        3. /head_controller creates a subscription to
           /head_controller/joint_trajectory.
        4. A callback is attached to that subscription.
        5. A callback_start + callback_end fires for that handle.

        Expected: /head_controller sees cb_count=1 and a non-zero
        duration. /gazebo must NOT collect this callback.
        """
        pid = 8000
        self._emit_node_init("gazebo", pid, node_handle=9001)
        self._emit_node_init("head_controller", pid, node_handle=9002)
        assert pid in self.state.ambiguous_pids

        self.consumer._handle_subscription_init(
            FakeEvent(subscription_handle=101,
                      topic_name="/head_controller/joint_trajectory"),
            pid=pid,
        )
        # With the registration fix, subscription_node_map now points
        # to the controller, not to /gazebo.
        assert self.state.subscription_node_map[101] == "/head_controller"

        self.consumer._handle_subscription_callback_added(
            FakeEvent(subscription_handle=101, callback=202),
        )
        assert self.state.callback_node_map[202] == "/head_controller"

        ts_start = self.state.t0 + 100_000_000
        ts_end = self.state.t0 + 1_000_000_000
        self.consumer._handle_callback_start(
            FakeEvent(callback=202), pid=pid, ts_wall=ts_start,
        )
        self.consumer._handle_callback_end(
            FakeEvent(callback=202), pid=pid, tid=0, ts_wall=ts_end,
        )

        wid = self.state.window_id(ts_end)
        assert "/head_controller" in self.state.windows[wid]
        assert self.state.windows[wid]["/head_controller"].cb_count == 1
        assert len(
            self.state.windows[wid]["/head_controller"].cb_durations_us
        ) == 1
        gazebo_cb = (
            self.state.windows[wid]["/gazebo"].cb_count
            if "/gazebo" in self.state.windows[wid] else 0
        )
        assert gazebo_cb == 0

    def test_seven_controllers_in_gzserver_each_get_their_own_callback(self):
        """Minimal TIAGo-Pro-in-Gazebo shape: 7 controllers + /gazebo
        share a single PID. Each controller subscribes to its own
        /<name>_controller/joint_trajectory topic. A single callback
        fires on each subscription. Every controller must accumulate
        exactly one callback in its row of the aggregated data.
        """
        pid = 8500
        self._emit_node_init("gazebo", pid, node_handle=20000)
        controller_names = [
            "joint_state_broadcaster",
            "head_controller",
            "torso_controller",
            "arm_left_controller",
            "arm_right_controller",
            "gripper_left_controller",
            "gripper_right_controller",
        ]
        for i, name in enumerate(controller_names, start=1):
            self._emit_node_init(name, pid, node_handle=20000 + i)

        ts_wall = self.state.t0 + 500_000_000
        sub_base, cb_base = 1000, 2000
        for i, name in enumerate(controller_names):
            topic = (
                f"/{name}/transition_event"
                if name == "joint_state_broadcaster"
                else f"/{name}/joint_trajectory"
            )
            sub = sub_base + i
            cb = cb_base + i
            self.consumer._handle_subscription_init(
                FakeEvent(subscription_handle=sub, topic_name=topic),
                pid=pid,
            )
            self.consumer._handle_subscription_callback_added(
                FakeEvent(subscription_handle=sub, callback=cb),
            )
            self.consumer._handle_callback_start(
                FakeEvent(callback=cb), pid=pid, ts_wall=ts_wall,
            )
            self.consumer._handle_callback_end(
                FakeEvent(callback=cb), pid=pid, tid=0,
                ts_wall=ts_wall + 10_000_000,
            )

        wid = self.state.window_id(ts_wall + 10_000_000)
        for name in controller_names:
            node = f"/{name}"
            assert node in self.state.windows[wid], (
                f"{node} missing from window {wid}; got "
                f"{list(self.state.windows[wid])}"
            )
            assert self.state.windows[wid][node].cb_count == 1

    def test_node_handle_wins_over_topic_for_shared_topics(self):
        """When rcl_subscription_init carries node_handle, attribution
        uses it directly. This rescues subscriptions on SHARED topics
        (/clock, /joint_states, /tf) that do not fit the
        /<controller>/... pattern and would otherwise be mis-attributed
        to /gazebo in a multi-node PID.
        """
        pid = 8700
        self._emit_node_init("gazebo", pid, node_handle=40001)
        self._emit_node_init("head_controller", pid, node_handle=40002)
        assert self.state.node_handle_map[40002] == "/head_controller"

        # head_controller subscribes to /joint_states (shared topic).
        # rcl_subscription_init now carries node_handle=40002.
        self.consumer._handle_subscription_init(
            FakeEvent(subscription_handle=600,
                      topic_name="/joint_states",
                      node_handle=40002),
            pid=pid,
        )
        # Direct node_handle lookup → /head_controller, NOT /gazebo.
        assert self.state.subscription_node_map[600] == "/head_controller"

    def test_publisher_init_uses_node_handle_for_shared_topic(self):
        """Same path for publishers. /joint_state_broadcaster publishes
        /joint_states without the broadcaster's name in the topic path.
        Only node_handle can attribute this correctly.
        """
        pid = 8800
        self._emit_node_init("gazebo", pid, node_handle=50001)
        self._emit_node_init("joint_state_broadcaster", pid, node_handle=50002)

        self.consumer._handle_publisher_init(
            FakeEvent(publisher_handle=701,
                      topic_name="/joint_states",
                      node_handle=50002),
            pid=pid,
        )
        assert self.state.publisher_map[701][0] == "/joint_state_broadcaster"

    def test_rclcpp_subscription_init_bridges_rcl_and_rclcpp_handles(self):
        """The rclcpp SubscriptionBase has a different pointer than the
        underlying rcl_subscription_t. rclcpp_subscription_init emits
        both so we can propagate the owner from the rcl-indexed maps
        to the rclcpp-indexed ones. Without this bridge,
        rclcpp_subscription_callback_added (which reports the rclcpp
        pointer) cannot find the node and callback_node_map stays
        empty for every subscription.
        """
        pid = 9200
        self._emit_node_init("head_controller", pid, node_handle=80001)

        sub_rcl = 100
        sub_rclcpp = 200

        self.consumer._handle_subscription_init(
            FakeEvent(subscription_handle=sub_rcl,
                      topic_name="/head_controller/joint_trajectory",
                      node_handle=80001),
            pid=pid,
        )
        # rcl-indexed map is populated.
        assert self.state.subscription_node_map[sub_rcl] == "/head_controller"
        # rclcpp-indexed map is NOT yet populated.
        assert sub_rclcpp not in self.state.subscription_node_map

        # The bridge event wires the two together.
        self.consumer._handle_rclcpp_subscription_init(
            FakeEvent(subscription_handle=sub_rcl, subscription=sub_rclcpp),
        )
        assert self.state.subscription_node_map[sub_rclcpp] == "/head_controller"
        assert self.state.subscription_topic_map[sub_rclcpp] == \
            "/head_controller/joint_trajectory"

        # Now callback_added with the rclcpp handle finds the owner.
        self.consumer._handle_subscription_callback_added(
            FakeEvent(subscription=sub_rclcpp, callback=300),
        )
        assert self.state.callback_node_map[300] == "/head_controller"

    def test_subscription_callback_added_accepts_either_field_name(self):
        """tracetools shipping with PAL alum-25.01 emits
        rclcpp_subscription_callback_added with the field name
        ``subscription`` (not ``subscription_handle``). Both spellings
        must populate callback_node_map.
        """
        pid = 9100
        self._emit_node_init("head_controller", pid, node_handle=70001)
        self.consumer._handle_subscription_init(
            FakeEvent(subscription_handle=900,
                      topic_name="/head_controller/joint_trajectory",
                      node_handle=70001),
            pid=pid,
        )
        # PAL variant: the field is called "subscription", no _handle.
        self.consumer._handle_subscription_callback_added(
            FakeEvent(subscription=900, callback=901),
        )
        assert self.state.callback_node_map[901] == "/head_controller"

        # Canonical variant: field is "subscription_handle".
        self.consumer._handle_subscription_init(
            FakeEvent(subscription_handle=910,
                      topic_name="/head_controller/controller_state",
                      node_handle=70001),
            pid=pid,
        )
        self.consumer._handle_subscription_callback_added(
            FakeEvent(subscription_handle=910, callback=911),
        )
        assert self.state.callback_node_map[911] == "/head_controller"

    def test_node_handle_missing_falls_back_to_topic(self):
        """When the tracetools build does not emit node_handle in
        rcl_subscription_init, the topic-based fallback kicks in."""
        pid = 8900
        self._emit_node_init("gazebo", pid, node_handle=60001)
        self._emit_node_init("head_controller", pid, node_handle=60002)

        # Event without node_handle field.
        self.consumer._handle_subscription_init(
            FakeEvent(subscription_handle=800,
                      topic_name="/head_controller/joint_trajectory"),
            pid=pid,
        )
        assert self.state.subscription_node_map[800] == "/head_controller"

    def test_external_orchestrator_publish_not_credited_to_controller(self):
        """Regression guard: the orchestrator publishing on a
        controller topic from its own PID must NOT inflate the
        controller's pub_count."""
        gzserver_pid = 8600
        orchestrator_pid = 9001

        self._emit_node_init("gazebo", gzserver_pid, node_handle=30001)
        self._emit_node_init("head_controller", gzserver_pid,
                             node_handle=30002)
        self._emit_node_init("baseline_orchestrator", orchestrator_pid,
                             node_handle=30003)

        # Orchestrator creates a publisher on a controller topic.
        self.consumer._handle_publisher_init(
            FakeEvent(publisher_handle=555,
                      topic_name="/head_controller/joint_trajectory"),
            pid=orchestrator_pid,
        )
        # It should be attributed to the orchestrator, not the
        # controller, because the controller lives on a different PID.
        assert self.state.publisher_map[555][0] == "/baseline_orchestrator"

        ts_wall = self.state.t0 + 1_000_000_000
        self.consumer._handle_publish(
            FakeEvent(publisher_handle=555),
            pid=orchestrator_pid, ts_wall=ts_wall,
        )

        wid = self.state.window_id(ts_wall)
        # pub_count travels with the caller's PID + topic resolution.
        # The orchestrator, not the controller, must be debited.
        # (The controller can still be the destination; pub_count is a
        # producer-side metric.)
        hc_pub = (
            self.state.windows[wid]["/head_controller"].pub_count
            if "/head_controller" in self.state.windows[wid] else 0
        )
        assert hc_pub == 0, (
            "Controller must not be credited with the orchestrator's "
            "outbound publish"
        )
