#!/usr/bin/env python3
"""validate_scenario.py, that is: can an orchestrator scenario really run on THIS robot?

Why it exists. we found out that the scenarios written for the TIAGo Pro command the gripper to 0.06 m, while on the TIAGo (classic) the mechanical limit is 0.045 m: the joint_trajectory_controller would have rejected or truncated the trajectory, and the session would have looked NORMAL while the robot was not doing what the scenario said. No tool flagged it: the orchestrator clamps in silence (clamp_trajectory, orchestrator_v2.py) and the rest of the pipeline has no way of knowing that the command executed was not the one written.

A session like that is worse than a failed session, because it enters the dataset as a good baseline and we train on it. This script serves to move that error from "found three months later while looking at the data" to "found in two seconds before launching".

The five checks, all on the same principle: look for the ways in which a scenario can fail WITHOUT giving an error.

  1. Positions inside the joint limits. It also prints the remaining margin, because a value inside the limits but one millimetre from the end of travel is a fragile choice: a slightly different URDF, or the orchestrator clamp (which keeps a 1e-3 guard), is enough to change the command under your feet.
  2. time_from_start compatible with the maximum velocity. The displacement is computed between CONSECUTIVE VARIANTS of the fields list, because the orchestrator cycles through them at every tick: it is between one variant and the next that the joint really moves. For the first message the starting position is not known, so the worst case is used, that is the maximum excursion allowed by the limits.
  3. Every JointTrajectory lists ALL the joints of its controller. allow_partial_joints_goal is false by default in the joint_trajectory_controller, so a partial command is REJECTED without anything moving. It is the defect that on the TIAGo hits the gripper, which has two joints under a single controller.
  4. No publish touches the base or the arm. They are the two things that can make the robot fall or hit a person, and they are the only check of this script that is not about the quality of the data.
  5. The field names exist in the orchestrator schema and in the message schema. A wrong key is ignored in silence (at scenario level) or makes the publish fail (at message level): in the first case the phase runs for its five minutes and does nothing, and it is the worst case because the data look valid.

Where it takes the limits from, in order of reliability:

  a) from the LIVE ROBOT, reading /robot_description and parsing the URDF. It is the best source because it is what the robot really has mounted, not what we think it has.
  b) from a URDF file passed with --urdf.
  c) from a YAML limits file passed with --limiti, to validate on the server where there is neither a robot nor ROS.

If none of the three is available it says so and exits with 2, without guessing: a validator that does not know the limits and passes everything is worse than no validator, because it gives a false sense of safety.

Note on the actual order of the attempts: the live robot is queried only if no file was passed, or with --vivo. If the user has just said where to look it makes no sense to let a network timeout expire before listening, and on a machine with ROS sourced but without a robot "ros2 topic echo" hangs until the timeout.

The keys of the limits file (giunti, controller, parziale_ammesso, vietato, tipo, min, max, vel) are an on-disk interface and keep their names.

Usage:
    python3 validate_scenario.py <scenario.yaml>                       # live robot
    python3 validate_scenario.py <scenario.yaml> --urdf robot.urdf
    python3 validate_scenario.py <scenario.yaml> --limiti configs/robot/limits_tiago.yaml
    python3 validate_scenario.py scenarios/*.yaml --limiti configs/robot/limits_tiago.yaml

Exit: 0 if everything passes, 1 if there are errors, 2 if there is no source of limits. Warnings do not make it fail, except with --severo: they are suspicious but legitimate situations, and a validator that always shouts gets switched off.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import yaml

# ---------------------------------------------------------------------------
# Orchestrator schema, copied from the dataclasses of orchestrator_v2.py
# ---------------------------------------------------------------------------

# These are the ONLY keys the orchestrator reads. Everything else is ignored in silence: load_scenario uses payload.get(...) and does not complain about keys it does not know. A singular "periodic_publish", or "period" instead of "period_seconds", therefore produces a phase that runs and does nothing.
SCENARIO_FIELDS = {"name", "description", "phases", "loop"}
PHASE_FIELDS = {
    "name", "duration_seconds", "description", "requires",
    "controller_switches", "lifecycle_transitions",
    "one_shot_publishes", "periodic_publishes",
}
PUBLISH_FIELDS = {"topic", "message_type", "fields", "period_seconds", "qos_depth", "optional"}
SWITCH_FIELDS = {"activate", "deactivate", "strictness", "optional"}
LIFECYCLE_FIELDS = {"node", "target", "optional"}

# Fields of the messages we care about, with the nested types. It serves to validate the "fields" without ROS installed: on the server there is no rclpy, and that is exactly where we want to be able to check a scenario. A one-element tuple means "list of that sub-message", None means "leaf field, not inspected".
MESSAGE_FIELDS: dict[str, dict[str, Any]] = {
    "trajectory_msgs/msg/JointTrajectory": {
        "header": "std_msgs/msg/Header",
        "joint_names": None,
        "points": ("trajectory_msgs/msg/JointTrajectoryPoint",),
    },
    "trajectory_msgs/msg/JointTrajectoryPoint": {
        "positions": None,
        "velocities": None,
        "accelerations": None,
        "effort": None,
        "time_from_start": "builtin_interfaces/msg/Duration",
    },
    "builtin_interfaces/msg/Duration": {"sec": None, "nanosec": None},
    "builtin_interfaces/msg/Time": {"sec": None, "nanosec": None},
    "std_msgs/msg/Header": {"stamp": "builtin_interfaces/msg/Time", "frame_id": None},
    "std_msgs/msg/String": {"data": None},
    "std_msgs/msg/Bool": {"data": None},
    "std_msgs/msg/Empty": {},
}

TRAJECTORY_TYPE = "trajectory_msgs/msg/JointTrajectory"

# ---------------------------------------------------------------------------
# Safety: what must never be commanded
# ---------------------------------------------------------------------------

# First list aligned with BASE_TOPIC_PATTERNS of the orchestrator, so the two tools say the same thing. The base moves with a Twist on a topic that often has no "base" in its name (key_vel, nav_vel), so the list of types is needed too.
BASE_PATTERNS = ("cmd_vel", "mobile_base_controller", "key_vel", "nav_vel", "joy_vel", "input_joy")
BASE_TYPES = ("geometry_msgs/msg/Twist", "geometry_msgs/msg/TwistStamped")

# The arm is recognised by the topic but above all by the JOINT NAMES: an arm joint published on the topic of another controller moves the arm exactly as its own would. The check on the names is the one that matters.
ARM_PATTERNS = ("arm_controller", "arm_left_controller", "arm_right_controller",
                "arm_trajectory", "gravity_compensation", "whole_body")
ARM_JOINT_PREFIXES = ("arm_",)

# Guard margin of the orchestrator clamp (_EPS in orchestrator_v2.py). A position closer than this to the limit is MODIFIED before publication, so the command executed is not the one written in the scenario: it is an error, not a warning.
CLAMP_EPS = 1e-3

# How much margin we ask on time. The theoretical minimum displacement/velocity holds only for a rectangular profile, which no controller executes: the real trajectory accelerates and decelerates, so strictly more time is needed. 1.5 is the threshold below which we warn; the values recommended in the TIAGo scenarios keep 2 or 3 times the minimum.
TIME_MARGIN = 1.5

# Below this fraction of the total excursion a position is "at the edge": inside the limits, but close enough to the end of travel not to survive a change of URDF or of gripper model.
TIGHT_MARGIN_FRACTION = 0.05


# ---------------------------------------------------------------------------
# Colours, only on a terminal
# ---------------------------------------------------------------------------

_TTY = sys.stdout.isatty()


def _tint(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _TTY else text


def red(t: str) -> str:
    return _tint("0;31", t)


def yellow(t: str) -> str:
    return _tint("0;33", t)


def green(t: str) -> str:
    return _tint("0;32", t)


def grey(t: str) -> str:
    return _tint("0;90", t)


def bold(t: str) -> str:
    return _tint("1", t)


# ---------------------------------------------------------------------------
# Robot model
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class Limit:
    """Limits of a single joint. All the fields are optional because a partial source is better than no source: a continuous joint has no lower/upper, and a hand-written limits file may have no velocities."""

    min: float | None = None
    max: float | None = None
    vel: float | None = None
    kind: str = ""  # revolute / prismatic / continuous, when the source says so

    @property
    def excursion(self) -> float | None:
        if self.min is None or self.max is None:
            return None
        return self.max - self.min

    @property
    def unit(self) -> str:
        # It only serves to make the output readable: 0.045 m and 0.045 rad are two very different things and whoever reads the line must understand at once which one.
        if self.kind == "prismatic":
            return " m"
        if self.kind in ("revolute", "continuous"):
            return " rad"
        return ""


@dataclass
class Robot:
    joints: dict[str, Limit] = field(default_factory=dict)
    # All the joint names the source knows, even those without limits. It tells "joint without declared limits" (cannot be validated) from "joint that does not exist on this robot" (wrong name, command rejected).
    known: set[str] = field(default_factory=set)
    controllers: dict[str, list[str]] = field(default_factory=dict)
    partial_allowed: dict[str, bool] = field(default_factory=dict)
    forbidden: set[str] = field(default_factory=set)
    provenance: list[str] = field(default_factory=list)

    @property
    def has_limits(self) -> bool:
        return bool(self.joints)

    @property
    def has_controllers(self) -> bool:
        return bool(self.controllers)


@dataclass(slots=True)
class Problem:
    phase: str
    severe: bool
    where: str
    text: str


# ---------------------------------------------------------------------------
# Source a) the live robot
# ---------------------------------------------------------------------------


def _run(argv: list[str], timeout: float) -> str | None:
    """Runs a command and returns stdout, or None for any reason of failure.

    All failures are equivalent for us: without ROS sourced, without a robot, or with a topic that does not exist the result is the same, that is "this source is not there", and we move to the next one. The timeout is not optional: on a latched topic queried with the wrong QoS "ros2 topic echo --once" hangs forever.
    """
    if shutil.which(argv[0]) is None:
        return None
    try:
        outcome = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except (subprocess.TimeoutExpired, OSError):
        return None
    if outcome.returncode != 0:
        return None
    return outcome.stdout


def _cut_xml(text: str) -> str | None:
    """Extracts the URDF document from an output that may have prefixes and tails.

    "ros2 param get" prints "String value is: <?xml ...", and ET refuses to parse anything before or after the root element. Cutting is more robust than hoping for a clean output.
    """
    start = text.find("<robot")
    end = text.rfind("</robot>")
    if start < 0 or end < 0:
        return None
    return text[start:end + len("</robot>")]


def urdf_from_live_robot(timeout: float) -> tuple[str, str] | None:
    """Reads the URDF from the robot. Returns (xml, how_we_got_it)."""
    # --full-length is mandatory: by default "ros2 topic echo" TRUNCATES strings and arrays beyond 128 characters, and a truncated URDF would parse halfway producing wrong limits instead of an error. It is exactly the kind of silence this script must remove, not introduce.
    # The transient_local QoS is needed because /robot_description is latched: robot_state_publisher publishes it once at start-up and whoever subscribes with the default QoS receives nothing and waits forever.
    common = [
        "ros2", "topic", "echo", "--once", "--full-length",
        "--qos-durability", "transient_local", "--qos-reliability", "reliable",
    ]
    out = _run(common + ["--field", "data", "/robot_description"], timeout)
    if out and (xml := _cut_xml(out)):
        return xml, "live robot, /robot_description (ros2 topic echo --field data)"

    # Older distros do not have --field: the whole YAML output is taken and the data key extracted. safe_load_all because echo closes the message with the document separator "---".
    out = _run(common + ["/robot_description"], timeout)
    if out:
        try:
            for doc in yaml.safe_load_all(out):
                if isinstance(doc, dict) and isinstance(doc.get("data"), str):
                    if xml := _cut_xml(doc["data"]):
                        return xml, "live robot, /robot_description (ros2 topic echo)"
        except yaml.YAMLError:
            pass

    # Last resort: the node parameter. The topic may be missing (bag being played, robot_state_publisher started with different --ros-args) while the parameter is always there if the node runs.
    out = _run(["ros2", "param", "get", "/robot_state_publisher", "robot_description"], timeout)
    if out and (xml := _cut_xml(out)):
        return xml, "live robot, robot_description parameter of /robot_state_publisher"
    return None


def controllers_from_live_robot(timeout: float) -> tuple[dict[str, list[str]], dict[str, bool]]:
    """Controller -> joints mapping read from the robot.

    It goes through the "joints" parameter of the controller and not through the claimed_interfaces of list_controllers, because "joints" is EXACTLY the list the joint_trajectory_controller compares with the goal to decide whether to accept it: it is the same source of truth that rejects partial commands.
    """
    joints: dict[str, list[str]] = {}
    partial: dict[str, bool] = {}
    out = _run(["ros2", "control", "list_controllers"], timeout)
    if not out:
        return joints, partial
    for line in out.splitlines():
        pieces = line.split()
        if len(pieces) < 2 or not pieces[0] or pieces[0].startswith("["):
            continue
        name = pieces[0]
        param = _run(["ros2", "param", "get", f"/{name}", "joints"], timeout)
        if not param:
            continue  # broadcasters and controllers without declared joints
        names = re.findall(r"['\"]([^'\"]+)['\"]", param)
        if not names:
            continue
        joints[name] = names
        answer = _run(
            ["ros2", "param", "get", f"/{name}", "allow_partial_joints_goal"], timeout
        )
        # Missing parameter = controller default = false. Assuming false is the prudent choice: if we are wrong we flag a problem that is not there, while assuming true we would let through a command the robot rejects.
        partial[name] = bool(answer and "true" in answer.lower())
    return joints, partial


# ---------------------------------------------------------------------------
# Source b) URDF from file, and common parsing
# ---------------------------------------------------------------------------


def limits_from_urdf(xml: str) -> tuple[dict[str, Limit], set[str]]:
    """Extracts {joint: Limit} and the set of known names from the URDF."""
    root = ET.fromstring(xml)
    limits: dict[str, Limit] = {}
    known: set[str] = set()
    for node in root.iter("joint"):
        name = node.get("name")
        kind = node.get("type")
        # The <joint> nested inside <transmission> or inside the <gazebo> blocks have no type attribute: they are references, not definitions, and taking them would count the same joint twice.
        if not name or kind is None:
            continue
        known.add(name)
        if kind == "fixed":
            continue
        limit = node.find("limit")
        if limit is None:
            continue
        lim = Limit(kind=kind)
        for attribute, attr_field in (("lower", "min"), ("upper", "max"), ("velocity", "vel")):
            value = limit.get(attribute)
            if value is None:
                continue
            try:
                setattr(lim, attr_field, float(value))
            except ValueError:
                continue
        limits[name] = lim
    return limits, known


# ---------------------------------------------------------------------------
# Source c) YAML limits file
# ---------------------------------------------------------------------------


def load_limits_yaml(path: Path) -> Robot:
    """Reads the limits file. Minimal form:

        giunti:
          head_1_joint: {min: -1.309, max: 1.309, vel: 3.0}

    The controller key is optional and serves check 3, which cannot be made without it. It accepts the short form (list of joints) and the long one, which allows declaring parziale_ammesso and vietato.
    """
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: the top level must be a mapping")
    robot = Robot()
    for name, spec in (data.get("giunti") or {}).items():
        if not isinstance(spec, dict):
            raise ValueError(f"{path}: giunti.{name} must be a mapping with min/max/vel")
        robot.joints[str(name)] = Limit(
            min=_as_float(spec.get("min")),
            max=_as_float(spec.get("max")),
            vel=_as_float(spec.get("vel")),
            kind=str(spec.get("tipo", "")),
        )
        robot.known.add(str(name))
    for name, spec in (data.get("controller") or {}).items():
        name = str(name)
        if isinstance(spec, list):
            robot.controllers[name] = [str(g) for g in spec]
        elif isinstance(spec, dict):
            robot.controllers[name] = [str(g) for g in (spec.get("giunti") or [])]
            robot.partial_allowed[name] = bool(spec.get("parziale_ammesso", False))
            if spec.get("vietato"):
                robot.forbidden.add(name)
        else:
            raise ValueError(f"{path}: controller.{name} must be a list or a mapping")
        # The joints named here exist on the robot even if they have no declared limits: it is the case of the arm joints, which we list in order to forbid them but whose limits we did not measure.
        robot.known.update(robot.controllers[name])
    robot.provenance.append(
        f"limits file {path.name} ({len(robot.joints)} joints, {len(robot.controllers)} controllers)"
    )
    return robot


def _as_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Combining the sources
# ---------------------------------------------------------------------------


def build_robot(args: argparse.Namespace) -> Robot:
    """Puts together the available sources, from the most reliable to the least.

    The two things we need have different sources: the limits are in the URDF, the controller/joints mapping is in the configuration of the controllers and not in the URDF. So the sources add up instead of excluding each other: the URDF wins on the limits, the YAML file fills the holes and brings the controllers.
    """
    robot = Robot()

    try_live = args.vivo or (args.urdf is None and args.limiti is None)
    if try_live:
        outcome = urdf_from_live_robot(args.timeout)
        if outcome:
            xml, how = outcome
            try:
                robot.joints, robot.known = limits_from_urdf(xml)
                robot.provenance.append(f"{how}: {len(robot.joints)} joints with limits")
            except ET.ParseError as exc:
                print(yellow(f"URDF of the live robot not parseable: {exc}"), file=sys.stderr)
        controllers, partial = controllers_from_live_robot(args.timeout)
        if controllers:
            robot.controllers.update(controllers)
            robot.partial_allowed.update(partial)
            robot.known.update(g for names in controllers.values() for g in names)
            robot.provenance.append(
                f"live robot, ros2 control list_controllers: {len(controllers)} controllers with joints"
            )

    if args.urdf is not None and not robot.has_limits:
        xml = _cut_xml(args.urdf.read_text(encoding="utf-8"))
        if xml is None:
            raise ValueError(f"{args.urdf}: does not contain a <robot> element")
        robot.joints, robot.known = limits_from_urdf(xml)
        robot.provenance.append(f"URDF file {args.urdf.name}: {len(robot.joints)} joints with limits")

    if args.limiti is not None:
        from_file = load_limits_yaml(args.limiti)
        # The limits of the file do not overwrite those of the live robot, which are by definition truer. They only fill the joints the better source did not cover.
        for name, limit in from_file.joints.items():
            robot.joints.setdefault(name, limit)
        robot.known.update(from_file.known)
        for name, names in from_file.controllers.items():
            robot.controllers.setdefault(name, names)
            robot.partial_allowed.setdefault(name, from_file.partial_allowed.get(name, False))
        robot.forbidden.update(from_file.forbidden)
        robot.provenance.extend(from_file.provenance)

    return robot


# ---------------------------------------------------------------------------
# Helpers on the scenario values
# ---------------------------------------------------------------------------


def _float_list(value: Any) -> list[float] | None:
    if not isinstance(value, (list, tuple)):
        return None
    out: list[float] = []
    for x in value:
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            return None
        out.append(float(x))
    return out


def _duration(value: Any) -> tuple[float | None, str | None]:
    """Converts a time_from_start into seconds. Returns (seconds, reason_for_rejection).

    It does not accept a scalar because the orchestrator does not accept it: build_message builds builtin_interfaces/Duration from a dictionary and raises TypeError on a number. Better to say it here than to find it at the first publish.
    """
    if not isinstance(value, dict):
        return None, (
            f"time_from_start must be {{sec: N, nanosec: N}}, found "
            f"{type(value).__name__}: the orchestrator rejects it"
        )
    sec = value.get("sec", 0)
    nano = value.get("nanosec", 0)
    for name, v in (("sec", sec), ("nanosec", nano)):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return None, f"time_from_start.{name} is not a number: {v!r}"
        # The orchestrator does int(v) on the integer fields: 0.5 becomes 0 without a word, and a trajectory with time_from_start 0 is rejected or executed as a jerk.
        if isinstance(v, float) and not v.is_integer():
            return None, (
                f"time_from_start.{name}={v} is not an integer and is TRUNCATED to {int(v)} "
                "by the orchestrator"
            )
    if nano >= 1_000_000_000:
        return None, f"time_from_start.nanosec={int(nano)} must stay below 1e9"
    return float(sec) + float(nano) / 1e9, None


def controller_name(topic: str) -> str:
    """/head_controller/joint_trajectory -> head_controller."""
    pieces = [p for p in topic.split("/") if p]
    return pieces[0] if pieces else ""


def normalised_type(message_type: str) -> str:
    return message_type.replace(".", "/")


# ---------------------------------------------------------------------------
# Check 5: field names
# ---------------------------------------------------------------------------


def check_keys(data: dict[str, Any], allowed: set[str], where: str,
               report: Callable[[bool, str, str], None]) -> None:
    for key in data:
        if key not in allowed:
            report(True, where, (
                f"unknown key {key!r}: the orchestrator IGNORES it in silence, "
                f"so it gives no error but has no effect either. Allowed: {sorted(allowed)}"
            ))


def check_message_fields(msg_type: str, value: Any, where: str, path: str,
                         report: Callable[[bool, str, str], None]) -> None:
    schema = MESSAGE_FIELDS.get(msg_type)
    if schema is None:
        report(False, where, f"schema of {msg_type} unknown to this validator: the fields of {path} were not checked")
        return
    if not isinstance(value, dict):
        report(True, where, f"{path}: expected a dictionary of fields, found {type(value).__name__}")
        return
    for key, content in value.items():
        if key not in schema:
            report(True, where, (
                f"{path}.{key} does not exist in {msg_type}: build_message raises KeyError and the "
                f"publish does not start. Valid fields: {sorted(schema)}"
            ))
            continue
        nested = schema[key]
        if nested is None:
            continue
        if isinstance(nested, tuple):
            if not isinstance(content, list):
                report(True, where, f"{path}.{key}: expected a list of {nested[0]}")
                continue
            for i, element in enumerate(content):
                check_message_fields(nested[0], element, where, f"{path}.{key}[{i}]", report)
        else:
            check_message_fields(nested, content, where, f"{path}.{key}", report)


# ---------------------------------------------------------------------------
# Checks 1..4 on a publish
# ---------------------------------------------------------------------------


def variants_of(pub: dict[str, Any]) -> list[dict[str, Any]]:
    """The variants the orchestrator cycles through at every tick.

    A dictionary is a single variant, a list is N variants in a cyclic sequence. Only the dictionaries count: _start_periodics filters out the rest.
    """
    fields = pub.get("fields")
    if isinstance(fields, list):
        return [v for v in fields if isinstance(v, dict)]
    if isinstance(fields, dict):
        return [fields]
    return []


def check_publish(pub: dict[str, Any], robot: Robot, periodic: bool,
                  report: Callable[[bool, str, str], None]) -> None:
    topic = str(pub.get("topic", "?"))
    where = topic

    check_keys(pub, PUBLISH_FIELDS, where, report)
    for mandatory in ("topic", "message_type"):
        if mandatory not in pub:
            report(True, where, f"{mandatory!r} is missing: load_scenario raises KeyError and the scenario does not load")
            return

    msg_type = normalised_type(str(pub["message_type"]))
    pieces = msg_type.split("/")
    if len(pieces) < 3 or pieces[1] not in ("msg", "srv", "action"):
        report(True, where, (
            f"message_type {pub['message_type']!r} does not have the form pkg.msg.Type: "
            "import_message_class rejects it"
        ))
        return

    optional = bool(pub.get("optional", False))

    # ---- check 4: base and arm -------------------------------------------
    low = topic.lower()
    is_base = any(p in low for p in BASE_PATTERNS) or msg_type in BASE_TYPES
    is_arm = any(p in low for p in ARM_PATTERNS)
    if is_base:
        report(True, where, (
            "it moves the BASE. The robot moves and can hit someone, and anyway a baseline "
            "session with the base moving is not comparable with the others. The orchestrator "
            "blocks it unless --allow-base"
        ))
    elif is_arm:
        report(True, where, (
            "it moves the ARM. It is the only actuator of this robot that can hit a person at "
            "chest height: no baseline scenario commands it"
        ))
    elif controller_name(topic) in robot.forbidden:
        # The forbidden list comes from the limits file and describes this robot, while the patterns above hold for any TIAGo: the first check that fires is the most specific one we have.
        report(True, where, (
            f"the controller {controller_name(topic)} is marked forbidden in the source of the limits: "
            "it governs the base or the arm and no baseline scenario commands it"
        ))

    # ---- check 5: message fields -----------------------------------------
    variants = variants_of(pub)
    if not variants:
        report(True, where, "fields empty or not interpretable: a default message would be published, that is a trajectory without joints")
        return
    for i, variant in enumerate(variants):
        check_message_fields(msg_type, variant, where, f"fields[{i}]" if len(variants) > 1 else "fields", report)

    if not periodic and len(variants) > 1:
        report(False, where, (
            f"one-shot with {len(variants)} variants: _do_one_shot uses only fields[0] and the "
            "others are never published"
        ))

    if msg_type != TRAJECTORY_TYPE:
        return  # the joint checks hold only for trajectories

    # ---- period against trajectory length --------------------------------
    if periodic and "period_seconds" not in pub:
        report(False, where, "period_seconds missing: the orchestrator uses 1.0 s, which for a trajectory is almost always too short")
    period = _as_float(pub.get("period_seconds")) if periodic else None
    if periodic and period is None:
        period = 1.0

    # ---- check 3, first part: does the controller exist? -----------------
    # Outside the loop over the variants because the topic is one: repeating it for every variant adds no information and drowns the rest of the output.
    ctrl = controller_name(topic)
    ctrl_known = robot.has_controllers and ctrl in robot.controllers
    if robot.has_controllers and not ctrl_known:
        severity = not optional
        report(severity, where, (
            f"the controller {ctrl!r} does not exist on this robot. Present: "
            f"{sorted(robot.controllers)}"
            + ("" if severity else " (optional: true, so the publish is skipped: the phase runs "
                                   "and this command never starts)")
        ))

    # ---- checks 1, 2, 3 variant by variant -------------------------------
    # The position the joint starts from is the one commanded by the previous variant, because the orchestrator cycles: keyed by name and not by index, because two variants may list the joints in a different order.
    previous: dict[str, float] | None = None
    # The variants usually list the same joints, so the checks that depend only on the names are reported once per distinct list instead of once per variant.
    lists_seen: set[tuple[str, ...]] = set()
    joints_reported: set[str] = set()
    max_duration = 0.0

    for iv, variant in enumerate(variants):
        label = f"variant {iv}" if len(variants) > 1 else "fields"
        names = variant.get("joint_names")
        if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
            report(True, where, f"{label}: joint_names missing or not a list of strings")
            continue
        names = [str(n) for n in names]

        if tuple(names) not in lists_seen:
            lists_seen.add(tuple(names))

            # ---- check 4 on the joint names ----
            arm = [n for n in names if n.startswith(ARM_JOINT_PREFIXES)]
            if arm:
                report(True, where, f"it commands ARM joints {arm}. Forbidden in baseline sessions")

            # ---- check 3, second part: is the list complete? ----
            if ctrl_known:
                expected = list(robot.controllers[ctrl])
                missing = [g for g in expected if g not in names]
                # The foreign ones are reported only if they are joints that really exist on the robot, that is they belong to another controller. An invented name is reported once only further down, as a non-existent name: saying it twice in different ways wastes the reader's time.
                foreign = [g for g in names if g not in expected and g in robot.known]
                if missing:
                    partial = robot.partial_allowed.get(ctrl, False)
                    report(not partial, where, (
                        f"it lists {len(names)} of the {len(expected)} joints declared by {ctrl}, "
                        f"{missing} missing. allow_partial_joints_goal="
                        f"{'true' if partial else 'false'}"
                        + (": the command is REJECTED and no joint moves"
                           if not partial else ": accepted, but the joints not named stay where they are")
                    ))
                if foreign:
                    report(True, where, (
                        f"{foreign} do not belong to {ctrl} (it declares {expected}): "
                        "the goal is rejected"
                    ))

        points = variant.get("points")
        if not isinstance(points, list) or not points:
            report(True, where, f"{label}: points missing or empty, the trajectory contains no target")
            previous = None
            continue

        t_previous = 0.0
        current_positions = dict(previous) if previous else None

        for ip, point in enumerate(points):
            mark = f"{label} point {ip}" if len(points) > 1 else label
            if not isinstance(point, dict):
                report(True, where, f"{mark}: every element of points must be a mapping")
                continue
            positions = _float_list(point.get("positions"))
            if positions is None:
                report(True, where, f"{mark}: positions missing or not numeric")
                continue
            if len(positions) != len(names):
                # This case is doubly sneaky: the controller rejects the goal, and the orchestrator's clamp_trajectory skips the point (len different from len(names)) so not even the safety clamp fires.
                report(True, where, (
                    f"{mark}: {len(positions)} positions for {len(names)} joint_names. The goal is "
                    "rejected and the limits clamp is not even applied"
                ))
                continue

            seconds, reason = _duration(point.get("time_from_start", {}))
            if reason:
                report(True, where, f"{mark}: {reason}")
                seconds = None
            elif seconds is not None and seconds <= 0:
                report(True, where, (
                    f"{mark}: time_from_start = 0. A trajectory that asks for the position "
                    "'at once' is rejected by the controller or executed as a jerk"
                ))
            if seconds is not None and seconds < t_previous:
                report(True, where, (
                    f"{mark}: time_from_start {seconds:.3f} s comes before the previous point "
                    f"({t_previous:.3f} s): the times must grow, the controller rejects"
                ))

            new: dict[str, float] = {}
            for ij, joint in enumerate(names):
                value = positions[ij]
                new[joint] = value
                limit = robot.joints.get(joint)
                if limit is None:
                    # Once per name, not once per point: it is a property of the joint, not of the commanded value.
                    if joint not in joints_reported:
                        joints_reported.add(joint)
                        if joint in robot.known:
                            report(False, where, f"{joint} has no limits declared in the source, I cannot validate it")
                        else:
                            report(True, where, (
                                f"the joint {joint!r} does not exist on this robot. A wrong name "
                                "makes the whole goal rejected"
                            ))
                    continue

                # ---- check 1: position inside the limits ----
                check_position(value, limit, joint, mark, where, report)

                # ---- check 2: time against maximum velocity ----
                if seconds is None:
                    continue
                dt = seconds - t_previous
                start = current_positions.get(joint) if current_positions else None
                check_time(value, start, dt, limit, joint, mark, where, report)

            if seconds is not None:
                t_previous = seconds
            current_positions = new

        # End of variant: the next one starts from where this one arrived. The way back from the last variant to the first need not be checked, because variant 0 is already evaluated with the worst case, which is greater than or equal to any real displacement.
        previous = current_positions
        max_duration = max(max_duration, t_previous)

    # ---- the period must be enough to finish the longest trajectory ------
    # This check is not among the five required, but it is the same defect seen from another side: if the next tick arrives before the trajectory is finished, the controller replaces it, the joint never reaches the target and the session looks normal while the robot does something else.
    if periodic and period is not None and max_duration > 0:
        if period < max_duration:
            report(True, where, (
                f"the trajectory lasts {max_duration:.2f} s but the period is {period:.2f} s. "
                "The next message PREEMPTS the one in progress and the joint never reaches the "
                "target: in the data the phase looks normal, but the robot does something else"
            ))
        elif period < max_duration * 1.2:
            report(False, where, (
                f"period {period:.2f} s against {max_duration:.2f} s of trajectory, less than "
                "20% margin: one late tick is enough to preempt"
            ))


def check_position(value: float, limit: Limit, joint: str, mark: str, where: str,
                   report: Callable[[bool, str, str], None]) -> None:
    if limit.min is None or limit.max is None:
        return
    u = limit.unit
    if value < limit.min or value > limit.max:
        excess = limit.min - value if value < limit.min else value - limit.max
        report(True, where, (
            f"{mark}: {joint} = {value:.4f}{u} OUTSIDE the limits "
            f"{limit.min:.4f}..{limit.max:.4f}{u}, by {excess:.4f}{u}"
        ))
        return
    margin = min(value - limit.min, limit.max - value)
    if margin <= CLAMP_EPS:
        report(True, where, (
            f"{mark}: {joint} = {value:.4f}{u} is {margin:.5f}{u} from the limit "
            f"{limit.min:.4f}..{limit.max:.4f}{u}, inside the guard margin "
            f"{CLAMP_EPS} of the clamp: the orchestrator MODIFIES the value before publishing it, "
            "so the command executed is not the one written here"
        ))
        return
    excursion = limit.excursion or 0.0
    if excursion > 0 and margin < excursion * TIGHT_MARGIN_FRACTION:
        report(False, where, (
            f"{mark}: {joint} = {value:.4f}{u} leaves only {margin:.4f}{u} of margin on "
            f"{limit.min:.4f}..{limit.max:.4f}{u} ({100 * margin / excursion:.1f}% "
            "of the excursion): an edge choice, a different URDF pushes it out"
        ))


def check_time(target: float, start: float | None, dt: float, limit: Limit,
               joint: str, mark: str, where: str,
               report: Callable[[bool, str, str], None]) -> None:
    if limit.vel is None or limit.vel <= 0 or dt <= 0:
        return
    u = limit.unit
    if start is not None:
        displacement = abs(target - start)
        context = f"from {start:.4f}{u} to {target:.4f}{u} in {dt:.3f} s"
        tail = ""
        # Between two consecutive variants the displacement is certain: if the time is not enough, the controller truncates or rejects at every single tick, for the whole length of the phase.
        severe = True
    else:
        # First message: the starting position is not known, so the worst case is assumed, that is the joint at the opposite end of its travel. It is a warning and not an error because it concerns only the first tick of the phase, and in practice the joint often starts at mid-travel: from the following ticks on the displacement is known and the same defect becomes an error.
        displacement = limit.excursion or 0.0
        context = (f"in {dt:.3f} s, in the worst case of the whole excursion {displacement:.4f}{u} "
                   "because the starting position is not known")
        tail = " (it concerns only the first message of the phase)"
        severe = False
    if displacement <= 0:
        return
    minimum = displacement / limit.vel
    if dt < minimum:
        report(severe, where, (
            f"{mark}: {joint} {context} requires {displacement / dt:.4f}{u}/s, beyond the "
            f"maximum velocity {limit.vel:.4f}{u}/s. At least {minimum:.3f} s are needed, "
            f"{minimum * TIME_MARGIN:.3f} s recommended{tail}"
        ))
    elif dt < minimum * TIME_MARGIN and severe:
        report(False, where, (
            f"{mark}: {joint} {context} in {dt:.3f} s is above the theoretical minimum "
            f"{minimum:.3f} s but below {TIME_MARGIN}x. The real trajectory accelerates and "
            "decelerates, so strictly more than the displacement/velocity ratio is needed"
        ))


# ---------------------------------------------------------------------------
# Validation of a whole scenario
# ---------------------------------------------------------------------------


def validate_scenario(path: Path, robot: Robot) -> tuple[list[Problem], int]:
    """Returns (problems, number of publishes examined)."""
    problems: list[Problem] = []
    examined = 0
    current_phase = "(scenario)"
    seen: set[tuple[str, str, str]] = set()

    def report(severe: bool, where: str, text: str) -> None:
        # The same problem on the same topic of the same phase is printed once. An output that repeats the same line twelve times is read as noise and closed, and then the validator is useless.
        signature = (current_phase, where, text)
        if signature in seen:
            return
        seen.add(signature)
        problems.append(Problem(current_phase, severe, where, text))

    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        report(True, path.name, "the top level of the scenario must be a mapping")
        return problems, 0

    check_keys(data, SCENARIO_FIELDS, path.name, report)
    phases = data.get("phases")
    if not isinstance(phases, list) or not phases:
        report(True, path.name, "at least one phase is needed under 'phases'")
        return problems, 0

    names_seen: set[str] = set()
    for index, phase in enumerate(phases):
        if not isinstance(phase, dict):
            current_phase = f"phases[{index}]"
            report(True, current_phase, "every phase must be a mapping")
            continue
        current_phase = str(phase.get("name", f"phases[{index}]"))
        if current_phase in names_seen:
            # The phase names end up in the activity log and are the regime labels for Slow Drift: two phases with the same name make it impossible to separate them in the analysis.
            report(False, current_phase, "duplicate phase name: in the activity log the two phases become indistinguishable")
        names_seen.add(current_phase)

        check_keys(phase, PHASE_FIELDS, current_phase, report)
        if "name" not in phase:
            report(True, current_phase, "phase without 'name': load_scenario refuses to load the scenario")
        if "duration_seconds" not in phase:
            report(True, current_phase, "phase without 'duration_seconds': load_scenario refuses to load the scenario")

        for i, sw in enumerate(phase.get("controller_switches") or []):
            if not isinstance(sw, dict):
                report(True, current_phase, f"controller_switches[{i}] must be a mapping")
                continue
            check_keys(sw, SWITCH_FIELDS, f"controller_switches[{i}]", report)
            touched = [str(c) for c in (sw.get("activate") or [])] + \
                      [str(c) for c in (sw.get("deactivate") or [])]
            for ctrl in touched:
                if ctrl in robot.forbidden or any(p in ctrl.lower() for p in ARM_PATTERNS + BASE_PATTERNS):
                    report(False, current_phase, (
                        f"controller_switches[{i}] touches {ctrl}, which governs the base or the arm: "
                        "deactivating it leaves the actuator without control, activating it engages it"
                    ))
                if robot.has_controllers and ctrl not in robot.controllers and not sw.get("optional"):
                    report(True, current_phase, (
                        f"controller_switches[{i}] names {ctrl!r}, which does not exist on this robot. "
                        "With strictness STRICT the switch fails"
                    ))

        for i, tr in enumerate(phase.get("lifecycle_transitions") or []):
            if not isinstance(tr, dict):
                report(True, current_phase, f"lifecycle_transitions[{i}] must be a mapping")
                continue
            check_keys(tr, LIFECYCLE_FIELDS, f"lifecycle_transitions[{i}]", report)
            target = str(tr.get("target", "")).strip().lower()
            if target not in ("configure", "cleanup", "activate", "deactivate", "shutdown"):
                report(True, current_phase, f"lifecycle_transitions[{i}]: target {target!r} unknown, the orchestrator skips it")

        # requires: if a requirement is missing, the phase runs IDLE for its whole length. The timeline stays aligned, but the data of that phase are idle labelled as motion, that is noise in the training set.
        for req in (phase.get("requires") or []):
            req = str(req)
            if req.startswith("/"):
                continue  # topics cannot be checked from here
            if robot.has_controllers and req not in robot.controllers:
                report(False, current_phase, (
                    f"requires {req!r} does not exist on this robot: the phase would run idle for "
                    f"{phase.get('duration_seconds', '?')} s, producing idle labelled as motion"
                ))

        blocks = (
            ("one_shot_publishes", False),
            ("periodic_publishes", True),
        )
        for key, periodic in blocks:
            items = phase.get(key) or []
            if not isinstance(items, list):
                report(True, current_phase, f"{key} must be a list")
                continue
            for i, pub in enumerate(items):
                if not isinstance(pub, dict):
                    report(True, current_phase, f"{key}[{i}] must be a mapping")
                    continue
                examined += 1
                check_publish(pub, robot, periodic, report)

        # A phase in which ALL the publishes are optional and none exists on this robot is the case that motivated this script: it runs, does nothing, and in the data it looks like a motion phase.
        if robot.has_controllers:
            all_pubs = list(phase.get("one_shot_publishes") or []) + list(phase.get("periodic_publishes") or [])
            all_pubs = [p for p in all_pubs if isinstance(p, dict)]
            if all_pubs and all(p.get("optional") for p in all_pubs):
                existing = [p for p in all_pubs if controller_name(str(p.get("topic", ""))) in robot.controllers]
                if not existing:
                    report(True, current_phase, (
                        "all the publishes are optional and none of their controllers exists on this "
                        "robot: the phase runs for its length without commanding anything"
                    ))

    return problems, examined


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------


def print_outcome(path: Path, problems: list[Problem], examined: int) -> tuple[int, int]:
    errors = sum(1 for p in problems if p.severe)
    warnings = len(problems) - errors

    print()
    print(bold(f"=== {path}"))
    if not problems:
        print(f"  {green('OK')}  {examined} publishes checked, no problem")
        return 0, 0

    order: list[str] = []
    for p in problems:
        if p.phase not in order:
            order.append(p.phase)
    for phase in order:
        print(f"  [{phase}]")
        for p in (x for x in problems if x.phase == phase):
            label = red("ERROR") if p.severe else yellow("WARNING")
            print(f"    {label}  {p.where}")
            print(f"            {p.text}")
    print(f"  {examined} publishes checked: "
          f"{red(str(errors) + ' errors') if errors else '0 errors'}, {warnings} warnings")
    return errors, warnings


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="validate_scenario.py",
        description="Checks an orchestrator scenario against the real limits of the robot.",
        epilog="Exit codes: 0 everything passes, 1 problems found, 2 no source of limits.",
    )
    p.add_argument("scenari", type=Path, nargs="+", help="one or more scenario.yaml")
    p.add_argument("--urdf", type=Path, default=None, help="URDF from a file instead of from the robot")
    p.add_argument("--limiti", type=Path, default=None,
                   help="YAML of limits (keys 'giunti' and, optionally, 'controller')")
    p.add_argument("--vivo", action="store_true",
                   help="query the robot even if --urdf or --limiti was passed")
    p.add_argument("--severo", action="store_true",
                   help="fail on warnings too, to use it in an automatic check")
    p.add_argument("--timeout", type=float, default=15.0,
                   help="seconds for every ros2 command (default 15)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        robot = build_robot(args)
    except (OSError, ValueError, yaml.YAMLError, ET.ParseError) as exc:
        print(red(f"Source of the limits not readable: {exc}"), file=sys.stderr)
        return 2

    if not robot.has_limits:
        print(red("No source of limits available: I validate nothing."), file=sys.stderr)
        print("The three possibilities, from the most reliable:", file=sys.stderr)
        print("  1. a live robot, with ROS sourced and /robot_description published", file=sys.stderr)
        print("  2. --urdf robot.urdf", file=sys.stderr)
        print("  3. --limiti configs/robot/limits_tiago.yaml", file=sys.stderr)
        print("Without limits this script cannot say anything useful, and passing everything would be", file=sys.stderr)
        print("worse than not running at all: it would give a safety it does not have.", file=sys.stderr)
        return 2

    print(bold("Source of the limits"))
    for line in robot.provenance:
        print(f"  {line}")
    if not robot.has_controllers:
        print(f"  {yellow('!')} no controller/joints mapping: check 3 "
              "(partial commands rejected) is NOT made.")
        print("    Pass --limiti with the 'controller' key, or launch on a live robot.")

    total_errors = 0
    total_warnings = 0
    for path in args.scenari:
        try:
            problems, examined = validate_scenario(path, robot)
        except (OSError, yaml.YAMLError) as exc:
            print()
            print(bold(f"=== {path}"))
            print(f"    {red('ERROR')}  scenario not readable: {exc}")
            total_errors += 1
            continue
        e, a = print_outcome(path, problems, examined)
        total_errors += e
        total_warnings += a

    how_many = f"{len(args.scenari)} scenario" if len(args.scenari) == 1 else f"{len(args.scenari)} scenarios"
    print()
    if total_errors:
        print(red(f"{total_errors} errors"), f"and {total_warnings} warnings in {how_many}.")
        print("Do not launch the session: what the robot would do is not what is written.")
        return 1
    if total_warnings:
        print(yellow(f"0 errors, {total_warnings} warnings"), f"in {how_many}.")
        print("No blocking error. The warnings are legitimate but fragile choices: look at them once.")
        return 1 if args.severo else 0
    print(green(f"Everything passes: {how_many}, 0 errors, 0 warnings."))
    return 0


if __name__ == "__main__":
    sys.exit(main())
