"""rclpy_tracing: makes rclpy nodes emit the same ros2:* tracepoints that rclcpp emits for callbacks.

A single file, standard library only. At module level it imports only os and sys: ctypes, threading, weakref,
inspect and importlib.machinery are loaded only in the processes that import rclpy.node and rclpy.executors.

How it works (rclpy 3.3.16, ROS 2 Humble):
  install()                 reads the gate (flag file ~/.rclpy_tracing_on or RCLPY_TRACING=1) and puts a finder
                            on sys.meta_path that waits for rclpy.node and rclpy.executors; nothing else.
  _patch_node               wraps Node.create_subscription, create_timer, create_service (and create_publisher with
                            reemit>0): on return it emits rclcpp_subscription_init, rclcpp_*_callback_added,
                            rclcpp_timer_link_node, rclcpp_callback_register with the real rcl handles
                            (entity.handle.pointer) and one token per entity (callback field).
  _patch_executors          two levels: Executor._execute_subscription/_timer/_service (level a, knows the
                            entity, leaves the token in a thread-local) and rclpy.executors.await_or_execute
                            (level b, wraps exactly the user call: callback_start before, callback_end
                            in the finally, before send_response for services).
  Emission                  ctypes.PyDLL("libtracetools.so", RTLD_NOLOAD): the same copy that librcl has already
                            mapped, same ros2 provider, same ros_trace_* functions that the rclcpp TRACEPOINT
                            macro calls. No new library, no thread, no open file.
  _disarm                   at our first error it restores the originals, one line on stderr, once.

Switches: ~/.rclpy_tracing_on (key=value lines: slots=1|lazy, reemit=<s>, log=0|1, symbol=1|0,
skip_node_prefix=a_,b_), RCLPY_TRACING=1 switches it on without the flag file, RCLPY_TRACING=0 switches the process
off, RCLPY_TRACING_<KEY> wins over the file, RCLPY_TRACING_DEBUG=1 copies the log to stderr.
Command line: python3 -m rclpy_tracing --check | --pid N
"""
import os
import sys

__version__ = "2.0.0"

_FLAG_FILE = "~/.rclpy_tracing_on"
_TARGETS = ("rclpy.node", "rclpy.executors")
_DEFAULTS = {"slots": "1", "reemit": 0.0, "log": 0, "symbol": 1,
             "skip_node_prefix": ["collector_", "_ros2cli"]}
_state = {"installed": False, "config": None,
          "library": None,           # None = never tried, False = missing or silent, _Lib = ready
          "library_reason": None,
          "patch": set(), "originals": [], "disarmed": None, "log_dir": None,
          "counters": {"sub": 0, "timer": 0, "srv": 0, "pub": 0, "timer_without_callback": 0,
                       "skipped_nodes": 0, "passthrough": 0, "slot_extra": 0, "reemits": 0}}
_lock = None       # threading.Lock, created in _patch_module (threading is not imported at module level)
_tl = None         # thread-local with the pending attribute, created in _patch_executors
_SKIP = object()
_registry = {}     # id(node) -> _NodeEntry, only with reemit>0


# ----------------------------------------------------------------------------- configuration and log

def _apply(cfg, k, v):
    """Apply key=value to cfg. Invalid values are ignored, never an exception."""
    try:
        v = str(v).strip()
        if k == "slots":
            if v in ("1", "lazy"):
                cfg["slots"] = v
        elif k == "reemit":
            f = float(v)
            if f >= 0:
                cfg["reemit"] = f
        elif k in ("log", "symbol"):
            if v in ("0", "1"):
                cfg[k] = int(v)
        elif k == "skip_node_prefix":
            cfg["skip_node_prefix"] = [p.strip() for p in v.split(",") if p.strip()]
    except Exception:
        pass


def _read_config():
    """None = gate closed. Otherwise the configuration dictionary."""
    e = os.environ.get("RCLPY_TRACING")
    if e == "0":
        return None
    text = ""
    try:
        with open(os.path.expanduser(_FLAG_FILE), encoding="utf-8", errors="replace") as f:
            text = f.read(4096)                           # a non UTF-8 byte must not switch everything off silently
    except OSError:
        if e != "1":
            return None
    cfg = dict(_DEFAULTS)
    cfg["skip_node_prefix"] = list(cfg["skip_node_prefix"])
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if "=" not in line:
            continue
        k, v = (s.strip() for s in line.split("=", 1))
        _apply(cfg, k, v)
    for k in ("slots", "reemit", "log", "symbol", "skip_node_prefix"):
        v = os.environ.get("RCLPY_TRACING_" + k.upper())
        if v is not None:
            _apply(cfg, k, v)
    return cfg


def _log(msg):
    cfg = _state["config"]
    if cfg and cfg.get("log"):
        try:
            import time
            if _state["log_dir"] is None:
                d = os.path.expanduser("~/.rclpy_tracing/log")
                os.makedirs(d, exist_ok=True)
                _state["log_dir"] = d
            with open(os.path.join(_state["log_dir"], "%d.txt" % os.getpid()), "a") as f:
                f.write("%.3f %s\n" % (time.time(), msg))
        except Exception:
            pass
    if os.environ.get("RCLPY_TRACING_DEBUG") == "1":
        try:
            sys.stderr.write("[rclpy_tracing %d] %s\n" % (os.getpid(), msg))
        except Exception:
            pass


def _count(name):
    _state["counters"][name] += 1
    return False


# ----------------------------------------------------------------------------- install and finder

def install():
    """Idempotent. Called by the .pth before any import of rclpy, or by hand."""
    try:
        if _state["installed"]:
            return True
        cfg = _read_config()
        if cfg is None:
            return False
        _state["config"] = cfg
        _state["installed"] = True
        for name in _TARGETS:                        # rclpy already imported (install called by hand): direct patch
            if name in sys.modules:
                _patch_module(name, sys.modules[name])
        remaining = [n for n in _TARGETS if n not in _state["patch"]]
        if remaining:
            sys.meta_path.insert(0, _Finder(remaining))
        os.register_at_fork(after_in_child=_after_fork)
        _log("install: config=%r" % (cfg,))
        return True
    except Exception as e:
        _log("install failed: %r" % (e,))
        return False


def _after_fork():
    # The child disarms ONLY if the patch was already active: a child born before
    # any import of rclpy (multiprocessing with the fork start method) has its own
    # vpid and must be able to trace on its own.
    if _state.get("patch"):
        _disarm("fork", silent=True)


class _Finder:
    """No base class: importlib.abc costs 6-8 ms per start-up. It intercepts only the two target modules."""

    def __init__(self, remaining):
        self._remaining = set(remaining)

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in self._remaining:
            return None
        from importlib.machinery import PathFinder
        spec = PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None:
            return None
        loader = spec.loader
        o_exec = loader.exec_module

        def exec_module(module, _o=o_exec, _n=fullname):
            _o(module)
            try:
                _patch_module(_n, module)
            except Exception as e:
                _disarm("patch of %s: %r" % (_n, e))
            self._remaining.discard(_n)
            if not self._remaining:
                try:
                    sys.meta_path.remove(self)
                except ValueError:
                    pass
        loader.exec_module = exec_module              # the loader is per spec: this touches only this module
        return spec


def _patch_module(name, module):
    global _lock
    if _state["disarmed"]:
        return
    if _lock is None:
        import threading
        _lock = threading.Lock()
    _state["patch"].add(name)
    if name == "rclpy.node":
        _patch_node(module)
    else:
        _patch_executors(module)


# ----------------------------------------------------------------------------- library and ctypes signatures

class _Lib:
    __slots__ = ("tt", "rcl", "start", "end", "sub_init", "sub_cb_added", "timer_link", "timer_cb_added",
                 "srv_cb_added", "register", "node_init", "pub_init", "subscr_init",
                 "node_rmw", "sub_rmw", "pub_rmw", "FALSE")


def _library():
    """libtracetools.so already mapped by librcl, opened by soname with RTLD_NOLOAD. None if missing or silent."""
    if _state["library"] is not None:
        return _state["library"] or None
    import ctypes
    from ctypes import c_void_p, c_bool, c_char_p, c_size_t
    try:
        tt = ctypes.PyDLL("libtracetools.so", mode=os.RTLD_NOW | os.RTLD_NOLOAD)
    except OSError:
        _state["library"] = False
        _state["library_reason"] = "not mapped"
        _log("libtracetools not mapped")
        return None
    tt.ros_trace_compile_status.argtypes = []
    tt.ros_trace_compile_status.restype = c_bool
    if not tt.ros_trace_compile_status():
        _state["library"] = False
        _state["library_reason"] = "silent (compile_status False)"
        _log("libtracetools silent (compile_status False)")
        return None
    L = _Lib()
    L.tt = tt
    L.rcl = None
    L.FALSE = c_bool(False)

    def f(name, argtypes):
        fn = getattr(tt, name)
        fn.argtypes = argtypes
        fn.restype = None
        return fn
    L.start = f("ros_trace_callback_start", [c_void_p, c_bool])
    L.end = f("ros_trace_callback_end", [c_void_p])
    L.sub_init = f("ros_trace_rclcpp_subscription_init", [c_void_p, c_void_p])
    L.sub_cb_added = f("ros_trace_rclcpp_subscription_callback_added", [c_void_p, c_void_p])
    L.timer_link = f("ros_trace_rclcpp_timer_link_node", [c_void_p, c_void_p])
    L.timer_cb_added = f("ros_trace_rclcpp_timer_callback_added", [c_void_p, c_void_p])
    L.srv_cb_added = f("ros_trace_rclcpp_service_callback_added", [c_void_p, c_void_p])
    L.register = f("ros_trace_rclcpp_callback_register", [c_void_p, c_char_p])
    L.node_init = L.pub_init = L.subscr_init = L.node_rmw = L.sub_rmw = L.pub_rmw = None
    if _state["config"]["reemit"] > 0:
        L.node_init = f("ros_trace_rcl_node_init", [c_void_p, c_void_p, c_char_p, c_char_p])
        L.pub_init = f("ros_trace_rcl_publisher_init", [c_void_p, c_void_p, c_void_p, c_char_p, c_size_t])
        L.subscr_init = f("ros_trace_rcl_subscription_init", [c_void_p, c_void_p, c_void_p, c_char_p, c_size_t])
        rcl = ctypes.PyDLL("librcl.so", mode=os.RTLD_NOW | os.RTLD_NOLOAD)
        for attr, name in (("node_rmw", "rcl_node_get_rmw_handle"),
                           ("sub_rmw", "rcl_subscription_get_rmw_handle"),
                           ("pub_rmw", "rcl_publisher_get_rmw_handle")):
            g = getattr(rcl, name)
            g.argtypes = [c_void_p]
            g.restype = c_void_p            # None for NULL, normalized to 0 by whoever reads it
            setattr(L, attr, g)
        L.rcl = rcl
    _state["library"] = L
    _state["library_reason"] = "ready"
    return L


# ----------------------------------------------------------------------------- callback identity and slots

def _new_token():
    """A c_void_p whose value is its own address: unique among live objects, stable, non-null,
    kept alive by the entity. The callback field of the events is id(token)."""
    import ctypes
    t = ctypes.c_void_p()
    t.value = id(t)
    return t


class _Slots:
    """Only with slots=lazy: one token per in-flight invocation of the same entity."""
    __slots__ = ("free", "all_tokens", "kind", "handle", "sub_id")

    def __init__(self, first, kind, handle, sub_id):
        self.free = [first]
        self.all_tokens = [first]
        self.kind = kind
        self.handle = handle
        self.sub_id = sub_id

    def acquire(self):
        try:
            return self.free.pop()                    # one bytecode, atomic under the GIL
        except IndexError:
            return self._new()

    def release(self, tok):
        self.free.append(tok)

    def _new(self):
        with _lock:
            tok = _new_token()
            self.all_tokens.append(tok)
            _state["counters"]["slot_extra"] += 1
            L = _state["library"]
            if self.kind == "sub":
                L.sub_cb_added(self.sub_id, tok)
            elif self.kind == "timer":
                L.timer_cb_added(self.handle, tok)
            else:
                L.srv_cb_added(self.handle, tok)
            return tok


# ----------------------------------------------------------------------------- registration at creation

def _symbol(cb):
    try:
        f = getattr(cb, "func", cb)                   # functools.partial
        m = getattr(f, "__module__", None) or type(f).__module__
        q = getattr(f, "__qualname__", None) or type(f).__qualname__
        s = "%s.%s" % (m, q)
    except Exception:
        s = repr(type(cb))
    return s.encode("utf-8", "replace")[:255]


class _NodeEntry:
    __slots__ = ("ref", "handle", "rmw", "name", "ns", "entities", "__weakref__")


class _Entry:
    __slots__ = ("kind", "handle", "rmw", "topic", "depth", "sub_id", "tokens")


def _node_entry(node, L, cfg):
    node_entry = getattr(node, "_rclpy_tracing_node", None)
    if node_entry is not None:
        return None if node_entry is _SKIP else node_entry
    name = node.get_name()
    ns = node.get_namespace()
    if any(name.startswith(p) for p in cfg["skip_node_prefix"]):
        node._rclpy_tracing_node = _SKIP
        _state["counters"]["skipped_nodes"] += 1
        _log("node skipped: %s" % name)
        return None
    node_entry = _NodeEntry()
    node_entry.name = name.encode()
    node_entry.ns = ns.encode()
    node_entry.rmw = 0
    node_entry.entities = None
    node_entry.ref = None
    with node.handle:
        node_entry.handle = node.handle.pointer           # = node_handle of rcl_node_init
    if cfg["reemit"] > 0:
        import weakref
        with node.handle:
            node_entry.rmw = L.node_rmw(node_entry.handle) or 0
        node_entry.entities = weakref.WeakSet()
        key = id(node)
        node_entry.ref = weakref.ref(node, lambda _r, _k=key: _registry.pop(_k, None))
        _registry[key] = node_entry
    node._rclpy_tracing_node = node_entry
    return node_entry


def _register(kind, ent, node):
    L = _state["library"]
    cfg = _state["config"]
    node_entry = _node_entry(node, L, cfg)
    if node_entry is None:
        return
    _state["counters"][kind] += 1
    tok = None
    sub_id = 0
    with ent.handle:
        h = ent.handle.pointer                            # = *_handle of rcl_*_init
    if kind != "pub":
        tok = _new_token()
    if kind == "sub":
        sub_id = id(ent)
        L.sub_init(h, sub_id)                             # rclcpp order: init, then callback_added
        L.sub_cb_added(sub_id, tok)
        if cfg["symbol"]:
            L.register(tok, _symbol(ent.callback))
    elif kind == "timer":
        L.timer_link(h, node_entry.handle)                # link BEFORE callback_added: README, Deviations from rclcpp
        L.timer_cb_added(h, tok)
        if cfg["symbol"]:
            L.register(tok, _symbol(ent.callback))
    elif kind == "srv":
        L.srv_cb_added(h, tok)
        if cfg["symbol"]:
            L.register(tok, _symbol(ent.callback))
    entry = None
    if cfg["reemit"] > 0:
        entry = _Entry()
        entry.kind = kind
        entry.handle = h
        entry.sub_id = sub_id
        entry.rmw = 0
        entry.topic = b""
        entry.depth = 0
        entry.tokens = [tok] if tok is not None else []
        if kind in ("sub", "pub"):
            with ent.handle:                              # read ONCE, never touched again
                entry.rmw = (L.sub_rmw if kind == "sub" else L.pub_rmw)(h) or 0
            entry.topic = ent.topic_name.encode()
            entry.depth = int(ent.qos_profile.depth)
        ent._rclpy_tracing_entry = entry
        node_entry.entities.add(ent)
    if tok is not None:                                   # attribute set LAST: from here on the hot path traces
        ent._rclpy_tracing_cb = tok if cfg["slots"] == "1" else _Slots(tok, kind, h, sub_id)
        if entry is not None and cfg["slots"] != "1":
            entry.tokens = ent._rclpy_tracing_cb.all_tokens


def _patch_node(mod):
    Node = mod.Node
    if getattr(Node, "_rclpy_tracing_patched", False):
        return
    L = _library()
    if L is None:
        return
    cfg = _state["config"]

    def wrap(name, kind, condition=None):
        orig = getattr(Node, name)

        def wrapper(self, *a, **k):
            ent = orig(self, *a, **k)
            try:
                if condition is None or condition(ent):
                    _register(kind, ent, self)
            except Exception as e:
                _disarm("registration of %s: %r" % (kind, e))
            return ent                                    # the entity always comes back intact
        wrapper.__wrapped__ = orig
        wrapper.__name__ = name
        wrapper.__qualname__ = getattr(orig, "__qualname__", name)
        wrapper.__doc__ = getattr(orig, "__doc__", None)
        _state["originals"].append((Node, name, orig))
        setattr(Node, name, wrapper)

    wrap("create_subscription", "sub")                    # node.py:1323
    wrap("create_timer", "timer",                         # node.py:1487; Rate creates its timer with a None callback
         lambda t: t.callback is not None or _count("timer_without_callback"))
    wrap("create_service", "srv")                         # node.py:1443
    if cfg["reemit"] > 0:
        wrap("create_publisher", "pub")                   # node.py:1249, registry only, no event
    Node._rclpy_tracing_patched = True
    _log("Node wrapped")


# ----------------------------------------------------------------------------- executor patch, two levels

def _make_execute(orig, lazy, reemit):
    async def wrapper(self, ent, arg):
        ident = getattr(ent, "_rclpy_tracing_cb", None)
        if ident is None:                                 # Rate, skipped nodes, entities born before the patch
            return await orig(self, ent, arg)
        if reemit is not None:
            reemit()                                      # link events BEFORE callback_start
        tok = ident.acquire() if lazy else ident
        _tl.pending = tok
        try:
            return await orig(self, ent, arg)
        finally:
            if _tl.pending is tok:                        # orig did not call await_or_execute
                _tl.pending = None
            if lazy:
                ident.release(tok)
    wrapper.__wrapped__ = orig
    wrapper.__name__ = orig.__name__
    wrapper.__qualname__ = getattr(orig, "__qualname__", orig.__name__)
    return wrapper


def _make_await(orig, start, end, FALSE):
    async def await_or_execute(callback, *args):
        tok = _tl.pending
        if tok is None:                                   # guard condition, waitable, actions, Rate: no event
            return await orig(callback, *args)
        _tl.pending = None
        try:
            start(tok, FALSE)
        except Exception as e:
            _disarm("callback_start: %r" % (e,))
            return await orig(callback, *args)
        finished = True
        try:
            return await orig(callback, *args)            # the user callback; its exception passes through intact
        except GeneratorExit:
            finished = False                              # coroutine closed without finishing (executor shut down, GC): no end, as in rclcpp
            raise
        finally:
            if finished:
                try:
                    end(tok)
                except Exception as e:
                    _disarm("callback_end: %r" % (e,))
    await_or_execute.__wrapped__ = orig
    return await_or_execute


def _patch_executors(mod):
    global _tl
    Ex = mod.Executor
    if getattr(Ex, "_rclpy_tracing_patched", False):
        return
    L = _library()
    if L is None:
        return
    import inspect                                        # already imported by rclpy.executors
    import threading
    names = ("_execute_subscription", "_execute_timer", "_execute_service")
    for n in names:
        f = getattr(Ex, n, None)
        if f is None or not inspect.iscoroutinefunction(f) or len(inspect.signature(f).parameters) != 3:
            _disarm("unexpected signature of Executor.%s" % n)  # all or nothing: also restores Node.create_*
            return
    if not inspect.iscoroutinefunction(getattr(mod, "await_or_execute", None)):
        _disarm("unexpected await_or_execute")
        return
    cfg = _state["config"]
    _tl = type("_Local", (threading.local,), {"pending": None})()      # class attribute: never AttributeError
    reemit = _make_reemit(cfg["reemit"]) if cfg["reemit"] > 0 else None
    for n in names:
        orig = getattr(Ex, n)
        _state["originals"].append((Ex, n, orig))
        setattr(Ex, n, _make_execute(orig, cfg["slots"] != "1", reemit))
    orig_aoe = mod.await_or_execute
    _state["originals"].append((mod, "await_or_execute", orig_aoe))
    mod.await_or_execute = _make_await(orig_aoe, L.start, L.end, L.FALSE)
    Ex._rclpy_tracing_patched = True
    _log("Executor wrapped")


# ----------------------------------------------------------------------------- re-emission (reemit>0)

def _make_reemit(period):
    from time import monotonic
    next_at = [monotonic() + period]

    def reemit():
        now = monotonic()
        if now < next_at[0]:
            return                                        # common case: one C call and one comparison
        if not _lock.acquire(blocking=False):
            return                                        # another thread is already emitting
        try:
            next_at[0] = now + period
            _reemit_all()
            _state["counters"]["reemits"] += 1
        except Exception as e:
            _disarm("reemit: %r" % (e,))
        finally:
            _lock.release()
    return reemit


def _reemit_all():
    L = _state["library"]
    for node_entry in list(_registry.values()):
        node = node_entry.ref()
        if node is None or node.handle.pointer == 0:
            continue
        L.node_init(node_entry.handle, node_entry.rmw, node_entry.name, node_entry.ns)  # BEFORE everything: node_handle_map
        for ent in list(node_entry.entities):             # WeakSet: live entities only
            entry = getattr(ent, "_rclpy_tracing_entry", None)
            if entry is None or ent.handle.pointer == 0:  # destroyed: pointer 0x0
                continue
            if entry.kind == "pub":
                L.pub_init(entry.handle, node_entry.handle, entry.rmw, entry.topic, entry.depth)
            elif entry.kind == "sub":
                L.subscr_init(entry.handle, node_entry.handle, entry.rmw, entry.topic, entry.depth)
                L.sub_init(entry.handle, entry.sub_id)
                for tok in entry.tokens:
                    L.sub_cb_added(entry.sub_id, tok)
            elif entry.kind == "timer":
                L.timer_link(entry.handle, node_entry.handle)
                for tok in entry.tokens:
                    L.timer_cb_added(entry.handle, tok)
            else:
                for tok in entry.tokens:
                    L.srv_cb_added(entry.handle, tok)


# ----------------------------------------------------------------------------- disarm, state, main

def _disarm(reason, silent=False):
    if _state["disarmed"]:
        return
    _state["disarmed"] = reason
    for obj, name, orig in _state["originals"]:
        try:
            setattr(obj, name, orig)                      # frames in flight finish with their own closures
        except Exception:
            pass
    _state["originals"] = []
    if not silent:
        try:
            sys.stderr.write("[rclpy_tracing] disarmed: %s\n" % reason)
        except Exception:
            pass
    _log("disarmed: %s" % reason)


def _tracetools_maps(pid="self"):
    lines = []
    try:
        with open("/proc/%s/maps" % pid) as f:
            for r in f:
                if "libtracetools" in r:
                    lines.append(r.rstrip("\n"))
    except OSError:
        pass
    return lines


def state():
    """Snapshot of the state of the module in this process."""
    L = _state["library"]
    executable = [r for r in _tracetools_maps() if " r-xp " in r]
    lib = {"ready": bool(L), "reason": _state["library_reason"],
           "executable_maps": len(executable),
           "path": executable[0].split()[-1] if executable else None}
    if L:
        try:
            lib["compile_status"] = bool(L.tt.ros_trace_compile_status())
        except Exception:
            lib["compile_status"] = None
    d = {"version": __version__, "installed": _state["installed"], "config": _state["config"],
         "library": lib, "patch": sorted(_state["patch"]), "disarmed": _state["disarmed"],
         "counters": dict(_state["counters"]), "node_registry": len(_registry)}
    if "rclpy.node" in sys.modules:
        Node = sys.modules["rclpy.node"].Node
        d["node_wrapped"] = hasattr(Node.create_subscription, "__wrapped__")
    if "rclpy.executors" in sys.modules:
        ex = sys.modules["rclpy.executors"]
        d["executor_wrapped"] = hasattr(ex.Executor._execute_timer, "__wrapped__")
        d["await_or_execute_wrapped"] = hasattr(ex.await_or_execute, "__wrapped__")
    try:
        with open("/opt/ros/humble/share/rclpy/package.xml") as f:
            for r in f:
                if "<version>" in r:
                    d["rclpy_version"] = r.strip().replace("<version>", "").replace("</version>", "")
                    break
    except OSError:
        pass
    return d


def _main(argv):
    import json
    if "--pid" in argv:
        pid = argv[argv.index("--pid") + 1]
        out = {"pid": pid}
        try:
            with open("/proc/%s/cmdline" % pid, "rb") as f:
                cmd = f.read().split(b"\0")
            out["cmdline"] = [c.decode("utf-8", "replace") for c in cmd if c]
            out["flag_s_or_I"] = any(c in (b"-s", b"-I") for c in cmd)
        except OSError as e:
            out["cmdline_error"] = str(e)
        try:
            with open("/proc/%s/environ" % pid, "rb") as f:
                env = dict(kv.split(b"=", 1) for kv in f.read().split(b"\0") if b"=" in kv)
            out["environ"] = {k: env.get(k.encode(), b"").decode("utf-8", "replace")
                              for k in ("HOME", "PYTHONNOUSERSITE", "PYTHONPATH", "RCLPY_TRACING")
                              if k.encode() in env}
        except OSError as e:
            out["environ_error"] = str(e)
        maps = _tracetools_maps(pid)
        out["libtracetools_executable_maps"] = [r.split()[-1] for r in maps if " r-xp " in r]
        try:
            with open("/proc/%s/status" % pid) as f:
                for r in f:
                    if r.startswith("Uid:"):
                        out["uid"] = r.split()[1]
        except OSError:
            pass
        print(json.dumps(out, indent=1))
        return 0
    if "--check" in argv:
        import site
        out = {"ENABLE_USER_SITE": site.ENABLE_USER_SITE,
               "user_site": site.getusersitepackages(),
               "user_site_in_sys_path": site.getusersitepackages() in sys.path,
               "config": _read_config()}
        m = sys.modules.get("rclpy_tracing")             # the instance imported by the .pth, if the gate is open
        out["imported_by_pth"] = m is not None
        try:
            import rclpy.node  # noqa: F401
            import rclpy.executors  # noqa: F401
            st = (m.state() if m is not None else state())
            out["state"] = st
        except ImportError as e:
            out["rclpy"] = "not importable: %s" % e
        print(json.dumps(out, indent=1, default=str))
        return 0
    print("usage: python3 -m rclpy_tracing --check | --pid N")
    return 2


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
