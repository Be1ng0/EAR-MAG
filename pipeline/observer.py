"""Optional per-execution instrumentation. CLI runs take the direct path."""

from contextvars import ContextVar
from functools import wraps

observer = ContextVar("ear_mag_observer", default=None)


def stage(name):
    def decorate(fn):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            scope = observer.get()
            if scope is None:
                return fn(*args, **kwargs)
            return scope.step(name, lambda: fn(*args, **kwargs))

        return wrapped

    return decorate


def note(key, value):
    scope = observer.get()
    if scope is not None:
        scope.record(key, value)
