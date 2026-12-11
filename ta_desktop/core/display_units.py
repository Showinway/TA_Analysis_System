"""Units declared for the current analysis; raw coordinates stay in their input units."""
from contextvars import ContextVar
import re

TIME_TO_PS = {"fs": 0.001, "ps": 1.0, "ns": 1000.0, "μs": 1000000.0}
_units = ContextVar("analysis_units", default=("ps", "信号"))


def set_display_units(time_unit="ps", signal_unit="信号"):
    if time_unit not in TIME_TO_PS:
        raise ValueError(f"未知时间单位：{time_unit}")
    signal_unit = signal_unit if signal_unit not in {"未说明", "其他"} else "信号"
    _units.set((time_unit, signal_unit))


def current_time_unit():
    return _units.get()[0]


def current_signal_unit():
    return _units.get()[1]


def time_text(text):
    return re.sub(r"(?<![\w])ps(?![\w])", lambda _: current_time_unit(), text)


def export_time_units(value):
    """Expose native units in exported field names without changing fit internals."""
    if isinstance(value, dict):
        suffix = {"μs": "us", "fs": "fs", "ns": "ns", "ps": "ps"}[current_time_unit()]
        return {key[:-3] + "_" + suffix if isinstance(key, str) and key.endswith("_ps") else key:
                export_time_units(item) for key, item in value.items()}
    if isinstance(value, list):
        return [export_time_units(item) for item in value]
    return value
