"""Detect sustained stationary electrical inflow, not confirmed charger status.

The available CSVs have no charging-state signal. This rule describes an
operating condition outside the shaft-efficiency driving model. Negative power
while moving is deliberately retained. Run length counts records, not seconds:
the original acquisition timestamps have not been recovered.
"""
from dataclasses import asdict, dataclass
import numpy as np

POLICIES = ("report-only", "exclude-files")


@dataclass(frozen=True)
class StationaryInflowRule:
    version: int = 1
    speed_limit_kmh: float = 0.1
    rpm_limit: float = 1.0
    negative_power_threshold_kw: float = 5.0
    minimum_run_rows: int = 3
    min_pack_voltage: float = 100.0
    current_sign: int = 1

    def __post_init__(self):
        if self.version != 1 or self.current_sign not in (-1, 1):
            raise ValueError("Unsupported stationary-inflow rule version/current sign")
        if not isinstance(self.minimum_run_rows, int) or self.minimum_run_rows < 1:
            raise ValueError("minimum_run_rows must be a positive integer")
        for name in ("speed_limit_kmh", "rpm_limit", "negative_power_threshold_kw", "min_pack_voltage"):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")

    def to_dict(self):
        return asdict(self)


def inspect_stationary_inflow(sequence, rule=None):
    """Return point candidates and sustained runs without modifying the input."""
    rule = rule or StationaryInflowRule()
    s = np.asarray(sequence, dtype=np.float64)
    if s.ndim != 2 or s.shape[1] != 29:
        raise ValueError("Expected 29-column powertrain rows")
    pack = rule.current_sign * s[:, 3] * s[:, 4] / 1000
    drive = s[:, 10] + s[:, 15]
    finite = np.isfinite(s[:, [0, 1, 3, 4, 6, 11, 10, 15]]).all(axis=1)
    candidate = (finite & (s[:, 3] >= rule.min_pack_voltage)
                 & (np.abs(s[:, 1]) < rule.speed_limit_kmh)
                 & (np.abs(s[:, [6, 11]]) < rule.rpm_limit).all(axis=1)
                 & (pack < -rule.negative_power_threshold_kw)
                 & (drive < -rule.negative_power_threshold_kw))
    sustained = np.zeros(len(s), dtype=bool)
    indices = np.flatnonzero(candidate)
    episodes = []
    if len(indices):
        # Do not join rows separated by driving, missing values or a local ts gap.
        breaks = (np.diff(indices) != 1) | (np.diff(s[indices, 0]) != 1)
        for run in np.split(indices, np.flatnonzero(breaks) + 1):
            if len(run) < rule.minimum_run_rows:
                continue
            sustained[run] = True
            start, end = int(run[0]), int(run[-1])
            episodes.append({
                "start_index": start, "end_index_inclusive": end,
                "csv_line_start": start + 2, "csv_line_end": end + 2,
                "rows": len(run), "local_ts_start": float(s[start, 0]),
                "local_ts_end": float(s[end, 0]),
                "pack_kw_min": float(pack[run].min()), "pack_kw_max": float(pack[run].max()),
                "drive_kw_min": float(drive[run].min()), "drive_kw_max": float(drive[run].max()),
            })
    details = {
        "classification": "suspected_stationary_inflow" if episodes else "not_sustained",
        "confirmed_charging": False,
        "candidate_rows": int(candidate.sum()), "sustained_rows": int(sustained.sum()),
        "episodes": episodes,
    }
    return candidate, sustained, details


def rule_from_run_config(config):
    """Keep old runs' evaluation data unchanged; new runs reuse frozen rules."""
    saved = config.get("stationary_inflow")
    if saved is None:
        arguments = config.get("arguments", {})
        physics = config.get("physics", {})
        return "report-only", StationaryInflowRule(
            current_sign=physics.get("current_sign", arguments.get("current_sign", 1)),
            min_pack_voltage=arguments.get("min_pack_voltage", 100.0))
    if saved["policy"] not in POLICIES:
        raise ValueError("Unsupported saved stationary-inflow policy")
    return saved["policy"], StationaryInflowRule(**saved["rule"])
