"""Frozen rear-power compatibility rule and non-joining sequence views.

This is a label-based experimental domain filter, not a calibrated sensor
fault detector. It never changes files, split membership, or temperature data.
"""
from dataclasses import asdict, dataclass
from pathlib import Path
import numpy as np

POLICIES = ("split", "off")


@dataclass(frozen=True)
class PowerConflictRule:
    version: int = 1
    threshold_kw: float = 20.0
    eta_min: float = 0.05
    eta_max: float = 0.995

    def __post_init__(self):
        if self.version != 1:
            raise ValueError("Unsupported power-conflict rule version")
        if not np.isfinite([self.threshold_kw, self.eta_min, self.eta_max]).all():
            raise ValueError("Power-conflict parameters must be finite")
        if self.threshold_kw <= 0 or not 0 < self.eta_min < self.eta_max < 1:
            raise ValueError("Invalid power-conflict threshold or efficiency bounds")

    def to_dict(self):
        return asdict(self)


def inspect_power_conflict(sequence, rule):
    s = np.asarray(sequence, dtype=np.float64)
    if s.ndim != 2 or s.shape[1] != 29 or not np.isfinite(s).all():
        raise ValueError("Power-conflict inspection requires finite 29-column rows")
    mechanical = s[:, 11]*s[:, 12]*(2*np.pi/60000)
    low = np.where(mechanical >= 0, mechanical/rule.eta_max, mechanical*rule.eta_max)
    high = np.where(mechanical >= 0, mechanical/rule.eta_min, mechanical*rule.eta_min)
    distance = s[:, 15] - np.clip(s[:, 15], low, high)
    return np.abs(distance) > rule.threshold_kw, distance


def _runs(mask):
    indices = np.flatnonzero(mask)
    return [] if not len(indices) else np.split(indices, np.flatnonzero(np.diff(indices) != 1)+1)


def build_power_sequences(sequences, root, policy="off", rule=None, source_of=None):
    """Return contiguous views, audit counts, and source/offset metadata.

    All rows in a retained segment must pass, including its final state row.
    A segment has >=2 rows and uses its own initial SOC and energy origin.
    Virtual paths identify segments in reports; no CSV is written there.
    source_of maps row-continuity pieces to their CSV so file counts stay per CSV.
    """
    if policy not in POLICIES:
        raise ValueError("Unknown power-conflict policy")
    root = Path(root)
    rule = rule or PowerConflictRule()
    origin = (lambda path: source_of[path]) if source_of is not None else (lambda path: path)
    views, metadata, affected = {}, {}, []
    rows = points = flagged = flagged_points = singletons = 0
    retained_sources = set()
    for path, sequence in sequences.items():
        relative = Path(path).relative_to(root)
        observed, distance = inspect_power_conflict(sequence, rule)
        bad = observed if policy == "split" else np.zeros(len(sequence), bool)
        rows += len(sequence); points += len(sequence)-1
        flagged += int(bad.sum()); flagged_points += int(bad[:-1].sum())
        if bad.any():
            affected.append({"file": relative.as_posix(),
                             "source_file": source_of[path] if source_of is not None else relative.as_posix(),
                             "flagged_rows": int(bad.sum()),
                             "flagged_power_points": int(bad[:-1].sum()),
                             "max_conflict_kw": float(np.abs(distance).max()),
                             "flagged_csv_line_ranges": [[int(r[0])+2, int(r[-1])+2] for r in _runs(bad)]})
        for run in _runs(~bad):
            if len(run) < 2:
                singletons += len(run)
                continue
            start, stop = int(run[0]), int(run[-1])+1
            key = path if not bad.any() else root / "__power_segments__" / relative.parent / (
                f"{relative.stem}__rows_{start+1}_{stop}.csv")
            if key in views:
                raise ValueError("Duplicate power-segment identifier")
            views[key] = sequence[start:stop]
            metadata[key] = {"source_file": relative.as_posix(), "start_index": start, "stop_index": stop,
                             "csv_line_start": start+2, "csv_line_end": stop+1,
                             "rows": stop-start, "power_steps": stop-start-1,
                             "start_time": float(sequence[start, 0]), "end_time": float(sequence[stop-1, 0])}
            retained_sources.add(origin(path))
    if not views:
        raise ValueError("No >=2-row power segments remain after power-conflict filtering")
    kept_points = sum(len(s)-1 for s in views.values())
    files = len({origin(path) for path in sequences})
    audit = {"policy": policy, "rule": rule.to_dict(), "source_files": files, "input_sequences": len(sequences),
             "source_rows": rows, "source_power_points": points,
             "affected_files": len(affected), "flagged_rows": flagged, "flagged_power_points": flagged_points,
             "power_source_files_retained": len(retained_sources), "power_segments": len(views),
             "power_rows_retained": sum(len(s) for s in views.values()), "power_points_retained": kept_points,
             "isolated_valid_rows_not_used_for_power": singletons,
             "additional_boundary_power_points_removed": points-flagged_points-kept_points,
             "power_point_coverage": kept_points/points,
             "temperature_files_retained": files, "affected": affected,
             "meaning": "model-compatibility candidate filter; invalid measurements not confirmed",
             "scope": "power/energy/SOC only; temperature retains pre-conflict sequences",
             "time_note": "original file order/time values preserved; true acquisition timing remains unverified"}
    return views, audit, metadata


def slice_efficiencies(efficiencies, metadata, root):
    return {path: efficiencies[Path(root)/entry["source_file"]][entry["start_index"]:entry["stop_index"]-1]
            for path, entry in metadata.items()}


def rule_from_run_config(config):
    saved = config.get("power_conflict")
    physics = config.get("physics", {})
    if saved is None:
        return "off", PowerConflictRule(eta_min=physics.get("eta_min", .05), eta_max=physics.get("eta_max", .995))
    if saved["policy"] not in POLICIES:
        raise ValueError("Unsupported saved power-conflict policy")
    rule = PowerConflictRule(**saved["rule"])
    if rule.eta_min != physics.get("eta_min", .05) or rule.eta_max != physics.get("eta_max", .995):
        raise ValueError("Power-conflict and physical efficiency bounds differ")
    return saved["policy"], rule
