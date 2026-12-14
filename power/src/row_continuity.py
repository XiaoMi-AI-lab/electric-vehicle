"""Cut CSV windows where consecutive rows are not adjacent original records.

Each CSV's ts column is renumbered 1..N, so it cannot reveal splices; the
original record number row_num can. A row repeating the previous record (same
row_num, all 28 model signals equal) is dropped. A new piece starts after a
backward row_num step, a repeated row_num with different signals, or a forward
jump above the configured limit. Smaller jumps stay joined because the true
acquisition interval is unknown; ts spacing stays 1 s (ts is renumbered inside
a piece only where a repeat was dropped). CSVs, file lists and split
membership are never modified.
"""
import csv
from dataclasses import asdict, dataclass
from pathlib import Path
import numpy as np
import pandas as pd

POLICIES = ("split", "off")
CUT_REASONS = ("backward_row_num", "repeated_row_num_different_signals", "forward_gap")
PIECE_FOLDER = "__row_pieces__"


@dataclass(frozen=True)
class RowContinuityRule:
    version: int = 1
    max_forward_gap_rows: int = 10

    def __post_init__(self):
        if self.version != 1:
            raise ValueError("Unsupported row-continuity rule version")
        if not isinstance(self.max_forward_gap_rows, int) or self.max_forward_gap_rows < 1:
            raise ValueError("max_forward_gap_rows must be a positive integer")

    def to_dict(self):
        return asdict(self)


def _number(value):
    value = float(value)
    return int(value) if value.is_integer() else value


def read_row_ids(paths):
    """Original record numbers of each CSV, in file order."""
    result = {}
    for path in paths:
        try:
            ids = pd.read_csv(path, usecols=["row_num"])["row_num"].to_numpy(dtype=np.float64)
        except ValueError as exc:
            raise ValueError(f"{Path(path).name}: row-continuity splitting needs a numeric row_num column") from exc
        if not np.isfinite(ids).all():
            raise ValueError(f"{Path(path).name}: row_num contains missing values")
        result[path] = ids
    return result


def inspect_row_continuity(sequence, row_ids, rule=None):
    """Return original row indices per piece, why each piece starts, and counts."""
    rule = rule or RowContinuityRule()
    s = np.asarray(sequence)
    ids = np.asarray(row_ids, dtype=np.float64)
    if s.ndim != 2 or s.shape[1] != 29 or ids.shape != (len(s),) or not np.isfinite(ids).all():
        raise ValueError("Expected 29-column rows aligned with finite row_num values")
    # ts (column 0) is renumbered per CSV, so it is excluded from the repeat test.
    repeated = (np.diff(ids) == 0) & (s[1:, 1:] == s[:-1, 1:]).all(axis=1)
    kept = np.flatnonzero(np.concatenate([[True], ~repeated]))
    step = np.diff(ids[kept])
    reasons = np.select([step < 0, step == 0, step > rule.max_forward_gap_rows], CUT_REASONS, "")
    cuts = np.flatnonzero(reasons != "")
    starts = [("file_start", None)] + [(str(reasons[j]), _number(step[j])) for j in cuts]
    counts = {"dropped_repeated_rows": int(repeated.sum()),
              **{f"cuts_{name}": int(np.sum(reasons == name)) for name in CUT_REASONS},
              "joined_small_forward_gaps": int(np.sum((step > 1) & (reasons == "")))}
    return np.split(kept, cuts + 1), starts, counts


def build_row_pieces(sequences, row_ids, root, policy="off", rule=None):
    """Return pieces, an audit and JSON-ready metadata; unchanged files keep their key.

    Off keeps each accepted file as one piece, so downstream behaviour is
    unchanged. Pieces with fewer than two rows hold neither a power step nor a
    temperature window and are dropped.
    """
    if policy not in POLICIES:
        raise ValueError("Unknown row-continuity policy")
    root, rule = Path(root), rule or RowContinuityRule()
    pieces, metadata = {}, {}
    counts = dict.fromkeys(("dropped_repeated_rows", *(f"cuts_{name}" for name in CUT_REASONS),
                            "joined_small_forward_gaps", "isolated_rows_dropped"), 0)
    files_cut = files_with_repeats = rows = 0
    for path, sequence in sequences.items():
        relative = Path(path).relative_to(root)
        rows += len(sequence)
        ids = None if policy == "off" else row_ids[path]
        if ids is None:
            groups, starts = [np.arange(len(sequence))], [("file_start", None)]
        else:
            groups, starts, found = inspect_row_continuity(sequence, ids, rule)
            for key, value in found.items():
                counts[key] += value
            files_cut += len(groups) > 1
            files_with_repeats += found["dropped_repeated_rows"] > 0
        number = 0
        for index, (reason, step) in zip(groups, starts):
            if len(index) < 2:
                counts["isolated_rows_dropped"] += len(index)
                continue
            first, last = int(index[0]), int(index[-1])
            if len(index) == len(sequence):
                key, view = path, sequence
            else:
                key = root / PIECE_FOLDER / relative.parent / f"{relative.stem}__piece_{number:03d}.csv"
                if last-first+1 == len(index):
                    view = sequence[first:last+1]
                else:
                    # ts is only a per-CSV counter: a dropped repeat must not leave a 2 s step.
                    view = sequence[index]
                    view[:, 0] = sequence[first, 0] + np.arange(len(index))
            pieces[key] = view
            metadata[key] = {"source_file": relative.as_posix(), "piece": number, "rows": len(index),
                             "csv_line_start": first+2, "csv_line_end": last+2,
                             "dropped_repeated_csv_lines": (np.setdiff1d(np.arange(first, last+1), index)+2).tolist(),
                             "start_reason": reason, "row_num_step_before": step,
                             "row_num_start": None if ids is None else _number(ids[first]),
                             "row_num_end": None if ids is None else _number(ids[last]),
                             "start_time": float(view[0, 0]), "end_time": float(view[-1, 0])}
            number += 1
    if not pieces:
        raise ValueError("No >=2-row pieces remain after row-continuity splitting")
    lengths = np.array([len(s) for s in pieces.values()])
    source_steps, piece_steps = rows-len(sequences), int(np.sum(lengths-1))
    audit = {"policy": policy, "rule": rule.to_dict(), "source_files": len(sequences), "source_rows": rows,
             "files_cut": files_cut, "files_with_repeated_rows": files_with_repeats, **counts,
             "pieces": len(pieces), "piece_rows": int(lengths.sum()), "source_steps": source_steps,
             "piece_steps": piece_steps, "step_coverage": piece_steps/source_steps,
             "meaning": "ts is renumbered 1..N per CSV; row_num exposes spliced, repeated and reordered records",
             "scope": "temperature windows and power/energy/SOC segments never cross a cut; full metrics keep whole files",
             "time_note": "joined forward gaps keep ts spacing 1 s; true acquisition timing remains unverified"}
    return pieces, audit, metadata


def temperature_windows(sequences, lookback):
    return int(sum(max(len(s)-lookback, 0) for s in sequences))


def csv_lines(entry):
    """CSV line number (header is line 1) of every row of a piece."""
    lines = np.arange(entry["csv_line_start"], entry["csv_line_end"]+1)
    return lines[~np.isin(lines, entry["dropped_repeated_csv_lines"])]


def describe_power_segments(segment_metadata, piece_metadata, root):
    """Point power segments back to their original CSV; indices stay piece-relative."""
    root, described = Path(root), {}
    for key, entry in segment_metadata.items():
        piece = piece_metadata[root / entry["source_file"]]
        lines = csv_lines(piece)[entry["start_index"]:entry["stop_index"]]
        described[key] = {**entry, "source_file": piece["source_file"], "row_piece": entry["source_file"],
                          "csv_line_start": int(lines[0]), "csv_line_end": int(lines[-1])}
    return described


def segment_csv_lines(entry, piece_metadata, root):
    return csv_lines(piece_metadata[Path(root) / entry["row_piece"]])[entry["start_index"]:entry["stop_index"]]


def covered_transitions(sequences, described, piece_metadata, root):
    """Mark whole-file transitions that appear unchanged inside a primary power segment."""
    root = Path(root)
    covered = {path: np.zeros(len(s)-1, bool) for path, s in sequences.items()}
    for entry in described.values():
        rows = segment_csv_lines(entry, piece_metadata, root)-2
        covered[root / entry["source_file"]][rows[:-1][np.diff(rows) == 1]] = True
    return covered


def save_piece_table(path, metadata, root):
    """One CSV row per piece; dropped repeat lines are ';'-joined."""
    root = Path(root)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = None
        for key, entry in metadata.items():
            row = {"row_piece": Path(key).relative_to(root).as_posix(), **entry,
                   "dropped_repeated_csv_lines": ";".join(map(str, entry["dropped_repeated_csv_lines"]))}
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)


def rule_from_run_config(config):
    """Runs saved before this rule existed keep their whole-file evaluation domain."""
    saved = config.get("row_continuity")
    if saved is None:
        return "off", RowContinuityRule()
    if saved["policy"] not in POLICIES:
        raise ValueError("Unsupported saved row-continuity policy")
    return saved["policy"], RowContinuityRule(**saved["rule"])
