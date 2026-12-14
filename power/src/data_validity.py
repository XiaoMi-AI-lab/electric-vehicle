"""Read-only diagnostics. Warning masks are not automatic exclusion rules."""
import numpy as np

RULES = {
    "nonfinite": "模型必需信号存在缺失或非有限值",
    "pack_voltage_below_100v": "电池电压低于当前训练阈值 100 V",
    "soc_out_of_range": "SOC 超出 0～100",
    "ts_not_one_second": "文件内 ts 间隔不是 1",
    "original_row_gap": "原始行号向前跳跃，需核实真实采样间隔",
    "original_row_not_increasing": "原始行号重复、倒序或无效",
    "stationary_negative_power": "静止且电池、总电机功率均低于 -5 kW，疑似充电或信号定义问题",
    "front_zero_rpm_large_power": "前电机转速接近零但电功率绝对值超过 5 kW",
    "rear_zero_rpm_large_power": "后电机转速接近零但电功率绝对值超过 5 kW",
    "front_energy_inconsistent": "前电机电功率比轴机械功率低超过 5 kW",
    "rear_energy_inconsistent": "后电机电功率比轴机械功率低超过 5 kW",
    "front_outside_efficiency_model": "前电机功率超出当前效率模型可表达区间超过 5 kW",
    "rear_outside_efficiency_model": "后电机功率超出当前效率模型可表达区间超过 5 kW",
    "pack_drive_gap_over_50kw": "电池端与电驱功率差额超过当前残差分支 ±50 kW",
}


def inspect_sequence(sequence, original_rows):
    s = np.asarray(sequence, dtype=np.float64)
    ids = np.asarray(original_rows, dtype=np.float64)
    if s.ndim != 2 or s.shape[1] != 29 or len(ids) != len(s):
        raise ValueError("Expected aligned 29-column signals and original row identifiers")
    finite = np.isfinite(s).all(axis=1)
    mechanical = s[:, [6, 11]] * s[:, [7, 12]] * (2*np.pi/60000)
    measured = s[:, [10, 15]]
    pack = s[:, 3]*s[:, 4]/1000
    low = np.where(mechanical >= 0, mechanical/.995, mechanical*.995)
    high = np.where(mechanical >= 0, mechanical/.05, mechanical*.05)
    gap = measured-np.clip(measured, low, high)
    drive_gap = measured.sum(axis=1)-np.clip(measured.sum(axis=1), low.sum(axis=1), high.sum(axis=1))
    ts_bad = np.zeros(len(s), bool)
    row_gap = np.zeros(len(s), bool)
    row_bad = ~np.isfinite(ids) | (ids != np.floor(ids))
    ts_bad[1:] = np.diff(s[:, 0]) != 1
    row_gap[1:] = np.diff(ids) > 1
    row_bad[1:] |= np.diff(ids) <= 0
    masks = {
        "nonfinite": ~finite,
        "pack_voltage_below_100v": s[:, 3] < 100,
        "soc_out_of_range": (s[:, 5] < 0) | (s[:, 5] > 100),
        "ts_not_one_second": ts_bad,
        "original_row_gap": row_gap,
        "original_row_not_increasing": row_bad,
        "stationary_negative_power": (np.abs(s[:, 1]) < .1) & (np.abs(s[:, [6, 11]]) < 1).all(axis=1)
                                     & (pack < -5) & (measured.sum(axis=1) < -5),
        "pack_drive_gap_over_50kw": np.abs(pack-measured.sum(axis=1)) > 50,
    }
    for i, name in enumerate(("front", "rear")):
        masks[name+"_zero_rpm_large_power"] = (np.abs(s[:, [6, 11]][:, i]) < 1) & (np.abs(measured[:, i]) > 5)
        masks[name+"_energy_inconsistent"] = measured[:, i] < mechanical[:, i]-5
        masks[name+"_outside_efficiency_model"] = np.abs(gap[:, i]) > 5
    for name in masks:
        if name not in ("nonfinite", "original_row_gap", "original_row_not_increasing", "ts_not_one_second"):
            masks[name] &= finite
    return masks, mechanical, measured, pack, gap, drive_gap
