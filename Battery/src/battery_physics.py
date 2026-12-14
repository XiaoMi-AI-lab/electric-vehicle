import tensorflow as tf


@tf.function
def interp2d(points, values, xi):
    """Bilinearly interpolate the OCV(SOC, temperature) table.

    A TensorFlow implementation preserves graph differentiation. SOC and
    temperature are clipped to the table bounds.
    """
    soc_keys, temp_keys = points
    soc_in, temp_in = xi[0], xi[1]

    soc_len = tf.shape(soc_keys, out_type=tf.int32)[0]
    temp_len = tf.shape(temp_keys, out_type=tf.int32)[0]

    soc = tf.clip_by_value(soc_in, tf.reduce_min(soc_keys), tf.reduce_max(soc_keys))
    temp = tf.clip_by_value(temp_in, tf.reduce_min(temp_keys), tf.reduce_max(temp_keys))

    soc_hi = tf.reduce_sum(tf.cast(soc_keys <= soc, tf.int32))
    temp_hi = tf.reduce_sum(tf.cast(temp_keys <= temp, tf.int32))
    soc_hi = tf.clip_by_value(soc_hi, 1, soc_len - 1)
    temp_hi = tf.clip_by_value(temp_hi, 1, temp_len - 1)
    soc_lo = soc_hi - 1
    temp_lo = temp_hi - 1

    row_lo = tf.gather(values, soc_lo)
    row_hi = tf.gather(values, soc_hi)
    y11 = tf.gather(row_lo, temp_lo)
    y12 = tf.gather(row_lo, temp_hi)
    y21 = tf.gather(row_hi, temp_lo)
    y22 = tf.gather(row_hi, temp_hi)

    w_soc = (soc - tf.gather(soc_keys, soc_lo)) / (tf.gather(soc_keys, soc_hi) - tf.gather(soc_keys, soc_lo) + 1e-8)
    w_temp = (temp - tf.gather(temp_keys, temp_lo)) / (tf.gather(temp_keys, temp_hi) - tf.gather(temp_keys, temp_lo) + 1e-8)

    y1 = y11 * (1.0 - w_temp) + y12 * w_temp
    y2 = y21 * (1.0 - w_temp) + y22 * w_temp
    return y1 * (1.0 - w_soc) + y2 * w_soc


@tf.function
def ocv_cell(constants, soc_percent, tb_deg_c, current_a):
    """Select the charge or discharge OCV table from current direction."""
    return tf.cond(
        current_a >= 0.0,
        lambda: interp2d(
            (constants["soc_keys"], constants["temp_charge_keys"]),
            constants["ocv_charge"],
            tf.stack([soc_percent, tb_deg_c]),
        ),
        lambda: interp2d(
            (constants["soc_keys"], constants["temp_discharge_keys"]),
            constants["ocv_discharge"],
            tf.stack([soc_percent, tb_deg_c]),
        ),
    )


def differentiable_battery_step(prev_state, drivers, params, constants):
    """Advance the differentiable battery PENN physical state by one sample.

    prev_state = (Ut, Tb, Tout, SOC, Up)
      Ut: previous terminal voltage, V
      Tb: mean battery temperature, degC
      Tout: coolant outlet temperature, degC
      SOC: battery SOC, percent (0-100)
      Up: polarization voltage, V

    drivers = (future_current, control_Tin, control_flow, Tamb)
      future_current: next current, A; positive for charge
      control_Tin: coolant inlet temperature, degC
      control_flow: pump flow, L/min
      Tamb: ambient temperature, degC

    params = (Rom, Rp, Cp, ocv_bias, h, hca, Rc)
      Neural-network outputs clipped to physically plausible ranges.
    """
    _, tb0, tout0, soc0, up0 = prev_state
    future_current, control_tin, control_flow, tamb = drivers

    rom = tf.clip_by_value(params[0], 1e-4, 2.0)
    rp = tf.clip_by_value(params[1], 1e-4, 2.0)
    cp = tf.clip_by_value(params[2], 1e-3, 1e5)
    ocv_bias = tf.clip_by_value(params[3], -1.0, 1.0)
    h = tf.clip_by_value(params[4], 0.1, 100.0)
    hca = tf.clip_by_value(params[5], 0.1, 1000.0)
    rc = tf.clip_by_value(params[6], 1e-3, 100.0)

    dt = constants["dt"]
    mdot = 0.01773 * control_flow
    ocv = ocv_cell(constants, soc0, tb0, future_current) * constants["num_cell"] + ocv_bias

    soc = soc0 + future_current * dt / (3600.0 * constants["batt_cap"]) * 100.0
    soc = tf.clip_by_value(soc, 0.0, 100.0)

    tau = tf.maximum(rp * cp, 1e-6)
    alpha = tf.exp(-dt / tau)
    up = alpha * up0 + future_current * rp * (1.0 - alpha)
    up = tf.clip_by_value(up, -100.0, 100.0)

    ut = ocv + up + future_current * rom

    heat = tf.abs(future_current * (ocv - ut))
    disheat = h * constants["S"] * (tb0 - tamb) + (tb0 - tout0) / rc
    tb = tb0 + (heat - disheat) * dt / (constants["mass"] * constants["specific_heat"])
    tb = tf.clip_by_value(tb, -40.0, 70.0)

    tout = tout0 + (
        mdot * 3400.0 * (control_tin - tout0)
        + (tb0 - tout0) / rc
        + 0.27 * hca * (tamb - tout0)
    ) * dt / (constants["Vc"] * 1050.0 * 3400.0)
    tout = tf.clip_by_value(tout, 0.0, 70.0)

    return ut, tb, tout, soc, up
