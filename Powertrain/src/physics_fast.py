"""Original power/temperature equations in vector form; speed remains recursive."""
import numpy as np
import tensorflow as tf
from .physics import ETA_MIN_DRIVE, ETA_MIN_REGEN, ETA_MAX


def speed_rollout_tf(sequence, corrections, params):
    rows = sequence[:-1]
    dt = float(params.get("dt",1.0))
    mass = float(params.get("mass",2100.0))
    radius = float(params.get("wheel_radius",0.33))
    rho = float(params.get("air_density",1.2))
    area = float(params.get("frontal_area",2.2))
    cd0 = float(params.get("Cd",0.22))
    crr = float(params.get("Crr",0.010))
    motors = params["motors"]
    cd_delta = (-0.00444*rows[:,17]**2 + 0.7467*rows[:,17] - 0.1)*0.001
    cd_eff = cd0 + tf.clip_by_value(cd_delta,float(params.get("cd_min",0.05)),float(params.get("cd_max",0.9)))
    slope_tan = rows[:,2]/100.0
    roll = mass*9.81*(1.0-slope_tan**2/2.0)*crr
    slope = mass*9.81*slope_tan
    machine_eff = corrections[:,2]
    front_wheel = rows[:,7]*float(motors[0].get("i_fd",10.0))*(machine_eff*float(motors[0].get("eta_gb",0.98)))
    rear_wheel = rows[:,12]*float(motors[1].get("i_fd",10.0))*(machine_eff*float(motors[1].get("eta_gb",0.98)))
    bias = float(params.get("brake_bias_front",0.5))

    def advance(previous_kmh, values):
        cd, rolling, incline, tf_wheel, tr_wheel, next_true_kmh = values
        previous_mps = previous_kmh/3.6
        aero = 0.5*rho*area*cd*tf.square(previous_mps)
        resistance = aero+rolling+incline
        a_true = (next_true_kmh/3.6-previous_mps)/dt
        required = (mass*a_true+resistance)*radius
        mechanical = tf.minimum(0.0,required-(tf_wheel+tr_wheel))
        force = (tf_wheel+tr_wheel+bias*mechanical+(1.0-bias)*mechanical)/radius
        acceleration = (force-resistance)/mass
        return tf.maximum(0.0,previous_mps+acceleration*dt)*3.6

    return tf.scan(advance,(cd_eff,roll,slope,front_wheel,rear_wheel,sequence[1:,1]),
                   initializer=sequence[0,1],parallel_iterations=1)


def physical_predictions_tf(sequence, corrections, base_efficiency, params):
    rows = sequence[:-1]
    beta = corrections[:,3]

    def motor(torque,rpm,correction,base):
        eta_min = tf.where(torque>=0.0,tf.constant(ETA_MIN_DRIVE,tf.float32),tf.constant(ETA_MIN_REGEN,tf.float32))
        eta = tf.clip_by_value(base*correction,eta_min,tf.constant(ETA_MAX,tf.float32))
        mechanical = torque*(rpm*tf.constant(2.0*np.pi/60.0,tf.float32))
        electrical = tf.where(torque>=0.0,mechanical/tf.maximum(eta,1e-3),mechanical*eta)
        heat = tf.maximum(0.0,beta*(electrical-mechanical))
        return electrical,heat

    pf,qf = motor(rows[:,7],rows[:,6],corrections[:,0],base_efficiency[:,0])
    pr,qr = motor(rows[:,12],rows[:,11],corrections[:,1],base_efficiency[:,1])
    cpf = corrections[:,4]*float(params.get("cp_front",params.get("cp_cool",3600.0)))
    cpr = corrections[:,5]*float(params.get("cp_rear",params.get("cp_cool",3600.0)))
    flowf,flowr = tf.maximum(0.0,rows[:,24]),tf.maximum(0.0,rows[:,25])
    tf_out = tf.where(tf.logical_or(flowf<=1e-6,cpf<=1.0),rows[:,18],
                      rows[:,18]+tf.math.divide_no_nan(qf,flowf*cpf))
    tr_out = tf.where(tf.logical_or(flowr<=1.0,cpr<=1.0),rows[:,20],
                      rows[:,20]+tf.math.divide_no_nan(qr,flowr*cpr))
    # The scalar recursive loop stays on CPU even when the batched MLP uses GPU.
    with tf.device("/CPU:0"):
        speed = speed_rollout_tf(sequence,corrections,params)
    return {"P_total":0.001*(pf+pr+1000.0*corrections[:,6]),
            "P_f":0.001*pf,"P_r":0.001*pr,
            "Tout_front":tf_out,"Tout_rear":tr_out,"VehSpeed":speed}
