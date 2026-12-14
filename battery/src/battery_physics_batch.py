"""Original battery state equations, vectorized only across independent files."""
import tensorflow as tf


def interp_batch(soc_keys,temp_keys,values,soc,temp):
    soc = tf.clip_by_value(soc,tf.reduce_min(soc_keys),tf.reduce_max(soc_keys))
    temp = tf.clip_by_value(temp,tf.reduce_min(temp_keys),tf.reduce_max(temp_keys))
    shi = tf.clip_by_value(tf.reduce_sum(tf.cast(soc_keys[None,:]<=soc[:,None],tf.int32),axis=1),1,tf.shape(soc_keys)[0]-1)
    thi = tf.clip_by_value(tf.reduce_sum(tf.cast(temp_keys[None,:]<=temp[:,None],tf.int32),axis=1),1,tf.shape(temp_keys)[0]-1)
    slo,tlo = shi-1,thi-1
    y11 = tf.gather_nd(values,tf.stack([slo,tlo],axis=1))
    y12 = tf.gather_nd(values,tf.stack([slo,thi],axis=1))
    y21 = tf.gather_nd(values,tf.stack([shi,tlo],axis=1))
    y22 = tf.gather_nd(values,tf.stack([shi,thi],axis=1))
    ws = (soc-tf.gather(soc_keys,slo))/(tf.gather(soc_keys,shi)-tf.gather(soc_keys,slo)+1e-8)
    wt = (temp-tf.gather(temp_keys,tlo))/(tf.gather(temp_keys,thi)-tf.gather(temp_keys,tlo)+1e-8)
    return (y11*(1.0-wt)+y12*wt)*(1.0-ws)+(y21*(1.0-wt)+y22*wt)*ws


def battery_step_batch(previous,drivers,params,constants):
    _,tb0,tout0,soc0,up0 = tf.unstack(previous,axis=1)
    current,tin,flow,tamb = drivers
    rom = tf.clip_by_value(params[:,0],1e-4,2.0)
    rp = tf.clip_by_value(params[:,1],1e-4,2.0)
    cp = tf.clip_by_value(params[:,2],1e-3,1e5)
    bias = tf.clip_by_value(params[:,3],-1.0,1.0)
    h = tf.clip_by_value(params[:,4],0.1,100.0)
    hca = tf.clip_by_value(params[:,5],0.1,1000.0)
    rc = tf.clip_by_value(params[:,6],1e-3,100.0)
    charge = interp_batch(constants['soc_keys'],constants['temp_charge_keys'],constants['ocv_charge'],soc0,tb0)
    discharge = interp_batch(constants['soc_keys'],constants['temp_discharge_keys'],constants['ocv_discharge'],soc0,tb0)
    ocv = tf.where(current>=0.0,charge,discharge)*constants['num_cell']+bias
    dt = constants['dt']
    soc = tf.clip_by_value(soc0+current*dt/(3600.0*constants['batt_cap'])*100.0,0.0,100.0)
    alpha = tf.exp(-dt/tf.maximum(rp*cp,1e-6))
    up = tf.clip_by_value(alpha*up0+current*rp*(1.0-alpha),-100.0,100.0)
    ut = ocv+up+current*rom
    heat = tf.abs(current*(ocv-ut))
    disheat = h*constants['S']*(tb0-tamb)+(tb0-tout0)/rc
    tb = tf.clip_by_value(tb0+(heat-disheat)*dt/(constants['mass']*constants['specific_heat']),-40.0,70.0)
    mdot = 0.01773*flow
    tout = tf.clip_by_value(tout0+(mdot*3400.0*(tin-tout0)+(tb0-tout0)/rc+0.27*hca*(tamb-tout0))*dt/(constants['Vc']*1050.0*3400.0),0.0,70.0)
    return tf.stack([ut,tb,tout,soc,up],axis=1)
