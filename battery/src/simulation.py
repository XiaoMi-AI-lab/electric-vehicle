"""Parallel independent sequences with masked, fully recurrent TensorFlow graphs."""
import numpy as np
import tensorflow as tf
from .config import LOSS_WEIGHTS
from .battery_physics_batch import battery_step_batch

SIGNALS = ('PackVoltage','PackT','PackOutlet','PackSOC')
TARGET_COLUMNS = (1,2,5,3)
LOSS_NAMES = ('loss_voltage','loss_temperature','loss_outlet','loss_soc')


def pack_sequences(sequences):
    sequences = [np.asarray(s,np.float32) for s in sequences]
    if not sequences or any(s.ndim!=2 or s.shape[1]!=9 or len(s)<2 or not np.isfinite(s).all() for s in sequences):
        raise ValueError('Expected nonempty finite (T,9) sequences with at least two rows.')
    lengths = np.asarray([len(s) for s in sequences],np.int32)
    padded = np.empty((int(max(lengths)),len(sequences),9),np.float32)
    for i,seq in enumerate(sequences):
        padded[:len(seq),i] = seq
        padded[len(seq):,i] = seq[-1]
    return padded,lengths


def sequence_batches(files,sequences,batch_size):
    """Sort small windows by length, limiting padding without fixed global order."""
    if batch_size<1:
        raise ValueError('Batch size must be positive.')
    files = list(files)
    if batch_size == 1:
        for path in files:
            yield [path]
        return
    for start in range(0,len(files),batch_size*8):
        window = sorted(files[start:start+batch_size*8],key=lambda p:len(sequences[p]))
        for index in range(0,len(window),batch_size):
            yield window[index:index+batch_size]


def rollout_batch(model,sequence,lengths,constants,training=False):
    maximum = tf.shape(sequence)[0]-1
    initial = sequence[0]
    state = tf.stack([initial[:,1],initial[:,2],initial[:,5],initial[:,3],tf.zeros_like(initial[:,3])],axis=-1)
    states = tf.TensorArray(tf.float32,size=maximum,element_shape=(None,5))
    parameters = tf.TensorArray(tf.float32,size=maximum,element_shape=(None,7))

    def body(t,previous,states,parameters):
        row = sequence[t]
        inputs = [tf.stack([previous[:,3],previous[:,1],row[:,0]],axis=-1),
                  tf.stack([previous[:,3],previous[:,1]],axis=-1),row[:,7:8],row[:,6:7]]
        params = model(inputs,training=training)
        drivers = (sequence[t+1,:,0],row[:,4],row[:,6],row[:,8])
        candidate = battery_step_batch(previous,drivers,params,constants)
        current = tf.where((t<lengths-1)[:,None],candidate,previous)
        return t+1,current,states.write(t,current),parameters.write(t,params)

    _,_,states,parameters = tf.while_loop(lambda t,*_:t<maximum,body,
                                         (tf.constant(0),state,states,parameters),parallel_iterations=1)
    stacked = states.stack()
    return {'pred':{name:stacked[:,:,i] for i,name in enumerate(SIGNALS)},
            'true':{name:sequence[1:,:,col] for name,col in zip(SIGNALS,TARGET_COLUMNS)},
            'mask':tf.range(maximum)[:,None]<lengths[None,:]-1,'params':parameters.stack()}


def batch_losses(result):
    mask = tf.cast(result['mask'],tf.float32)
    denominator = tf.reduce_sum(mask,axis=0)
    losses = {name:tf.reduce_sum(tf.square(result['pred'][signal]-result['true'][signal])*mask,axis=0)/denominator
              for name,signal in zip(LOSS_NAMES,SIGNALS)}
    losses['total_loss'] = sum(weight*losses[name] for name,weight in LOSS_WEIGHTS.items())
    return losses


class BatchRunner:
    def __init__(self,model,constants,optimizer=None):
        self.model,self.constants,self.optimizer = model,constants,optimizer
        signature = [tf.TensorSpec((None,None,9),tf.float32),tf.TensorSpec((None,),tf.int32)]
        self.predict = tf.function(self._predict,input_signature=signature,autograph=False)
        self.evaluate = tf.function(self._evaluate,input_signature=signature,autograph=False)
        if optimizer is not None:
            optimizer.build(model.trainable_variables)
            self.train = tf.function(self._train,input_signature=signature,autograph=False)

    def _predict(self,sequence,lengths):
        return rollout_batch(self.model,sequence,lengths,self.constants,False)

    def _evaluate(self,sequence,lengths):
        return batch_losses(self._predict(sequence,lengths))

    def _train(self,sequence,lengths):
        with tf.GradientTape() as tape:
            losses = batch_losses(rollout_batch(self.model,sequence,lengths,self.constants,True))
            objective = tf.reduce_mean(losses['total_loss'])
        gradients = tape.gradient(objective,self.model.trainable_variables)
        pairs = [(g,v) for g,v in zip(gradients,self.model.trainable_variables) if g is not None]
        if not pairs:
            raise ValueError('No battery gradients.')
        checks = [tf.debugging.assert_all_finite(objective,'Nonfinite battery loss')]
        checks.extend(tf.debugging.assert_all_finite(g,'Nonfinite battery gradient') for g,_ in pairs)
        with tf.control_dependencies(checks):
            clipped,_ = tf.clip_by_global_norm([g for g,_ in pairs],1.0)
            self.optimizer.apply_gradients(zip(clipped,[v for _,v in pairs]))
        return losses


def unpack_result(raw,index,length):
    return {'pred':{name:value[:length-1,index].numpy() for name,value in raw['pred'].items()},
            'true':{name:value[:length-1,index].numpy() for name,value in raw['true'].items()},
            'params':raw['params'][:length-1,index].numpy()}


def iter_evaluations(runner,files,sequences,batch_size):
    for paths in sequence_batches(files,sequences,batch_size):
        packed,lengths = pack_sequences([sequences[p] for p in paths])
        raw = runner.predict(packed,lengths)
        for i,path in enumerate(paths):
            yield path,sequences[path],unpack_result(raw,i,len(sequences[path]))
