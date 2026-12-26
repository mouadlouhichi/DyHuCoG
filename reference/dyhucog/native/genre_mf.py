import numpy as np
import tensorflow as tf
from time import perf_counter
from .. import epoch_checkpoint as ec
from .catalogue import PairSampler, shortlist
from . import curve as curve_schedule

class GenreMF:
    def __init__(self,cfg,train,features,profiles):
        self.train=train
        tf.keras.utils.set_random_seed(cfg.seed)
        self.cfg=cfg
        d=cfg.embedding_size
        def var(shape):
            return tf.Variable(tf.keras.initializers.GlorotUniform()(shape))
        self.u=var((train.shape[0],d))
        self.i=var((train.shape[1],d))
        self.w=var((features.shape[1],d))
        self.f=tf.constant(features,dtype=tf.float32)
        self.p=tf.constant(profiles,dtype=tf.float32)
        self.params=[self.u,self.i,self.w]
    def fit(self,checkpoint=None,resume_path=None):
        c=self.cfg
        sampler=PairSampler(self.train,c.seed)
        opt=tf.keras.optimizers.Adam(c.learning_rate)
        begin=perf_counter();meta,arrays=ec.load(resume_path);prior=meta["elapsed_seconds"] if meta else 0.
        variables=ec.eager_variables(self.params,opt)
        counts=[];start_epoch=0
        if meta:
            ec.eager_restore(variables,meta,arrays);ec.restore_sampler(sampler,meta)
            counts=meta["counts"];start_epoch=meta["epoch"]
            if checkpoint:checkpoint.curve.extend(meta.get("learning_curve",[]))
        for epoch in range(start_epoch,c.epochs):
            train_tick=perf_counter()
            count=0
            users=sampler.epoch_users(c.users_per_epoch)
            for j in range(0,len(users),c.batch_size):
                uid,items=sampler.pairs(users[j:j+c.batch_size],c.samples_per_user)
                n=len(uid)//2
                if not n:
                    continue
                uid=tf.constant(uid[:n],tf.int32)
                pos=tf.constant(items[:n],tf.int32)
                neg=tf.constant(items[n:],tf.int32)
                with tf.GradientTape() as tape:
                    u=tf.gather(self.u,uid)+tf.gather(self.p,uid)@self.w
                    p=tf.gather(self.i,pos)+tf.gather(self.f,pos)@self.w
                    q=tf.gather(self.i,neg)+tf.gather(self.f,neg)@self.w
                    loss=tf.reduce_mean(tf.nn.softplus(tf.reduce_sum(u*(q-p),axis=1)))
                    loss+=c.regularization*(tf.reduce_mean(tf.reduce_sum(u*u+p*p+q*q,axis=1))+tf.reduce_mean(self.w*self.w))
                    tf.debugging.assert_all_finite(loss,'Nonfinite genre-MF loss')
                grads=tape.gradient(loss,self.params)
                opt.apply_gradients(zip(grads,self.params))
                count+=n
            counts.append(count)
            train_seconds=perf_counter()-train_tick
            if checkpoint and curve_schedule.due(epoch+1,(2,10,20,40)):
                self.U=(self.u+self.p@self.w).numpy();self.I=(self.i+self.f@self.w).numpy();checkpoint(epoch+1,self)
            if resume_path is not None:ec.save(resume_path,dict(epoch=epoch+1,elapsed_seconds=prior+perf_counter()-begin,variable_count=len(variables),counts=counts,learning_curve=checkpoint.curve if checkpoint else [],**ec.sampler_metadata(sampler)),ec.pack_variables(variables,[v.numpy() for v in variables]))
            print(f'GenreMF seed={c.seed} epoch={epoch+1}/{c.epochs} pairs={count} train_seconds={train_seconds:.3f}',flush=True)
        self.U=(self.u+self.p@self.w).numpy()
        self.I=(self.i+self.f@self.w).numpy()
        if not np.isfinite(self.U).all() or not np.isfinite(self.I).all():
            raise ValueError('Nonfinite factors')
        self.audit=sampler.ledger()
        return counts
    def recommend_batch(self,users,seen):
        return [shortlist(row,seen[u].indices)[:20] for u,row in zip(users,self.U[users]@self.I.T)]
