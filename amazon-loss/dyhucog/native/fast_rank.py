"""Full-catalogue FP32 ranking; no candidate sampling or approximate retrieval."""
import numpy as np

def merge_top(ids,scores,k=20):
    """Top-k over disjoint item blocks; score descending, then global item ID."""
    if ids.shape!=scores.shape:raise ValueError("rank shapes")
    order=np.lexsort((ids,-scores),axis=1)[:,:k]
    return np.take_along_axis(ids,order,1),np.take_along_axis(scores,order,1)

class FullRank:
    def __init__(self,model,seen):
        self.model=model;self.seen=seen;self.gpu=False
        try:
            import tensorflow as tf
        except ImportError:return
        if not tf.executing_eagerly() or not tf.config.list_physical_devices("GPU"):return
        self.tf=tf
        u=getattr(model,"U",None);i=getattr(model,"I",None)
        if u is None:u=getattr(model,"users",None);i=getattr(model,"items",None)
        if u is None or i is None:return
        arrays=getattr(model,"arrays",{})
        if getattr(model,"name",None)=="ncf":
            arrays={k:getattr(model,k).numpy() for k in ("w1","b1","w2","b2")}
        self.ncf="w1" in arrays;self.nitems=i.shape[0]
        with tf.device("/GPU:0"):
            self.u=tf.constant(u,tf.float32);self.i=tf.constant(i,tf.float32)
            if self.ncf:
                w1=tf.constant(arrays["w1"],tf.float32);d=u.shape[1]
                self.up=self.u@w1[:d]
                self.ip=self.i@w1[d:]+tf.constant(arrays["b1"],tf.float32)
                self.w2=tf.constant(arrays["w2"],tf.float32);self.b2=tf.constant(arrays["b2"],tf.float32)
        self.gpu=True
        @tf.function(input_signature=[tf.TensorSpec([None],tf.int32),tf.TensorSpec([None,2],tf.int32),tf.TensorSpec([],tf.int32),tf.TensorSpec([],tf.int32)])
        def block(users,mask,lo,hi):
            with tf.device("/GPU:0"):
                score=tf.gather(self.u,users)@tf.transpose(self.i[lo:hi])
                if self.ncf:
                    h=tf.nn.relu(tf.gather(self.up,users)[:,None,:]+self.ip[None,lo:hi,:])
                    score=score+tf.squeeze(tf.matmul(h,self.w2)+self.b2,axis=-1)
                score=tf.tensor_scatter_nd_update(score,mask,tf.fill([tf.shape(mask)[0]],tf.constant(-np.inf,tf.float32)))
                values,indices=tf.math.top_k(score,k=tf.minimum(20,hi-lo),sorted=True)
                return indices+lo,values
        self.block=block
    def recommend_batch(self,users):
        if not self.gpu:return self.model.recommend_batch(users,self.seen)
        # NCF uses bounded activation blocks; other methods score all items in a single pass.
        users=np.asarray(users,dtype=np.int32)
        chunks=[]
        stride=16 if self.ncf else 128
        width=8192 if self.ncf else self.nitems
        for start in range(0,len(users),stride):
            batch=users[start:start+stride];a=b=None
            histories=[self.seen[u].indices for u in batch]
            for lo in range(0,self.nitems,width):
                hi=min(self.nitems,lo+width)
                mask=np.asarray([(j,int(i)-lo) for j,h in enumerate(histories) for i in h[(h>=lo)&(h<hi)]],np.int32).reshape(-1,2)
                ids,scores=self.block(batch,mask,np.int32(lo),np.int32(hi))
                ids=ids.numpy();scores=scores.numpy()
                if a is None:a,b=ids,scores
                else:a,b=merge_top(np.concatenate([a,ids],1),np.concatenate([b,scores],1))
            chunks.extend(a)
        return chunks
