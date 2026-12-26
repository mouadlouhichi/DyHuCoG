"""Equal-budget, validation-tuned native baselines for fair comparison with DyHuCoG.

Every baseline consumes the exact same PairSampler workload (same users, batch size,
samples per user, and epoch count) as native DyHuCoG and receives a symmetric,
documented validation-only hyperparameter grid. Test interactions are never accessed
during tuning.
"""
from dataclasses import replace
from time import perf_counter
from pathlib import Path
import hashlib,json
from .. import epoch_checkpoint as ec

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as sla
import tensorflow as tf

from .catalogue import EncoderConfig, PairSampler, normalized_edges, shortlist, train_factors
from .evaluate import evaluate
from .fast_rank import FullRank
from .training import Factors
from . import curve as curve_schedule

BASELINE_MODELS = ("mf", "ncf", "lightgcn", "sgl", "simgcl", "lightgcl", "hpcf", "recdcl", "hccf", "genremf")
CONTRASTIVE = ("sgl", "simgcl", "lightgcl", "recdcl", "hccf")
GRAPH = ("lightgcn",) + CONTRASTIVE
REPAIRED_BASELINES = ("sgl", "simgcl", "lightgcl", "recdcl", "lightgcn", "hccf")
# Local adapters of the published methods, not the official upstream code.
HYPEREDGES = 128
EMA_DECAY = .9


def _bipartite_normalized_coo(train):
    """Build symmetric degree-normalized bipartite adjacency D^{-1/2} A D^{-1/2}."""
    nu, ni = train.shape
    coo = train.tocoo()
    u_deg = np.asarray(train.sum(axis=1)).ravel()
    i_deg = np.asarray(train.sum(axis=0)).ravel()
    u_inv = np.where(u_deg > 0, 1.0 / np.sqrt(np.maximum(u_deg, 1e-12)), 0.0)
    i_inv = np.where(i_deg > 0, 1.0 / np.sqrt(np.maximum(i_deg, 1e-12)), 0.0)
    vals = (coo.data * u_inv[coo.row] * i_inv[coo.col]).astype(np.float32)
    rows = np.concatenate([coo.row, nu + coo.col]).astype(np.int64)
    cols = np.concatenate([nu + coo.col, coo.row]).astype(np.int64)
    data = np.concatenate([vals, vals]).astype(np.float32)
    order = np.lexsort((cols, rows))
    indices = np.column_stack((rows[order], cols[order]))
    return indices, data[order], (nu + ni, nu + ni)


def _info_nce(a, b, temp=0.2):
    a = tf.math.l2_normalize(a, axis=-1)
    b = tf.math.l2_normalize(b, axis=-1)
    logits = tf.matmul(a, b, transpose_b=True) / temp
    labels = tf.range(tf.shape(a)[0])
    loss_ab = tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(labels=labels, logits=logits))
    loss_ba = tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(labels=labels, logits=tf.transpose(logits)))
    return 0.5 * (loss_ab + loss_ba)


def _barlow(a, b, off_weight=5e-3):
    """Feature-wise decorrelation (Barlow Twins) between paired user and item embeddings."""
    a = a - tf.reduce_mean(a, 0)
    b = b - tf.reduce_mean(b, 0)
    a = a * tf.math.rsqrt(tf.reduce_mean(tf.square(a),0)+1e-6)
    b = b * tf.math.rsqrt(tf.reduce_mean(tf.square(b),0)+1e-6)
    c = tf.matmul(a, b, transpose_a=True) / tf.cast(tf.shape(a)[0], tf.float32)
    diag = tf.linalg.diag_part(c)
    return tf.reduce_sum(tf.square(1. - diag)) + off_weight * (tf.reduce_sum(tf.square(c)) - tf.reduce_sum(tf.square(diag)))


def default_grid(name):
    """Symmetric 4-trial validation grid for every baseline (equal tuning budget)."""
    if name in REPAIRED_BASELINES and name in CONTRASTIVE:
        # Mean BPR and mean contrastive losses: avoid overwhelming ranking gradients.
        return [dict(learning_rate=lr, regularization=1e-4, contrast_weight=w)
                for lr in (1e-3, 3e-3) for w in (1e-3, 1e-2)]
    if name == "hpcf":
        return [
            dict(learning_rate=1e-3, regularization=1e-3),
            dict(learning_rate=1e-3, regularization=1e-4),
            dict(learning_rate=2e-3, regularization=1e-3),
            dict(learning_rate=2e-3, regularization=1e-4),
        ]
    return [
        dict(learning_rate=1e-3, regularization=1e-4),
        dict(learning_rate=1e-3, regularization=1e-3),
        dict(learning_rate=3e-3, regularization=1e-4),
        dict(learning_rate=3e-3, regularization=1e-3),
    ]


class EqualBudgetBaseline:
    """TensorFlow 2 equal-budget recommender baseline (MF, NCF, LightGCN, SGL, SimGCL, LightGCL)."""

    def __init__(self, name, cfg, train, *, learning_rate=1e-3, regularization=1e-4,
                 contrast_weight=0.05, temperature=0.2, edge_drop=0.1, noise_eps=0.1, svd_rank=32):
        if name not in BASELINE_MODELS or name in ("hpcf", "genremf"):
            raise ValueError(f"Unsupported eager baseline: {name}")
        self.name = name
        self.cfg = cfg
        self.train = train
        self.nu, self.ni = train.shape
        self.lr = float(learning_rate)
        self.reg = float(regularization)
        self.contrast_weight = float(contrast_weight)
        self.temperature = float(temperature)
        self.edge_drop = float(edge_drop)
        self.noise_eps = float(noise_eps)
        self.layers = cfg.propagation_layers

        tf.keras.utils.set_random_seed(cfg.seed)
        d = cfg.embedding_size
        init = tf.keras.initializers.GlorotUniform(seed=cfg.seed)
        # A size-independent initialization avoids vanishing BPR logits on large catalogues.
        if name in REPAIRED_BASELINES:
            initial = tf.random.stateless_normal((self.nu+self.ni,d), [cfg.seed,71], stddev=.1)
        else:
            initial = init((self.nu + self.ni, d), dtype=tf.float32)
        self.emb = tf.Variable(initial)
        self.params = [self.emb]

        if name == "ncf":
            self.w1 = tf.Variable(init((2 * d, d), dtype=tf.float32))
            self.b1 = tf.Variable(tf.zeros((d,), dtype=tf.float32))
            self.w2 = tf.Variable(init((d, 1), dtype=tf.float32))
            self.b2 = tf.Variable(tf.zeros((1,), dtype=tf.float32))
            self.params.extend([self.w1, self.b1, self.w2, self.b2])

        if name == "hccf":
            self.hyper_u = tf.Variable(init((d, HYPEREDGES), dtype=tf.float32))
            self.hyper_i = tf.Variable(tf.keras.initializers.GlorotUniform(seed=cfg.seed+1)((d, HYPEREDGES), dtype=tf.float32))
            self.params.extend([self.hyper_u, self.hyper_i])
            self._views = None

        if name == "recdcl":
            self.ema = tf.Variable(self.emb.read_value(), trainable=False)
            self.predict1 = tf.Variable(tf.keras.initializers.GlorotUniform(seed=cfg.seed+1)((d,d)))
            self.predict2 = tf.Variable(tf.keras.initializers.GlorotUniform(seed=cfg.seed+2)((d,d)))
            self.params.extend([self.predict1,self.predict2])

        if name in GRAPH:
            idx, vals, shape = _bipartite_normalized_coo(train)
            self._adj_idx = tf.constant(idx, dtype=tf.int64)
            self._adj_vals = tf.constant(vals, dtype=tf.float32)
            self._adj_shape = shape
            self.adj = tf.SparseTensor(self._adj_idx, self._adj_vals, shape)

        if name == "sgl":
            # Index both directions by the same underlying user-item edge.
            coo = train.tocsr(copy=True);coo.sort_indices();coo=coo.tocoo()
            reverse = np.lexsort((coo.row,coo.col))
            self._edge_ids = tf.constant(np.concatenate([np.arange(train.nnz),reverse]),tf.int32)
            self._edge_count = train.nnz
            self._sgl_views = [tf.Variable(tf.zeros_like(self._adj_vals),trainable=False) for _ in range(2)]

        if name == "lightgcl":
            k = max(1, min(svd_rank, min(self.nu, self.ni) - 1))
            du=np.asarray(train.sum(1)).ravel()
            di=np.asarray(train.sum(0)).ravel()
            normalized=sparse.diags(1/np.sqrt(np.maximum(du,1))) @ train @ sparse.diags(1/np.sqrt(np.maximum(di,1)))
            from .lightgcl_svd import lightgcl_svd
            u, s, vt = lightgcl_svd(normalized, k, cfg.seed)
            self.svu = tf.constant(u.astype(np.float32))
            self.svs = tf.constant(s.astype(np.float32))
            self.svv = tf.constant(vt.T.astype(np.float32))

        self.U = None
        self.I = None

    def _propagate(self, adj=None, noise=False, stream=0, return_states=False):
        a = self.adj if adj is None else adj
        x = self.emb
        states = [x]
        for layer in range(self.layers):
            x = tf.sparse.sparse_dense_matmul(a, x)
            if noise:
                rnd = tf.random.stateless_uniform(tf.shape(x),[self.cfg.seed,self._rng_step*32+stream*4+layer],dtype=tf.float32)
                x = x + self.noise_eps * tf.math.l2_normalize(rnd, axis=-1) * tf.sign(x)
            states.append(x)
        if return_states:return states
        if self.name == "simgcl" and len(states)>1:states=states[1:]
        return tf.add_n(states) / float(len(states))

    def _propagate_hccf(self):
        """Local bipartite propagation plus learnable user/item hyperedges (global view)."""
        x = self.emb
        states = [x]
        local = glob = x
        for _ in range(self.layers):
            local = tf.sparse.sparse_dense_matmul(self.adj, x)
            xu, xi = x[:self.nu], x[self.nu:]
            hu = tf.nn.leaky_relu(tf.matmul(xu, self.hyper_u), alpha=.5)
            hi = tf.nn.leaky_relu(tf.matmul(xi, self.hyper_i), alpha=.5)
            gu = tf.matmul(hu, tf.matmul(hu, xu, transpose_a=True)) / float(self.nu)
            gi = tf.matmul(hi, tf.matmul(hi, xi, transpose_a=True)) / float(self.ni)
            glob = tf.concat([gu, gi], axis=0)
            x = local + glob
            states.append(x)
        self._views = (local, glob)
        return tf.add_n(states) / float(len(states))

    def _encode(self):
        if self.name in ("mf", "ncf"):
            return self.emb
        if self.name == "hccf":
            return self._propagate_hccf()
        if self.name == "lightgcl":
            self._local_states=self._propagate(return_states=True)
            return tf.add_n(self._local_states)/float(len(self._local_states))
        return self._propagate()

    def _dropped_adj(self,stream):
        # One mask per undirected interaction; re-normalize the sampled graph.
        # Epoch-level views are deterministic across checkpoint/resume.
        mask = tf.cast(tf.random.stateless_uniform([self._edge_count],
            [self.cfg.seed,(self._rng_step//10000)*32+stream]) >= self.edge_drop, tf.float32)
        values=tf.gather(mask,self._edge_ids)
        nodes=tf.cast(self._adj_idx,tf.int32)
        deg=tf.math.unsorted_segment_sum(values,nodes[:,0],self.nu+self.ni)
        inv=tf.math.rsqrt(tf.maximum(deg,1.))
        vals=values*tf.gather(inv,nodes[:,0])*tf.gather(inv,nodes[:,1])
        return tf.SparseTensor(self._adj_idx,vals,self._adj_shape)

    def _score_pairs(self, z, u, i):
        zu = tf.gather(z, u)
        zi = tf.gather(z, self.nu + i)
        dot = tf.reduce_sum(zu * zi, axis=-1)
        if self.name != "ncf":
            return dot
        h = tf.nn.relu(tf.matmul(tf.concat([zu, zi], axis=-1), self.w1) + self.b1)
        mlp = tf.squeeze(tf.matmul(h, self.w2) + self.b2, axis=-1)
        return dot + mlp

    def _contrast_loss(self, z, u, p):
        uniq_u, _ = tf.unique(u)
        uniq_i, _ = tf.unique(p)
        uniq_u = uniq_u[:256]
        uniq_i = uniq_i[:256]
        if self.name == "sgl":
            z1 = self._propagate(tf.SparseTensor(self._adj_idx,self._sgl_views[0],self._adj_shape))
            z2 = self._propagate(tf.SparseTensor(self._adj_idx,self._sgl_views[1],self._adj_shape))
            return _info_nce(tf.gather(z1, uniq_u), tf.gather(z2, uniq_u), self.temperature) + \
                   _info_nce(tf.gather(z1, self.nu + uniq_i), tf.gather(z2, self.nu + uniq_i), self.temperature)
        if self.name == "simgcl":
            z1 = self._propagate(noise=True,stream=0)
            z2 = self._propagate(noise=True,stream=1)
            return _info_nce(tf.gather(z1, uniq_u), tf.gather(z2, uniq_u), self.temperature) + \
                   _info_nce(tf.gather(z1, self.nu + uniq_i), tf.gather(z2, self.nu + uniq_i), self.temperature)
        if self.name == "lightgcl":
            # Each global view propagates the preceding *local* representation
            # through the normalized low-rank graph; aggregate all layers.
            states=[self.emb]
            for x in self._local_states[:-1]:
                e_u,e_i=x[:self.nu],x[self.nu:]
                g_u=tf.matmul(self.svu,self.svs[:,None]*tf.matmul(self.svv,e_i,transpose_a=True))
                g_i=tf.matmul(self.svv,self.svs[:,None]*tf.matmul(self.svu,e_u,transpose_a=True))
                states.append(tf.concat([g_u,g_i],axis=0))
            g=tf.add_n(states)/float(len(states))
            return _info_nce(tf.gather(z,uniq_u),tf.gather(g,uniq_u),self.temperature) + \
                   _info_nce(tf.gather(z,self.nu+uniq_i),tf.gather(g,self.nu+uniq_i),self.temperature)
        if self.name == "hccf":
            local, glob = self._views
            return _info_nce(tf.gather(local, uniq_u), tf.gather(glob, uniq_u), self.temperature) + \
                   _info_nce(tf.gather(local, self.nu + uniq_i), tf.gather(glob, self.nu + uniq_i), self.temperature)
        if self.name == "recdcl":
            # RecDCL-inspired equal-workload adapter: paired feature correlation,
            # within-type polynomial feature redundancy, and cross-pair
            # stop-gradient prediction of historically augmented outputs.
            a,b=tf.gather(z,u),tf.gather(z,self.nu+p)
            feature=_barlow(a,b)/float(z.shape[1])
            def redundancy(x):
                x=tf.math.l2_normalize(x,axis=0)
                c=tf.matmul(x,x,transpose_a=True)
                c=c-tf.linalg.diag(tf.linalg.diag_part(c))
                return tf.math.log1p(tf.reduce_sum(tf.pow(c,4)))
            target=tf.stop_gradient(EMA_DECAY*self.ema+(1.-EMA_DECAY)*z)
            def predict(x):
                return tf.matmul(tf.nn.relu(tf.matmul(x,self.predict1)),self.predict2)
            def distance(x,y):
                return tf.reduce_mean(1.-tf.reduce_sum(tf.math.l2_normalize(x,axis=1)*tf.math.l2_normalize(y,axis=1),axis=1))
            batch=.5*(distance(predict(a),tf.gather(target,self.nu+p))+
                      distance(predict(b),tf.gather(target,u)))
            return feature+.1*(redundancy(a)+redundancy(b))+batch
        return tf.constant(0.0, dtype=tf.float32)

    def fit(self,checkpoint=None,resume_path=None):
        c = self.cfg
        sampler = PairSampler(self.train, c.seed)
        opt = tf.keras.optimizers.Adam(self.lr)
        begin=perf_counter();meta,arrays=ec.load(resume_path);prior=meta["elapsed_seconds"] if meta else 0.
        variables=ec.eager_variables(self.params,opt,[self.ema] if self.name=="recdcl" else [])
        counts=[];start_epoch=0
        if meta:
            ec.eager_restore(variables,meta,arrays);ec.restore_sampler(sampler,meta)
            counts=meta["counts"];start_epoch=meta["epoch"]
            if checkpoint is not None:checkpoint.curve.extend(meta.get("learning_curve",[]))
            print("Resuming",self.name,start_epoch,flush=True)
        @tf.function(input_signature=[tf.TensorSpec([None],tf.int32)]*3+[tf.TensorSpec([],tf.int32)])
        def step(u,p,q,rng_step):
            self._rng_step=rng_step
            with tf.GradientTape() as tape:
                z = self._encode()
                pos_s = self._score_pairs(z, u, p)
                neg_s = self._score_pairs(z, u, q)
                bpr = tf.reduce_mean(tf.nn.softplus(neg_s - pos_s))
                eu = tf.gather(self.emb, u)
                ep = tf.gather(self.emb, self.nu + p)
                eq = tf.gather(self.emb, self.nu + q)
                l2 = tf.reduce_mean(tf.reduce_sum(eu * eu + ep * ep + eq * eq, axis=-1))
                if self.name == "ncf":
                    l2 = l2 + tf.reduce_mean(tf.square(self.w1)) + tf.reduce_mean(tf.square(self.w2))
                loss = bpr + self.reg * l2
                aux = tf.constant(0., tf.float32)
                if self.name in CONTRASTIVE:
                    aux = self.contrast_weight * self._contrast_loss(z, u, p)
                    loss = loss + aux
                tf.debugging.assert_all_finite(loss, f"Nonfinite {self.name} loss")
            grads = tape.gradient(loss, self.params)
            monitor = self.name in ("lightgcn", "hccf")
            if monitor:
                norm = tf.debugging.check_numerics(tf.linalg.global_norm(grads), "Nonfinite baseline gradient")
                with tf.control_dependencies([norm]):
                    opt.apply_gradients(zip(grads, self.params))
                return tf.stack([bpr, aux, norm])
            opt.apply_gradients(zip(grads, self.params))
            if self.name == "recdcl":
                self.ema.assign(EMA_DECAY * self.ema + (1. - EMA_DECAY) * tf.stop_gradient(z))
        for epoch in range(start_epoch,c.epochs):
            train_tick=perf_counter()
            count=0
            if self.name=="sgl":
                self._rng_step=tf.constant(epoch*10000,tf.int32)
                for stream,v in enumerate(self._sgl_views):v.assign(self._dropped_adj(stream).values)
            users=sampler.epoch_users(c.users_per_epoch)
            for start in range(0,len(users),c.batch_size):
                uids,items=sampler.pairs(users[start:start+c.batch_size],c.samples_per_user)
                n=len(uids)//2
                if not n:continue
                last = step(tf.constant(uids[:n],tf.int32),tf.constant(items[:n],tf.int32),tf.constant(items[n:],tf.int32),tf.constant(epoch*10000+start//c.batch_size,tf.int32))
                count+=n
            if count and self.name in ("lightgcn","hccf") and epoch+1 in (1,2,10,20,40,80,120):
                bpr,aux,norm=last.numpy().tolist()
                rms=float(tf.sqrt(tf.reduce_mean(tf.square(self.emb))).numpy())
                print(self.name,"epoch",epoch+1,"last batch BPR",bpr,"weighted SSL",aux,"gradient norm",norm,"embedding RMS",rms,flush=True)
            counts.append(count)
            print(f"{self.name} seed={c.seed} epoch={epoch + 1}/{c.epochs} pairs={count} train_seconds={perf_counter()-train_tick:.3f}", flush=True)
            if checkpoint is not None and curve_schedule.due(epoch+1,(2,10,20,40,80,120)):
                z=self._encode().numpy()
                self.U,self.I=z[:self.nu],z[self.nu:]
                checkpoint(epoch+1,self)
            if resume_path is not None:ec.save(resume_path,dict(epoch=epoch+1,elapsed_seconds=prior+perf_counter()-begin,variable_count=len(variables),counts=counts,learning_curve=checkpoint.curve if checkpoint else [],**ec.sampler_metadata(sampler)),ec.pack_variables(variables,[v.numpy() for v in variables]))
        z = self._encode().numpy()
        if not np.isfinite(z).all():
            raise ValueError(f"Nonfinite {self.name} factors")
        self.U, self.I = z[:self.nu], z[self.nu:]
        self.audit=sampler.ledger()
        return counts

    def recommend_batch(self, users, seen):
        if self.name != "ncf":
            scores = self.U[users] @ self.I.T
            return [shortlist(row, seen[u].indices)[:20] for u, row in zip(users, scores)]
        w1, b1 = self.w1.numpy(), self.b1.numpy()
        w2, b2 = self.w2.numpy(), self.b2.numpy()
        d = self.U.shape[1]
        out = []
        item_proj = self.I @ w1[d:] + b1
        for u in users:
            u_vec = self.U[u]
            dot = u_vec @ self.I.T
            h = np.maximum(0.0, item_proj + (u_vec @ w1[:d]))
            scores = dot + (h @ w2 + b2).ravel()
            out.append(shortlist(scores, seen[u].indices)[:20])
        return out


def _fit_single(name, cfg, train, params, context=None, checkpoint=None,resume_path=None):
    if name == "genremf":
        from .genre_mf import GenreMF
        from .training import row_normalize
        if context is None:
            raise ValueError("GenreMF needs item genre context")
        features = row_normalize(context)
        model = GenreMF(replace(cfg, **params), train, features, row_normalize(train @ features))
        pairs=model.fit(checkpoint=checkpoint,resume_path=resume_path)
        return model,pairs,model.audit
    if name == "hpcf":
        hcfg = replace(cfg, learning_rate=params["learning_rate"], regularization=params["regularization"])
        audit=[]
        def hook(e,z):checkpoint(e,Factors(*z))
        if checkpoint:hook.curve=checkpoint.curve
        u,i=train_factors(train,hcfg,audit=audit,checkpoint=hook if checkpoint else None,resume_path=resume_path)
        return Factors(u,i),[e["pairs"] for e in audit],audit
    model = EqualBudgetBaseline(name, cfg, train, **params)
    pairs = model.fit(checkpoint=checkpoint,resume_path=resume_path)
    return model,pairs,model.audit


class FrozenBaseline:
    def __init__(self,arrays):
        self.U=arrays["U"];self.I=arrays["I"]
        self.arrays=arrays
    def recommend_batch(self,users,seen):
        a=self.arrays
        if "w1" not in a:
            return [shortlist(row,seen[u].indices)[:20] for u,row in zip(users,self.U[users]@self.I.T)]
        d=self.U.shape[1]
        ip=self.I@a["w1"][d:]+a["b1"]
        out=[]
        for u in users:
            v=self.U[u];score=v@self.I.T+(np.maximum(0.,ip+v@a["w1"][:d])@a["w2"]+a["b2"]).ravel()
            out.append(shortlist(score,seen[u].indices)[:20])
        return out

def freeze_baseline(model,name):
    arrays=dict(U=model.users,I=model.items) if isinstance(model,Factors) else dict(U=model.U,I=model.I)
    if name=="ncf":
        arrays.update({k:getattr(model,k).numpy() for k in ("w1","b1","w2","b2")})
    return FrozenBaseline(arrays)

def file_digest(path):
    with Path(path).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def tune_and_fit(name,cfg,train,val,test,*,grid=None,expected_pairs=None,context=None,expected_audit=None,validation_only=False,cache_dir=None,diagnostic=False,measure_fit=None,frozen_only=False):
    """Every trial evaluates validation only. A completed trial can resume without retraining."""
    candidates=list(default_grid(name) if grid is None else grid)
    if frozen_only and len(candidates)!=1:raise ValueError("Frozen campaign expects one configuration")
    empty=sparse.csr_matrix(train.shape,dtype=np.float32)
    cache=Path(cache_dir) if cache_dir is not None else None
    if cache is not None:cache.mkdir(parents=True,exist_ok=True)
    trials=[];best=None;best_model=None;best_index=None;best_metrics=None
    from .metrics import ranking_totals
    eligible=np.flatnonzero((val.getnnz(1)>0)&(train.shape[1]-train.getnnz(1)>=20))
    panel=np.sort(np.random.default_rng(2024).choice(eligible,min(2048,len(eligible)),replace=False)) if diagnostic else []
    for k,params in enumerate(candidates):
        vm=None
        row_path=cache/f"trial{k}.json" if cache is not None else None
        fp=cache/f"trial{k}.npz" if cache is not None else None
        if row_path is not None and row_path.exists():
            row=json.loads(row_path.read_text())
            if row["params"]!=params or file_digest(fp)!=row["factor_sha256"]:raise ValueError("Baseline trial identity mismatch")
            with np.load(fp,allow_pickle=False) as z:model=FrozenBaseline({n:z[n] for n in z.files})
        else:
            tick=perf_counter()
            curve=[]
            def checkpoint(epoch,model):
                recall=ndcg=0.
                ranker=FullRank(model,train)
                for start in range(0,len(panel),128):
                    users=panel[start:start+128]
                    result=np.asarray(ranker.recommend_batch(users))
                    a,b=ranking_totals(result,users,{u:val[u].indices for u in users})
                    recall+=a;ndcg+=b
                curve.append(dict(epoch=epoch,users=len(panel),recall=float(recall/len(panel)),ndcg=float(ndcg/len(panel)),split="validation_fixed_panel"))
            checkpoint.curve=curve
            ep_path=cache/f"trial{k}_epoch.npz" if cache is not None else None
            prior=ec.elapsed(ep_path)
            fn=lambda:_fit_single(name,cfg,train,params,context,checkpoint if diagnostic else None,resume_path=ep_path)
            if measure_fit is None:
                fitted,pairs,audit=fn();resources={}
            else:
                (fitted,pairs,audit),resources=measure_fit(fn)
            model=freeze_baseline(fitted,name);del fitted
            fit_seconds=prior+perf_counter()-tick
            vm={"ndcg":None,"recall":None} if frozen_only else evaluate(model,train,empty,val,context=context)
            row=dict(params=params,learning_curve=curve,resources=resources,val_ndcg=vm["ndcg"],val_recall=vm["recall"],pairs=pairs,audit=audit,fit_seconds=fit_seconds,seconds=prior+perf_counter()-tick)
            if expected_audit is not None and audit!=expected_audit:raise ValueError("Actual ordered pair/update audit mismatch: "+name)
            if row_path is not None:
                tmp=fp.with_suffix(".tmp.npz");np.savez_compressed(tmp,**model.arrays);tmp.replace(fp)
                row["factor_sha256"]=file_digest(fp)
                tmp=row_path.with_suffix(".tmp");tmp.write_text(json.dumps(row,allow_nan=False));tmp.replace(row_path)
                ec.clear(ep_path)
        if expected_pairs is not None and row["pairs"]!=expected_pairs:raise ValueError("Unmatched training workload")
        if expected_audit is not None and row["audit"]!=expected_audit:raise ValueError("Ordered pair/update mismatch")
        trials.append(row)
        if best is None or row["val_ndcg"]>best["val_ndcg"]:best=row;best_model=model;best_index=k;best_metrics=vm
        print(name,"trial",k,"validation",row["val_ndcg"],flush=True)
    tick=perf_counter()
    if validation_only and best_metrics is not None:
        result=best_metrics
    else:
        result=evaluate(best_model,train,empty,val,context=context) if validation_only else evaluate(best_model,train,val,test,context=context)
    result.update(pairs=best["pairs"],audit=best["audit"],metric_split="validation" if validation_only else "test",
        **best.get("resources",{}),selected_trial=best_index,fit_seconds=best["fit_seconds"],selected_fit_seconds=best["fit_seconds"],all_trial_fit_seconds=sum(r["fit_seconds"] for r in trials),tuning_seconds=None if frozen_only else sum(r["seconds"] for r in trials),
        evaluation_seconds=perf_counter()-tick+(max(0.,best["seconds"]-best["fit_seconds"]) if validation_only and best_metrics is not None else 0.),tuning_trials=0 if frozen_only else len(trials),selected_hyperparameters=best["params"],validation_ndcg=best["val_ndcg"],trials=trials)
    return result
