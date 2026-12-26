"""Fresh TensorFlow worker for each hybrid screen arm."""
from experiments.historical_fusion_worker import initialize

if __name__=="__main__":
    identity=initialize(4)
    from experiments.quality_attention_shapley import parse_args,worker
    worker(parse_args(worker_mode=True),identity)
