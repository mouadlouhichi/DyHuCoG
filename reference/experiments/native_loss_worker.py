"""Fresh TensorFlow process for each frozen native-loss arm."""
from experiments.historical_fusion_worker import initialize

if __name__=="__main__":
    identity=initialize(4)
    from experiments.native_loss_recovery import parse_args, worker
    worker(parse_args(worker_mode=True),identity)
