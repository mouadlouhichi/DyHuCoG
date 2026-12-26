"""Isolate TensorFlow initialization from the CPU coordinator."""
import sys

if __name__=="__main__":
    if "--synthetic" not in sys.argv:
        from experiments.historical_fusion_worker import initialize
        initialize(4)
    from experiments.backbone_optimization_screen import parse,fit
    fit(parse(worker=True))
