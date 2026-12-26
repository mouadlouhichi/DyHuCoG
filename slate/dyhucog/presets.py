"""Declared before V2 real-data runs. Each preset uses its own output root."""
PRESETS={
    "v1-reference":["--version","v1","--schedule","constant","--hard-negatives","1","--credit-schedule","constant","--loss-schedule","constant","--kappa",".4","--ema",".5"],
    "v2-residual":["--version","v2","--no-metadata","--joint-cl","--backbone-loss","0","--local-scale",".2","--kappa",".4"],
    "v2-full":["--version","v2","--schedule","cosine","--hard-negatives","4","--credit-schedule","ramp","--loss-schedule","decay","--kappa",".8","--ema",".35","--local-scale",".3","--backbone-loss",".2"],
    "v2-no-hard":["--version","v2","--schedule","cosine","--hard-negatives","1","--credit-schedule","ramp","--loss-schedule","decay","--kappa",".8","--ema",".35","--local-scale",".3","--backbone-loss",".2"],
    "v2-no-meta":["--version","v2","--schedule","cosine","--hard-negatives","4","--credit-schedule","ramp","--loss-schedule","decay","--kappa",".8","--ema",".35","--local-scale",".3","--backbone-loss",".2","--no-metadata"],
    "v2-constant":["--version","v2","--schedule","constant","--hard-negatives","4","--credit-schedule","ramp","--loss-schedule","constant","--kappa",".8","--ema",".35","--local-scale",".3","--backbone-loss",".2"],
    "v2-credit-weak":["--version","v2","--schedule","cosine","--hard-negatives","4","--credit-schedule","ramp","--loss-schedule","decay","--kappa",".4","--ema",".5","--local-scale",".3","--backbone-loss",".2"],
    "v2-credit-strong":["--version","v2","--schedule","cosine","--hard-negatives","4","--credit-schedule","ramp","--loss-schedule","decay","--kappa","1.2","--ema",".25","--local-scale",".3","--backbone-loss",".2"],
}

# New track, deliberately separate from original V2 root.
PRESETS["v3-full"]=PRESETS["v2-full"]+["--intent-mode","metapath"]
PRESETS["v3-binary"]=PRESETS["v3-full"]+["--view-mode","binary"]
PRESETS["v3-no-hard"]=PRESETS["v2-no-hard"]+["--intent-mode","metapath"]
PRESETS["paper-fixed"]=["--version","v2","--intent-mode","metapath","--schedule","constant","--hard-negatives","1","--lr",".005","--cl-samples","4096"]
PRESETS["paper-fixed-binary"]=PRESETS["paper-fixed"]+["--view-mode","binary"]

PRESETS["paper-fixed-released"]=PRESETS["paper-fixed"]+["--view-mode","released"]

PRESETS["v3-topk"]=PRESETS["v3-full"]+["--view-mode","topk"]
