"""Run the core DyHuCoG thesis experiments using their original implementations."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
STAGES = ("baseline_check", "preflight", "diagnostic", "validation120")


def launch(command, cwd, dry_run=False, env=None):
    print(shlex.join(map(str, command)), flush=True)
    if not dry_run:
        subprocess.run(list(map(str, command)), cwd=cwd, env=env, check=True)


def reference(args):
    folder = ROOT / "runs" / "reference" / args.dataset / args.run_id
    if not args.dry_run:
        folder.mkdir(parents=True, exist_ok=True)
    def run(stage, extra=()):
        output = folder / (stage + ".json")
        launch(["modal", "run", "scripts/stage_c_preflight_modal.py",
                "--dataset", args.dataset, "--stage", stage, "--run-id",
                args.run_id, "--output", output, *extra], ROOT / "reference", args.dry_run)
        if not args.dry_run:
            return json.loads(output.read_text())
    if args.review:
        if args.dry_run:
            print("Campaign requires completed diagnostic and validation reports.")
            return
        reports = [json.loads((folder / (s + ".json")).read_text()) for s in STAGES[2:]]
        if not all(r["complete"] for r in reports) or not reports[1]["budget_forecast"]["within_budget"]:
            raise SystemExit("Complete validation and review its budget forecast first.")
        run("campaign", ["--review", args.review, "--diagnostic-sha",
                         reports[0]["summary_sha256"], "--validation-sha", reports[1]["summary_sha256"]])
    else:
        for stage in STAGES:
            report = run(stage)
            if report is not None and not report["complete"]:
                print("Stage incomplete; repeat the command with the same run ID.")
                return
        print("Review diagnostic.json and validation120.json before starting the campaign.")


def loss(args):
    source = ROOT / ("ml1m-loss" if args.dataset == "ml1m" else "amazon-loss")
    env = dict(os.environ, OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    if args.dataset == "amazon":
        env.update(DYHUCOG_GATE_SOLVER="isolated_lbfgsb", DYHUCOG_LIGHTGCL_SVD="isolated_arpack",
                   NVIDIA_TF32_OVERRIDE="0")
    command = [sys.executable, "-u", "run_loss.py"]
    if args.smoke:
        launch(command + ["--smoke"], source, args.dry_run, env)
        return
    if args.data is None:
        raise SystemExit("--data is required")
    if args.dataset == "ml1m" and args.assignments is None:
        raise SystemExit("--assignments is required for MovieLens-1M")
    assignment = args.assignments if args.dataset == "ml1m" else (
        args.base or ROOT / "results" / "amazon-l4")
    output = args.output or ROOT / "runs" / source.name
    primary = args.primary or output / "unused-primary"
    launch(command + [args.data.resolve(), assignment.resolve(), output.resolve(), primary.resolve()],
           source, args.dry_run, env)


def slate(args):
    source = ROOT / "slate"
    output = args.output or ROOT / "runs" / "r56"
    launch([sys.executable, "replications/replay_v17.py", "--repo", source,
            "--data", args.data.resolve(), "--policy", ROOT / "results/v17/replay/policy.json",
            "--out", output.resolve(), "--mode", "confirm", "--device", args.device,
            "--threads", args.threads, "--hours", args.hours], source, args.dry_run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="study", required=True)
    p = subs.add_parser("reference", help="Controlled benchmark on Modal")
    p.add_argument("--dataset", choices=["ml1m", "amazon"], required=True)
    p.add_argument("--run-id", default="stage-c-v2")
    p.add_argument("--review", help="Explicit approval after reviewing validation and budget")
    p.set_defaults(func=reference)
    p = subs.add_parser("loss", help="Five-seed native Shapley loss weighting")
    p.add_argument("--dataset", choices=["ml1m", "amazon"], required=True)
    p.add_argument("--data", type=Path)
    p.add_argument("--assignments", type=Path)
    p.add_argument("--base", type=Path, help="Amazon validated diagnostic receipts")
    p.add_argument("--output", type=Path)
    p.add_argument("--primary", type=Path, help="Optional compatible Uniform fit receipts")
    p.add_argument("--smoke", action="store_true")
    p.set_defaults(func=loss)
    p = subs.add_parser("slate", help="Frozen Shapley list-construction validation")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--hours", type=float, default=8)
    p.set_defaults(func=slate)
    for p in subs.choices.values():
        p.add_argument("--dry-run", action="store_true", help="Print commands without running")
    args = parser.parse_args()
    if args.study == "reference" and (not args.run_id or
        any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in args.run_id)
        or len(args.run_id) > 64):
        parser.error("Invalid run ID")
    args.func(args)


if __name__ == "__main__":
    main()
