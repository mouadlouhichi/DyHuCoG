"""Stages 0–3 only: isolated seed-2024 Amazon cross-user learning probe."""

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.stats import norm

from dyhucog import epoch_checkpoint as ec
from dyhucog.data import fingerprint, reviewer_data
from dyhucog.experiment import EncoderConfig, ResourceMeter, expected_ledger, write
from dyhucog.native import training as tr
from .cross_user_coalitions import build_groups, partition, triplets
from .cross_user_shapley import ARMS, allocations, matched_weights, monte_carlo, prefix_masks
from .cross_user_training import SharedEncoder, factor_parity, shadow_context
from .cross_user_utility import beneficiaries, exact_catalogue, smooth_panel


REF = "e7d7ab13b20b45313b7296da3fae51af066cc3e6"
HISTORICAL_SUMMARY = "b9363fbe5ba11030acdf541e1a09d21ab781953a748a2129c7b787eac5fb9c16"
PRIMARY = ("uniform", "within", "random_cross", "shuffle", "gradient_initial", "gradient_pathwise", "banzhaf")
AUDIT_MASKS = (0, 1, 2, 3, 5, 15, 51, 85, 127, 170, 254, 255)


@dataclass(frozen=True)
class Design:
    seed: int = 2024
    panel_users: int = 3072
    donor_pool: int = 192
    utility_users: int = 96
    beneficiaries: int = 4
    blocks: int = 2
    steps: int = 3
    eta: float = .05
    permutations: int = 50
    reference_epochs: int = 40
    # Used only by the next-stage decision; never as a small-probe threshold.
    validation_target_ndcg: float = .002


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def ident(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def receipt(path, identity, create):
    """Atomic restart unit; exclude partial and mismatched records."""
    if path.exists():
        old = read(path)
        if old["identity"] != identity or ident(old["payload"]) != old["sha"]:
            raise ValueError(f"Incompatible or corrupt CU receipt: {path.name}")
        return old["payload"]
    payload = create()
    write(path, {"identity": identity, "payload": payload, "sha": ident(payload)})
    return payload


def time_guard(deadline):
    if monotonic() >= deadline:
        raise TimeoutError("CU diagnostic budget exhausted; completed units can resume")


def episode_result(model, ep, pairs, panel, exact_targets, base, train, design, seed, full, audit, deadline):
    n = len(ep.players)
    if n != 8:
        raise ValueError("This diagnostic declares eight players per episode")
    rng = np.random.default_rng(seed)
    orders = np.asarray([rng.permutation(n) for _ in range(design.permutations)])
    table = np.full(1 << n, np.nan)
    table[0] = 0.
    model.reset()
    q0 = model.utility(panel)
    masks = list(range(1, 1 << n)) if full else np.unique(prefix_masks(orders)).tolist()
    ranks = {0: float(exact_catalogue(base, train, exact_targets)[:, 0].mean())} if audit else {}
    audit_masks = set(AUDIT_MASKS) if audit else set()
    steps = 0
    # Bounded batches of stateful V4 passes: only one full encoder state is
    # resident on the GPU, with all beneficiaries vectorized within each pass.
    for start in range(0, len(masks), 16):
        time_guard(deadline)
        for mask in masks[start:start+16]:
            weights = ((mask >> np.arange(n)) & 1).astype(np.float32)
            model.trajectory(pairs, weights, design.eta, design.steps)
            steps += design.steps
            table[mask] = model.utility(panel) - q0
            if mask in audit_masks:
                ranks[mask] = float(exact_catalogue(model.factors(), train, exact_targets)[:, 0].mean())
    phi = monte_carlo(table, orders)
    if not np.isclose(phi.sum(), table[-1], atol=1e-10, rtol=0):
        raise ValueError("Permutation efficiency failed")
    result = dict(edge=ep.edge, players=ep.players, utility_users=panel.users.tolist(),
                  masks=masks, values=table[masks].tolist(), permutations=orders.tolist(),
                  mc=phi.tolist(), steps=steps, efficiency_error=float(abs(phi.sum() - table[-1])))
    if full:
        exact, banz, d = allocations(table, n)
        if not np.isclose(exact.sum(), table[-1], atol=1e-10, rtol=0):
            raise ValueError("Exact Shapley efficiency failed")
        initial, path = model.gradient_controls(pairs, panel, design.eta, design.steps)
        higher = np.asarray([i.bit_count() >= 3 for i in range(len(d))])
        result.update(exact=exact.tolist(), banzhaf=banz.tolist(), singleton=table[1 << np.arange(n)].tolist(),
                      gradient_initial=initial.tolist(), gradient_pathwise=path.tolist(),
                      mc_exact_rmse=float(np.sqrt(np.mean((phi-exact)**2))),
                      mc_exact_order_agreement=float(np.mean(np.argsort(phi) == np.argsort(exact))),
                      order3plus_fraction=float(np.abs(d[higher]).sum() / max(np.abs(d).sum(), 1e-15)))
    if ranks:
        result["fidelity"] = [[m, float(table[m]), value-ranks[0]] for m, value in sorted(ranks.items())]
    return result


def report(folds):
    observed = [f["metrics"] for f in folds]
    n = sum(len(f["uniform"]) for f in observed)
    means = {k: np.concatenate([f[k] for f in observed]).mean(axis=0).tolist() for k in ARMS}
    z = float(norm.ppf(1-.05/(2*len(PRIMARY))))
    contrasts = {}
    for k in ARMS:
        if k == "hyperedge":
            continue
        x = [np.asarray(f["hyperedge"])[:, 0]-np.asarray(f[k])[:, 0] for f in observed]
        d = np.concatenate(x)
        # Conditions on the fitted interventions; no seed-level inference.
        se = np.sqrt(sum(len(y)*y.var(ddof=1) for y in x if len(y) > 1))/n
        mean = float(d.mean())
        width = (z if k in PRIMARY else 1.96)*float(se)
        contrasts[k] = dict(mean=mean, conditional_ci95=[mean-width, mean+width],
                            simultaneous_primary=k in PRIMARY, fold_means=[float(y.mean()) for y in x])
    audits = [row for f in folds for ep in f["games"] for row in ep.get("fidelity", []) if row[0]]
    informative = [(s, e) for _, s, e in audits if abs(e) > 1e-12]
    direction = sum(np.sign(s) == np.sign(e) for s, e in informative) / len(informative) if informative else None
    checks = {k: contrasts[k]["conditional_ci95"][0] > 0 and min(contrasts[k]["fold_means"]) > 0 for k in PRIMARY}
    checks["smooth_exact_audit"] = len(informative) >= 4 and direction >= .60
    return dict(means_ndcg_recall=means, ndcg_contrasts=contrasts, checks=checks,
                recommend_one_seed_validation=all(checks.values()),
                fidelity=dict(comparisons=len(audits), informative=len(informative), sign_agreement=direction),
                panel_users=n, independent_seed_count=1,
                warning="Conditional descriptive intervals from two interventions on one training-only split. "
                        "Not a full validation or confirmation result.")


def diagnostic(tf, train, out, config, design, deadline, prior_reference=None):
    core, folds = partition(train, design.seed, design.panel_users, design.donor_pool, design.utility_users)
    context = shadow_context(core)
    policy = tr.RefreshConfig(weight_spread=.20, ema=.50, credit_workers=1, permutations=design.permutations)
    checkpoint = out/"reference_epoch.npz"
    declaration = {"core": fingerprint(core), "context": fingerprint(context), "config": asdict(config),
                   "design": asdict(design)}
    receipt(out/"reference_identity.json", ident(declaration), lambda: declaration)
    started = monotonic()
    audit = []
    ref = tr.EdgeRefresher(core, context, policy)
    time_guard(deadline)
    expected = expected_ledger(core, config)
    if prior_reference is not None and not checkpoint.exists():
        old = prior_reference/"reference_identity.json"
        previous = receipt(old, ident(declaration), lambda: declaration) if old.is_file() else None
        if previous != declaration:
            raise ValueError("Prior reference split, design or configuration differs")
        previous_checkpoint = prior_reference/"reference_epoch.npz"
        meta, arrays = ec.load(previous_checkpoint)
        if not meta or meta["epoch"] != config.epochs or meta["ledger"] != expected:
            raise ValueError("Prior reference is incomplete or has a different training workload")
        ec.save(checkpoint, meta, arrays)
        write(out/"reference_reuse.json", dict(checkpoint_sha256=digest(previous_checkpoint),
                                             reference_identity_sha256=digest(old)))
    fitted, *_ = tr.train_weighted(core, config, ref, "uniform", resume_path=checkpoint, audit=audit)
    if audit != expected:
        raise ValueError("V4 uniform reference ledger differs from declared workload")
    elapsed_reference = monotonic() - started
    meter = ResourceMeter(tf)
    try:
        with tf.compat.v1.Graph().as_default(), SharedEncoder(tf.compat.v1, core, config, ref, checkpoint) as model:
            base = model.factors()
            parity = factor_parity(base, fitted)
            usermem, itemmem = model.membership()
            records = []
            checkpoint_sha = digest(checkpoint)
            for f, donor in enumerate(folds):
                time_guard(deadline)
                consumer = folds[1-f]
                groups = build_groups(donor.donors, usermem, itemmem, design.blocks, design.seed+f)
                ordered = triplets([p for ep in groups["hyperedge"] for p in ep.players], train, design.seed)
                pair_map = {tuple(p[:2]): p for p in ordered}
                targets = {ep.edge: beneficiaries(ep.edge, usermem, consumer.utility, design.beneficiaries)
                           for ep in groups["hyperedge"]}
                panels = {h: smooth_panel(base, train, tgt, design.seed) for h, tgt in targets.items()}
                groups_record = {k: [asdict(ep) for ep in eps] for k, eps in groups.items()}
                block_id = ident(dict(checkpoint=checkpoint_sha, fold=f, design=asdict(design),
                                      groups=groups_record, pairs=ordered.tolist(), targets=targets,
                                      outcome=consumer.outcome))
                # Time-only probe on the actual graph; do not read the metric
                # to choose an episode, step size, or workload. Budget for
                # pending games conservatively, with separate ranking reserve.
                pending = [(name, i) for name, eps in groups.items() for i in range(len(eps))
                           if not (out/f"fold{f}_{name}_{i}.json").exists()]
                if pending:
                    ep = groups["hyperedge"][0]
                    sample = np.stack([pair_map[p] for p in ep.players])
                    model.trajectory(sample, np.ones(8, np.float32), design.eta, design.steps)
                    model.utility(panels[ep.edge])
                    tick = monotonic()
                    for mask in (3, 85, 255):
                        model.trajectory(sample, ((mask >> np.arange(8)) & 1).astype(np.float32),
                                         design.eta, design.steps)
                        model.utility(panels[ep.edge])
                    seconds_per_mask = (monotonic()-tick)/3
                    remaining = (deadline-monotonic()) / (2-f)
                    total_masks = 0
                    for name, i in pending:
                        rng = np.random.default_rng([design.seed, f, i])
                        orders = np.asarray([rng.permutation(8) for _ in range(design.permutations)])
                        total_masks += 255 if name == "hyperedge" else np.unique(prefix_masks(orders)).size
                    estimate = total_masks*seconds_per_mask*1.15
                    write(out/f"fold{f}_budget.json", dict(seconds_per_mask=seconds_per_mask,
                          pending_episodes=len(pending), pending_masks=total_masks,
                          conservative_game_seconds=estimate, seconds_available=remaining))
                    print(f"CU fold {f}: {seconds_per_mask:.4f}s per mask; ≤{estimate:.0f}s games, "
                          f"{remaining:.0f}s available", flush=True)
                    if estimate + 60 > remaining:
                        raise TimeoutError("Measured coalition cost exceeds the declared initial L4 budget")
                rows, priority = [], {k: {} for k in ARMS if k not in ("uniform", "shuffle")}
                for name, eps in groups.items():
                    for j, ep in enumerate(eps):
                        path = out/f"fold{f}_{name}_{j}.json"
                        pair = np.stack([pair_map[p] for p in ep.players])
                        game = receipt(path, ident([block_id, name, j]), lambda: episode_result(
                            model, ep, pair, panels[ep.edge], targets[ep.edge], base, train,
                            design, [design.seed, f, j], name == "hyperedge", name == "hyperedge" and j == 0,
                            deadline))
                        priority[name].update(zip(ep.players, game["mc"]))
                        if name == "hyperedge":
                            for k in ("exact", "banzhaf", "singleton", "gradient_initial", "gradient_pathwise"):
                                priority[k].update(zip(ep.players, game[k]))
                        rows.append(dict(group=name, **game))
                        print(f"CU fold {f} {name} episode {j+1}/{len(eps)}", flush=True)
                model.reset()
                degrees = core.getnnz(axis=0)
                mean, scale, theta, _ = ref.gate
                rng = np.random.default_rng([design.seed, f, 472])
                for ep in groups["within"]:
                    u = ep.players[0][0]
                    players = [i for _, i in ep.players]
                    target = donor.native_targets[u]
                    orders = np.asarray([rng.permutation(len(players)) for _ in range(design.permutations)])
                    game = tr.episode_game(ref.graph, np.asarray(players), np.asarray([target]),
                                           np.setdiff1d(train[u].indices, [target]), base.items,
                                           ref.context, ref.profiles[u], policy)
                    v4 = tr.marginal_values(game, orders, len(players))
                    feats = tr.context_features(ref.graph, core[u].indices, np.asarray(players), ref.degrees)
                    pri = ((feats-mean)/scale) @ theta
                    for k, vals in (("native_v4", v4), ("degree", 1/np.sqrt(np.maximum(1, degrees[players]))),
                                    ("attention", pri), ("random", rng.random(len(players)))):
                        priority[k].update(zip(ep.players, vals.tolist()))
                weights = matched_weights(priority, groups["hyperedge"], ordered, [design.seed, f, 470])
                metrics, displacement = {}, {}
                for k, w in weights.items():
                    def score():
                        time_guard(deadline)
                        model.trajectory(ordered, w, design.eta, design.steps)
                        return dict(metrics=exact_catalogue(model.factors(), train, consumer.outcome).tolist(),
                                    displacement=model.displacement())
                    result = receipt(out/f"fold{f}_arm_{k}.json", ident([block_id, k, w.tolist()]), score)
                    metrics[k], displacement[k] = result["metrics"], result["displacement"]
                records.append(dict(outcome_users=sorted(consumer.outcome), utility_targets=targets,
                                    pairs=ordered.tolist(), pair_sha=ident(ordered.tolist()), groups=groups_record,
                                    metrics=metrics, displacement=displacement, games=rows,
                                    weights={k: w.tolist() for k, w in weights.items()},
                                    coverage=dict(credited=len(ordered), train_interactions=train.nnz,
                                                  donor_pool_interactions=sum(map(len, donor.donors.values())),
                                                  mean_core_item_degree=float(degrees[ordered[:, 1]].mean()),
                                                  mean_catalogue_item_degree=float(degrees.mean()),
                                                  mean_user_membership_by_edge={
                                                      str(h): float(np.mean([usermem[u, h]
                                                                             for ep in groups["hyperedge"] if ep.edge == h
                                                                             for u, _ in ep.players]))
                                                      for h in targets})))
            names = [v.name for v in model.shared]
    finally:
        resources = meter.stop()
    write(out/"folds.json", records)
    return dict(screen=report(records), shared_variables=names, reference_snapshot_parity=parity,
                reference_seconds_session=elapsed_reference,
                measured_seconds_session=monotonic()-started, resource_usage_probe=resources,
                masks_evaluated=sum(len(e["masks"]) for f in records for e in f["games"]),
                coalition_update_steps=sum(e["steps"] for f in records for e in f["games"]),
                outcome_parameter_updates=2*len(ARMS)*design.steps)


def main(args):
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    gpu = tf.config.list_physical_devices("GPU")
    if len(gpu) != 1 or "L4" not in tf.config.experimental.get_device_details(gpu[0]).get("device_name", ""):
        raise ValueError("This launcher requires one NVIDIA L4")
    tf.config.experimental.set_memory_growth(gpu[0], True)
    deadline = monotonic() + args.seconds
    design = Design()
    train, val, test, context, lock = reviewer_data(args.archive, "amazon", "diagnostic")
    if lock["tuning_split"] != fingerprint(train, val, test, context):
        raise ValueError("Pinned Amazon partitions differ from the expected split")
    del val, test, context
    base = args.base/"diagnostic"
    frozen, history, decl = [read(base/f"{k}.json") for k in ("frozen_config", "summary", "declaration")]
    root = Path(__file__).resolve().parents[1]
    locked_files = {str(p.relative_to(root)): digest(p) for p in root.rglob("*.py")
                    if "experimental" not in p.relative_to(root).parts}
    if not (decl["source"] == locked_files and decl["protocol_lock"] == lock
            and decl["split"] == lock["tuning_split"] and decl["epochs"] == 40 and decl["seeds"] == [2024]
            and history["complete"] and history["metric_split"] == "validation"
            and history["frozen_sha256"] == digest(base/"frozen_config.json")
            and frozen["tuning_seed"] == 2024 and frozen["native_lr"] == .001):
        raise ValueError("Incompatible locked Candidate A tuning receipts")
    config = EncoderConfig(seed=design.seed, epochs=design.reference_epochs, learning_rate=frozen["native_lr"],
                           keep_probability=.5, regularization=.01)
    prior = args.prior/"summary.json"
    historical = {"status": "not available"}
    if prior.exists():
        if digest(prior) != HISTORICAL_SUMMARY:
            raise ValueError("Previous Amazon validation summary does not match the audited version")
        old = read(prior)
        for name, sha in old["hashes"].items():
            path = args.prior/name
            if path.resolve().parent != args.prior.resolve() or digest(path) != sha:
                raise ValueError(f"Previous Amazon receipt mismatch: {name}")
        historical = dict(status="verified historical validation only", sha=HISTORICAL_SUMMARY, metrics=old["metrics"])
    declaration = dict(source=REF, locked_source=locked_files, code=args.code, archive=digest(args.archive),
                       protocol=lock, design=asdict(design), reference=asdict(config),
                       tuning={p.name: digest(p) for p in (base/"frozen_config.json", base/"summary.json", base/"declaration.json")},
                       environment=read(args.environment), metric_split="training_only_probe",
                       historical=historical, arms=ARMS, test_used_for_selection=False)
    key = ident(declaration)
    if args.preflight:
        core, folds = partition(train, design.seed, design.panel_users, design.donor_pool, design.utility_users)
        from .cross_user_shapley import allocations
        from dyhucog.native.exact import exact
        example = np.r_[0., np.random.default_rng(42).normal(size=255)]
        np.testing.assert_allclose(allocations(example, 8)[0], exact(example.__getitem__, 8), atol=1e-12)
        write(args.preflight, dict(key=key, declaration=declaration, core=fingerprint(core),
                                   fold_sizes=[[len(f.donors), len(f.utility), len(f.outcome)] for f in folds]))
        return
    if key != args.key:
        raise ValueError("Repeat CU preflight for this source, environment and input")
    out = args.out
    if out.exists() and any(out.iterdir()) and not (out/"declaration.json").is_file():
        raise ValueError("Unbound CU output directory")
    receipt(out/"declaration.json", key, lambda: declaration)
    summary = out/"summary.json"
    if summary.exists():
        result = read(summary)
        if result["key"] != key or any(digest(out/k) != h for k, h in result["hashes"].items()):
            raise ValueError("Completed CU archive integrity mismatch")
        print("CU diagnostic already complete", flush=True)
        return
    prior_reference = None
    if args.reuse_reference:
        old = read(args.reuse_reference/"declaration.json")
        old_declaration = old["payload"]
        if old["sha"] != ident(old_declaration) or any(
            old_declaration[k] != declaration[k]
            for k in ("source", "locked_source", "archive", "protocol", "reference", "tuning")
        ) or any(
            old_declaration["environment"][k] != declaration["environment"][k]
            for k in ("python", "platform", "dependencies")
        ):
            raise ValueError("Cannot reuse incompatible isolated CU reference")
        prior_reference = args.reuse_reference
    result = diagnostic(tf, train, out, config, design, deadline, prior_reference)
    write(summary, dict(complete=True, key=key, metric_split="training_only_probe", **result,
                        hashes={p.name: digest(p) for p in sorted(out.glob("*.json"))}))
    print(json.dumps(result["screen"], indent=2), flush=True)


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "base", "out", "prior", "environment"):
        parser.add_argument("--"+k, type=Path, required=True)
    parser.add_argument("--code", required=True)
    parser.add_argument("--preflight", type=Path)
    parser.add_argument("--reuse-reference", type=Path)
    parser.add_argument("--key")
    parser.add_argument("--seconds", type=float, required=True)
    with threadpool_limits(limits=4):
        main(parser.parse_args())
