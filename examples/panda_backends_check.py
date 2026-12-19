"""Equivalence check and benchmark of the fabric planner's evaluation backends (panda example).

    python panda_backends_check.py                 # casadi vs native; cusadi2 too if it is importable
    python panda_backends_check.py --fp32          # cusadi2 in float32 (much faster on consumer GPUs)
    python panda_backends_check.py --batches 1 64 1024 16384

What it prints
  1. closed-loop equivalence: the same states are fed to every backend along the example's own trajectory
  2. single-instance cost of planner.compute_action (the call made once per control step)
  3. batched cost per call and per instance (casadi loop / native loop / cusadi2 one launch)
Timings are medians over many calls; the cusadi2 numbers include host->device copy, kernel, device->host
copy and JAX dispatch, because that is what a numpy control loop pays.
"""
import argparse
import logging
import time

import numpy as np

import panda_mujoco as pm
from dynfabrics.casadi_backend.casadi_backend_type import CasadiBackendType


def scene_arguments(goal, obstacles):
    sub = goal.sub_goals()
    return {
        **{f"x_ref_goal_{i}_leaf": g.position() for i, g in enumerate(sub)},
        **{f"xdot_ref_goal_{i}_leaf": g.velocity() for i, g in enumerate(sub)},
        **{f"xddot_ref_goal_{i}_leaf": g.acceleration() for i, g in enumerate(sub)},
        **{f"weight_goal_{i}": g.weight() for i, g in enumerate(sub)},
        **{f"radius_obst_{i}": o.size()[0] for i, o in enumerate(obstacles)},
        **{f"x_obst_{i}": o.position() for i, o in enumerate(obstacles)},
        "radius_body_attachment": 0.01,
        "constraint_0": np.array([0.0, 0.0, 1.0, -0.1]),
    }


def median_us(fn, n, warmup=20):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return float(np.median(ts)) * 1e6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 16, 256, 4096])
    ap.add_argument("--steps", type=int, default=1500, help="closed-loop steps for the equivalence check")
    ap.add_argument("--fp32", action="store_true", help="cusadi2 in float32")
    args = ap.parse_args()
    logging.disable(logging.WARNING)

    env, goal, obstacles = pm.initialize_environment(render=False)
    scene = scene_arguments(goal, obstacles)
    cu_opts = {"dtype": np.float32 if args.fp32 else np.float64}

    # ---- 1. equivalence along the example's closed loop ----------------------------------------------
    backends = [CasadiBackendType.CASADI, CasadiBackendType.NATIVE]
    planners = {b: pm.set_planner(env, goal, obstacles, env.dt, backend=b) for b in backends}
    try:
        cusadi2_backend = CasadiBackendType.CUSADI2
        planners[cusadi2_backend] = pm.set_planner(env, goal, obstacles, env.dt,
                                                   backend=cusadi2_backend, backend_options=cu_opts)
        if planners[cusadi2_backend]._funs._fast.uses_serial_kernel:
            print(f"note: {cusadi2_backend.name} fell back to the serial kernel (plan does not fit shared memory)")
        backends.append(cusadi2_backend)
    except Exception as e:  # no GPU / cusadi2 not installed
        print(f"cusadi2 backend not available here ({type(e).__name__}: {str(e)[:100]}); skipping it")
    worst = {b: 0.0 for b in backends[1:]}
    env.step(np.zeros(len(env.joint_ids)))
    for _ in range(args.steps):
        q, qd = env.robot_qpos(), env.robot_qvel()
        ref = planners[CasadiBackendType.CASADI].compute_action(q=q.copy(), qdot=qd.copy(), base_transform=np.eye(4),
                                                                **scene)
        for b in backends[1:]:
            a = planners[b].compute_action(q=q.copy(), qdot=qd.copy(), base_transform=np.eye(4), **scene)
            worst[b] = max(worst[b], float(np.abs(a - ref).max()))
        env.step(ref)
    print(f"\n[1] max |action - action_casadi| over {args.steps} closed-loop steps:",
          {b: f"{v:.1e}" for b, v in worst.items()})

    # ---- 2. single instance ------------------------------------------------------------------------------
    q, qd = env.robot_qpos(), env.robot_qvel()
    print("\n[2] compute_action, one instance (median us/call):")
    for b in backends:
        t = median_us(lambda: planners[b].compute_action(q=q, qdot=qd, base_transform=np.eye(4), **scene), 3000)
        print(f"    {b:8s} {t:8.1f}")

    # ---- 3. batches --------------------------------------------------------------------------------------
    rng = np.random.default_rng(0)
    home = np.array([0, -1.57079, 0, 1.57079, -0.7853, 0.04, 0.04])
    print("\n[3] batched compute_action (median us per call | us per instance):")
    print(f"    {'B':>6s} " + " ".join(f"{b:>22s}" for b in ["casadi loop", CasadiBackendType.NATIVE] +
                                       ([CasadiBackendType.CUSADI2] if CasadiBackendType.CUSADI2 in backends else [])))
    for B in args.batches:
        qB = home + rng.uniform(-0.05, 0.05, (B, 7)) * np.array([1, 1, 1, 1, 1, 0, 0])
        qdB = rng.uniform(-0.05, 0.05, (B, 7))
        batched_args = dict(scene)
        batched_args["x_ref_goal_0_leaf"] = np.asarray(scene["x_ref_goal_0_leaf"]) + rng.uniform(-0.05, 0.05, (B, 3))
        cells = []
        # casadi: B separate calls of the batch-1 planner
        p1 = planners[CasadiBackendType.CASADI]
        n_c = max(3, min(200, 20000 // B))
        t = median_us(lambda: [p1.compute_action(q=qB[i], qdot=qdB[i], base_transform=np.eye(4), **{
            **scene, "x_ref_goal_0_leaf": batched_args["x_ref_goal_0_leaf"][i]}) for i in range(B)], n_c, warmup=1)
        cells.append(t)
        for be, opts in ((CasadiBackendType.NATIVE, None), (CasadiBackendType.CUSADI2, cu_opts)):
            if be not in backends:
                continue
            pB = pm.set_planner(env, goal, obstacles, env.dt, backend=be, batch_size=B, backend_options=opts)
            n_b = max(5, min(500, 50000 // B)) if be == CasadiBackendType.NATIVE else 300
            cells.append(median_us(lambda: pB.compute_action(q=qB, qdot=qdB, **batched_args), n_b, warmup=3))
        print(f"    {B:6d} " + " ".join(f"{c:12.0f} |{c / B:8.1f}" for c in cells))
    env.close()


if __name__ == "__main__":
    main()
