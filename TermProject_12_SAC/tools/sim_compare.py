"""Compare a real trial with the training simulator, step by step.

For every policy step in a trial log (policy_node CSV with target_* and measured_* columns)
the simulator is put in the measured pose, driven to the same target exactly as during
training (linear command ramp over 80 ms, then held, 0.1 s per step), and its pose after
0.1 s is compared with the real pose measured at the next step.

    cd TermProject_12_SAC/sac_lab
    uv run python ../tools/sim_compare.py ../logs/trial_XXXX.csv

Prints, per joint: mean commanded step, the share of each commanded step the real arm and
the simulated arm actually moved in 0.1 s, the real steady error after a step, and the
tool-point difference between real and simulated motion.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'sac_lab'))
import week12_sac  # noqa: E402,F401  (selects MUJOCO_GL before mujoco is imported)
import mujoco  # noqa: E402
from week12_sac.env import Env  # noqa: E402
from week12_sac.control import tip  # noqa: E402

NAMES = ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper')
MIN_STEP = .01  # rad; smaller commanded steps are not used for the step-share figures


def load(path):
    with open(path, newline='') as stream:
        rows = list(csv.DictReader(stream))
    if not rows or f'measured_{NAMES[0]}' not in rows[0]:
        raise SystemExit('Log has no measured_* columns; record a trial with the current policy_node.py')
    target = np.array([[float(r[f'target_{n}']) for n in NAMES] for r in rows])
    measured = np.array([[float(r[f'measured_{n}']) for n in NAMES] for r in rows])
    elapsed = np.array([float(r['elapsed_s']) for r in rows])
    return target, measured, elapsed


def simulate_step(env, q, q_previous, dt_previous, jaw_command, target):
    m, d = env.m, env.d
    d.qpos[:6] = q
    d.qvel[:] = 0.
    if q_previous is not None and dt_previous > 0:
        d.qvel[:6] = (q - q_previous) / dt_previous
    mujoco.mj_forward(m, d)
    start = q.copy()
    start[5] = jaw_command
    for k in range(5):  # identical to the training environment
        d.ctrl[:] = start + (target - start) * ((k + 1) / 5)
        for _ in range(10):
            mujoco.mj_step(m, d)
    return d.qpos[:6].copy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('log', type=Path)
    args = parser.parse_args()
    target, measured, elapsed = load(args.log)
    env = Env()
    env.reset(0)
    # Keep the cube out of the way: this compares arm and jaw dynamics only.
    cube = env.m.body(env.body).jntadr[0]
    env.d.qpos[env.m.jnt_qposadr[cube]:env.m.jnt_qposadr[cube] + 3] = (1.0, 1.0, .05)

    real_share = [[] for _ in NAMES]
    sim_share = [[] for _ in NAMES]
    steps = [[] for _ in NAMES]
    real_error = [[] for _ in NAMES]
    tool_gap = []
    periods = np.diff(elapsed)
    for k in range(len(target) - 1):
        q = measured[k]
        q_previous = measured[k - 1] if k > 0 else None
        dt_previous = periods[k - 1] if k > 0 else 0.
        jaw_command = target[k - 1][5] if k > 0 else q[5]
        predicted = simulate_step(env, q, q_previous, dt_previous, jaw_command, target[k])
        real_next = measured[k + 1]
        tool_gap.append(np.linalg.norm(tip(real_next) - tip(predicted)) * 1000)
        for j in range(6):
            commanded = target[k][j] - q[j]
            if abs(commanded) < MIN_STEP:
                continue
            steps[j].append(abs(commanded))
            real_share[j].append((real_next[j] - q[j]) / commanded)
            sim_share[j].append((predicted[j] - q[j]) / commanded)
            real_error[j].append(abs(target[k][j] - real_next[j]))

    print(f'{args.log.name}: {len(target)} steps, policy period {np.median(periods) * 1000:.0f} ms '
          f'(p95 {np.percentile(periods, 95) * 1000:.0f} ms)')
    print(f'{"joint":14s} {"steps":>5s} {"mean step":>10s} {"real moved":>11s} {"sim moved":>10s} {"real left after 0.1 s":>22s}')
    for j, name in enumerate(NAMES):
        if not steps[j]:
            print(f'{name:14s} {0:5d}')
            continue
        print(f'{name:14s} {len(steps[j]):5d} {np.degrees(np.mean(steps[j])):8.1f}deg '
              f'{100 * np.median(real_share[j]):10.0f}% {100 * np.median(sim_share[j]):9.0f}% '
              f'{np.degrees(np.median(real_error[j])):20.1f}deg')
    print(f'tool point, real vs simulated after each step: median {np.median(tool_gap):.1f} mm, '
          f'p90 {np.percentile(tool_gap, 90):.1f} mm')
    print('gripper rows include squeezing the cube, where neither reaches its command.')


if __name__ == '__main__':
    main()
