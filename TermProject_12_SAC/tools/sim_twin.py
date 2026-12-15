"""Run the policy in the training simulator with the cube where YOLO sees it on the real board.

The real trial and this twin start from the same ready pose and the same cube pose, so their
step logs can be laid side by side: where the real arm first leaves the simulated path shows
which part differs (camera XY, joint tracking, board height, grasp).

    # cube pose from YOLO (root practice.md 9.2), then the twin, alongside or after the real trial
    uv run python TermProject_12_SAC/tools/sim_twin.py --view
    # compare the newest twin with the newest real trial log
    uv run python TermProject_12_SAC/tools/sim_twin.py --compare

The twin uses the training simulator as trained: the fitted servo model and command delay (drawn
from --seed), no reading errors. Logs go to TermProject_12_SAC/logs/twin_*.csv.
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'sac_lab'))
import week12_sac  # noqa: E402,F401  (selects MUJOCO_GL before mujoco is imported)
import mujoco  # noqa: E402
from week12_sac.env import MovingJawContactEnv, GOAL, SURFACE  # noqa: E402
from week12_sac.control import tip, pitch  # noqa: E402
from week12_sac.observation import XY_ORIGIN, XY_SCALE  # noqa: E402

LOGS = ROOT / 'logs'
NAMES = ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper')
STEP_S = .1
APART_M = .010  # tool points this far apart = the two runs have separated


def load_actor(path):
    w = np.load(path)

    def act(obs):
        x = np.asarray(obs, dtype=np.float64)
        for i in range(3):
            x = w[f'w{i}'] @ x + w[f'b{i}']
            x = np.maximum(x, 0.) if i < 2 else np.tanh(x)
        return x.astype(np.float32)
    return act


def cube_pose(args):
    if args.xy is not None:
        return args.xy[0], args.xy[1], np.radians(args.yaw), 'command line'
    if not args.pose.exists():
        raise SystemExit(f'{args.pose} not found: run tools/cube_pose.py on the robot first, or give --xy X Y')
    p = json.loads(args.pose.read_text())
    yaw = np.radians(args.yaw) if args.yaw_given else p['yaw']
    return p['x'], p['y'], yaw, f"{args.pose.name} ({p.get('time', '?')})"


def place_cube(env, x, y, yaw, seed):
    """Reset, then put the cube at (x, y, yaw) on the board, as reset() does for a random pose."""
    env.reset(seed=seed)
    e = env.physics
    e.spawn = np.r_[x, y, SURFACE + .0125]
    e.yaw = yaw
    e.d.qpos[6:9] = e.spawn
    e.d.qpos[9:13] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    e.d.qvel[:] = 0.
    mujoco.mj_forward(e.m, e.d)
    e.cube_tracker.reset()
    e.measure()
    if e.touch:
        raise SystemExit('cube pose touches the arm in the ready pose')
    return e.obs()


def run(args):
    act = load_actor(args.actor)
    x, y, yaw, source = cube_pose(args)
    env = MovingJawContactEnv()
    obs = place_cube(env, x, y, yaw, args.seed)
    e = env.physics
    print(f'cube X {x * 1000:.1f} mm  Y {y * 1000:+.1f} mm  yaw {np.degrees(yaw):+.1f} deg  from {source}')
    print(f'servo delay {e.realism.delay_s:.3f} s (seed {args.seed})')
    LOGS.mkdir(parents=True, exist_ok=True)
    out = args.out or LOGS / f"twin_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    viewer = None
    headless = sys.platform.startswith('linux') and not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY'))
    if args.view and headless:
        print('no display (DISPLAY is empty): running without the viewer')
    elif args.view:
        try:
            import mujoco.viewer
            viewer = mujoco.viewer.launch_passive(e.m, e.d)
        except Exception as error:  # no display, or no GLFW
            print(f'viewer unavailable ({error}); running without it')
    events = {}
    with open(out, 'w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['step', 'elapsed_s'] + [f'obs{i}' for i in range(len(obs))] + [f'action{i}' for i in range(5)]
                        + [f'sim_{n}' for n in NAMES] + ['tip_x', 'tip_y', 'tip_z', 'pitch_deg', 'cube_x', 'cube_y', 'cube_h',
                                                         'held', 'milestones'])
        for k in range(args.steps):
            start = time.monotonic()
            a = act(obs)
            row_obs = obs
            obs, reward, success, done, info = env.step(a)
            rs = e.reward_state
            for m in sorted(rs.milestones):
                events.setdefault(m, k)
            writer.writerow([k, round(k * STEP_S, 2), *np.round(row_obs, 5), *np.round(a, 4), *np.round(e.d.qpos[:6], 5),
                             *np.round(e.tip, 5), round(float(np.degrees(e.pitch)), 2), *np.round(e.cube[:2], 5),
                             round(float(e.h), 5), int(rs.held), ' '.join(sorted(rs.milestones))])
            if viewer is not None:
                if not viewer.is_running():
                    break
                viewer.sync()
                time.sleep(max(0., STEP_S - (time.monotonic() - start)))
            if success or done:
                break
    result = 'success' if e.reward_state.success else (e.reason or 'not finished')
    print(f'twin: {result} after {k + 1} steps ({(k + 1) * STEP_S:.1f} s)')
    for m in ('ready', 'grasp', 'lift', 'arrive', 'lower', 'release'):
        if m in events:
            print(f'  {m:8s} step {events[m]:3d} ({events[m] * STEP_S:.1f} s)')
    print(f'saved {out}')
    if viewer is not None:
        print('close the viewer window to quit')
        while viewer.is_running():
            time.sleep(.1)
    return out


def newest(pattern):
    files = sorted(LOGS.glob(pattern), key=lambda p: p.stat().st_mtime)
    if not files:
        raise SystemExit(f'no {pattern} in {LOGS}')
    return files[-1]


def compare(real_path, twin_path):
    with open(real_path, newline='') as stream:
        real = list(csv.DictReader(stream))
    with open(twin_path, newline='') as stream:
        twin = list(csv.DictReader(stream))
    if not real or 'measured_shoulder_pan' not in real[0]:
        raise SystemExit(f'{real_path.name} has no measured_* columns')
    n = min(len(real), len(twin))
    q_real = np.array([[float(r[f'measured_{j}']) for j in NAMES] for r in real[:n]])
    tip_real = np.array([tip(q) for q in q_real])
    pitch_real = np.degrees([pitch(q) for q in q_real])
    tip_twin = np.array([[float(r['tip_x']), float(r['tip_y']), float(r['tip_z'])] for r in twin[:n]])
    a_real = np.array([[float(r[f'action{i}']) for i in range(5)] for r in real[:n]])
    a_twin = np.array([[float(r[f'action{i}']) for i in range(5)] for r in twin[:n]])
    seen = [r for r in real if r.get('detected') == '1'] or real
    cube_real = np.array([float(seen[0]['obs3']), float(seen[0]['obs4'])]) * XY_SCALE + XY_ORIGIN
    cube_twin = np.array([float(twin[0]['cube_x']), float(twin[0]['cube_y'])])
    gap = np.linalg.norm(tip_real - tip_twin, axis=1)
    print(f'real  {real_path.name}  {len(real)} steps')
    print(f'twin  {twin_path.name}  {len(twin)} steps')
    print(f'cube at start: real (camera) X {cube_real[0] * 1000:.1f} Y {cube_real[1] * 1000:+.1f} mm, '
          f'twin X {cube_twin[0] * 1000:.1f} Y {cube_twin[1] * 1000:+.1f} mm')
    apart = np.flatnonzero(gap > APART_M)
    if len(apart):
        k = int(apart[0])
        print(f'tool points first {APART_M * 1000:.0f} mm apart at step {k} ({k * STEP_S:.1f} s): '
              f'real {np.round(tip_real[k] * 1000, 1)} mm, twin {np.round(tip_twin[k] * 1000, 1)} mm')
    else:
        print(f'tool points stay within {APART_M * 1000:.0f} mm for all {n} compared steps')

    def first_close(a):
        idx = np.flatnonzero(a[:, 3] < -.1)
        return int(idx[0]) if len(idx) else None
    print(f'first jaw closing action: real step {first_close(a_real)}, twin step {first_close(a_twin)}')
    print(f'highest tool point: real {tip_real[:, 2].max() * 1000:.0f} mm (step {int(tip_real[:, 2].argmax())}), '
          f'twin {tip_twin[:, 2].max() * 1000:.0f} mm (step {int(tip_twin[:, 2].argmax())})')
    print('\n step   real tool XYZ (mm)        twin tool XYZ (mm)        gap  real/twin pitch   real/twin action XYZ jaw')
    for k in range(0, n, max(1, n // 25)):
        print(f'{k:5d}  {tip_real[k, 0] * 1000:6.0f} {tip_real[k, 1] * 1000:+6.0f} {tip_real[k, 2] * 1000:5.0f}   '
              f'{tip_twin[k, 0] * 1000:6.0f} {tip_twin[k, 1] * 1000:+6.0f} {tip_twin[k, 2] * 1000:5.0f}   '
              f'{gap[k] * 1000:4.0f}   {pitch_real[k]:5.1f}/{float(twin[k]["pitch_deg"]):5.1f}   '
              f'{np.array2string(a_real[k], precision=1, suppress_small=True)} / {np.array2string(a_twin[k], precision=1, suppress_small=True)}')


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--actor', type=Path, default=ROOT / 'policies' / 'policy_best.npz')
    parser.add_argument('--pose', type=Path, default=LOGS / 'cube_pose.json', help='from tools/cube_pose.py')
    parser.add_argument('--xy', type=float, nargs=2, metavar=('X', 'Y'), help='cube position in m instead of --pose')
    parser.add_argument('--yaw', type=float, default=None, help='cube yaw in degrees (default: from --pose, else 0)')
    parser.add_argument('--seed', type=int, default=0, help='draws the servo model and delay')
    parser.add_argument('--steps', type=int, default=300)
    parser.add_argument('--view', action='store_true', help='show the MuJoCo viewer in real time')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--compare', nargs='?', const='latest', metavar='TRIAL_CSV',
                        help='compare the newest twin log with a real trial log (default: newest trial_*.csv)')
    parser.add_argument('--twin', type=Path, help='twin log for --compare (default: newest twin_*.csv)')
    args = parser.parse_args()
    args.yaw_given = args.yaw is not None
    if args.yaw is None:
        args.yaw = 0.
    if args.compare:
        real = newest('trial_*.csv') if args.compare == 'latest' else Path(args.compare)
        compare(real, args.twin or newest('twin_*.csv'))
        return
    run(args)


if __name__ == '__main__':
    main()
