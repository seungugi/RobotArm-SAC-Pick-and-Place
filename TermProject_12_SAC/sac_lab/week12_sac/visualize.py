"""Show Top/Front cameras and a mouse-controlled MuJoCo view."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import contextlib
import math
import threading
import time

import cv2
import torch
import mujoco.viewer
import numpy as np
from stable_baselines3 import SAC

from .env import PushEnv
from .evaluate import resolve_policy_path
from .observation import OBSERVATION_SIZE
from .visualization import front_view_bgr, top_view_bgr

WINDOW_NAMES = ("Week12 - Top camera keypoints", "Week12 - Front camera")


SAC_DIR = Path(__file__).resolve().parents[2]
BUNDLED_ACTOR = SAC_DIR / "policies" / "policy_best.npz"


def load_npz(path, expected_version):
    """Reuse the NumPy actor without loading the ROS nodes or hardware settings."""
    sys.path.insert(0, str(SAC_DIR / "source_code" / "term_robot_control"))
    try:
        from term_robot_control.actor import Actor, file_sha
    finally:
        sys.path.pop(0)
    metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if metadata.get("environment_version") != expected_version:
        raise ValueError(f"Incompatible actor for {expected_version}")
    if metadata.get("actor_sha256") != file_sha(path):
        raise ValueError("Actor checksum mismatch")
    return Actor(path).predict


def _print_reset(environment: PushEnv, seed: int) -> None:
    cube = environment.cube_position(False)[:2]
    direction = environment.cube_position(True)[:2] - cube
    angle = math.degrees(math.atan2(float(direction[1]), float(direction[0])))
    print(
        f"reset seed={seed} | scenario={environment._scenario_name} | "
        f"cube=({cube[0]:.3f}, {cube[1]:.3f}) | transport angle={angle:+.1f} deg"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default=None)
    parser.add_argument("--policy", default=None, help="SB3 .zip or exported .npz with its .json")
    parser.add_argument("--npz", action="store_true", help="use the bundled policy_best.npz")
    parser.add_argument("--count", type=int, default=0, help="episode limit, 0 repeats")
    parser.add_argument("--delay-ms", type=int, help="camera delay in 2 ms steps")
    parser.add_argument("--xy-noise-mm", type=float, help="camera XY noise per axis")
    parser.add_argument("--xy", type=float, nargs=2, metavar=("X", "Y"), help="fixed cube XY in metres")
    parser.add_argument(
        "--model", choices=("best", "final"), default="final"
    )
    parser.add_argument("--seed", type=int, default=1200)
    parser.add_argument("--scenario", choices=(
        "straight", "diagonal_left", "diagonal_right",
    ), default=None)
    parser.add_argument("--delay", type=float, default=0.04)
    parser.add_argument("--no-viewer", action="store_true", help="camera windows only, without the MuJoCo 3D viewer")
    args = parser.parse_args()
    if args.npz and (args.policy or args.run):
        parser.error("choose --npz or --policy/--run")
    if args.npz:
        args.policy = str(BUNDLED_ACTOR)
    if args.seed < 0 or args.count < 0:
        parser.error("seed and count must be nonnegative")
    if args.delay_ms is not None and (args.delay_ms < 0 or args.delay_ms % 2):
        parser.error("--delay-ms must be nonnegative and even")
    if args.xy_noise_mm is not None and not 0 <= args.xy_noise_mm < float("inf"):
        parser.error("--xy-noise-mm must be finite and nonnegative")
    if args.xy is not None and (args.scenario or not np.isfinite(args.xy).all()):
        parser.error("--xy requires finite coordinates and no --scenario")
    torch.set_num_threads(1)

    environment = PushEnv(render_mode="rgb_array")
    settings = environment.physics.realism.settings.setdefault("observation", {})
    if args.delay_ms is not None:
        settings["camera_delay_ms"] = [args.delay_ms]
    if args.xy_noise_mm is not None:
        settings["camera_noise_m"] = args.xy_noise_mm / 1000.0
    predict = None
    if args.run is not None or args.policy is not None:
        policy_path = resolve_policy_path(
            args.run or "latest", args.policy, args.model
        )
        try:
            if policy_path.suffix.lower() == ".npz":
                predict = load_npz(policy_path, environment.environment_version)
            else:
                model = SAC.load(str(policy_path), device="cpu")
                if getattr(model, "environment_version", None) != environment.environment_version:
                    raise ValueError(f"Incompatible policy. Train for {environment.environment_version}.")
                predict = lambda obs: model.predict(obs, deterministic=True)[0]
        except Exception:
            environment.close()
            raise
        print(f"policy={policy_path}")
    else:
        print("Policy 없이 리셋 분포만 확인합니다.")
    print(f"observation={OBSERVATION_SIZE}D, action=XYZ + gripper + pitch 5D")
    print("R/N=다음 시드, Space=일시정지, Q/Esc=종료")
    print("MuJoCo 자유 시점과 Top/Front camera 창을 함께 표시합니다.")

    options = {"scenario": args.scenario} if args.scenario else None
    if args.xy is not None:
        sys.path.insert(0, str(SAC_DIR / "tools"))
        try:
            from sim_twin import place_cube
        finally:
            sys.path.pop(0)

    def start_episode(seed):
        if args.xy is None:
            return environment.reset(seed=seed, options=options)
        obs = place_cube(environment, *args.xy, 0.0, seed)
        delta = environment.cube_position(True)[1] - args.xy[1]
        environment._scenario_name = "straight" if abs(delta) <= .025 else ("diagonal_left" if delta > 0 else "diagonal_right")
        return obs, environment.info(0.)

    episode = 0
    observation, info = start_episode(args.seed)
    _print_reset(environment, args.seed)
    paused = False
    seen_windows = set()
    pause_requested = threading.Event()
    episode_reward = 0.0
    reset_requested = threading.Event()
    quit_requested = threading.Event()

    def viewer_key(key: int) -> None:
        if key in (ord("r"), ord("R"), ord("n"), ord("N")):
            reset_requested.set()
        elif key == ord(" "):
            pause_requested.set()
        elif key in (ord("q"), ord("Q"), 256):
            quit_requested.set()

    def reset_episode() -> None:
        nonlocal observation, info, episode_reward, episode
        episode += 1
        if args.count and episode >= args.count:
            quit_requested.set()
            return
        seed = args.seed + episode
        observation, info = start_episode(seed)
        episode_reward = 0.0
        _print_reset(environment, seed)

    exit_reason = "unknown"
    try:
        if args.no_viewer:
            viewer_context = contextlib.nullcontext(None)
        else:
            try:
                viewer_context = mujoco.viewer.launch_passive(
                    environment.model, environment.data, key_callback=viewer_key
                )
            except RuntimeError as error:
                # macOS needs mjpython for the 3D viewer; keep the camera windows instead of quitting
                print(f"MuJoCo 3D viewer unavailable ({error}); showing camera windows only")
                viewer_context = contextlib.nullcontext(None)
        with viewer_context as viewer:
            if viewer is not None:
                with viewer.lock():
                    viewer.opt.geomgroup[4] = 1
                    viewer.cam.lookat[:] = (0.28, 0.0, 0.22)
                    viewer.cam.distance = 1.15
                    viewer.cam.azimuth = -40.0
                    viewer.cam.elevation = -24.0
            while True:
                if quit_requested.is_set():
                    exit_reason = "Q/Esc in the MuJoCo viewer"
                    break
                # The 3D viewer closing (or failing to start) no longer ends the run;
                # the camera windows keep going until Q/Esc there.
                if viewer is not None and not viewer.is_running():
                    print("MuJoCo 3D viewer closed or failed to start; camera windows continue (Q/Esc to quit)", flush=True)
                    viewer = None
                if reset_requested.is_set():
                    reset_requested.clear()
                    reset_episode()
                    continue

                if pause_requested.is_set():
                    pause_requested.clear()
                    paused = not paused

                reward = 0.0
                done = False
                action = np.zeros(environment.action_space.shape, dtype=np.float32)
                if predict is not None and not paused:
                    action = predict(observation)
                    observation, reward, terminated, truncated, info = environment.step(action)
                    episode_reward += float(reward)
                    done = bool(terminated or truncated)

                frame = top_view_bgr(
                    environment,
                    (
                        f"Advanced pick-place | {info.get('scenario', '-')}",
                        f"action XYZ=({action[0]:+.2f}, {action[1]:+.2f}, {action[2]:+.2f}) grip={action[3]:+.2f} pitch={action[4]:+.2f}",
                        f"reward={float(reward):+.3f} success={info.get('is_success', False)}",
                    ),
                )
                if paused:
                    cv2.putText(frame, "PAUSED", (8, 94),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                                 (0, 255, 255), 2, cv2.LINE_AA)
                front_frame = front_view_bgr(environment)
                cv2.imshow(WINDOW_NAMES[0], frame)
                cv2.imshow(WINDOW_NAMES[1], front_frame)
                if viewer is not None:
                    viewer.sync()
                key = cv2.waitKey(max(1, int(args.delay * 1000))) & 0xFF
                # GTK builds report 0 until a window is mapped, and some builds
                # never support the property (-1). Only a window that was seen
                # and then disappeared counts as closed by the user.
                closed = False
                for name in WINDOW_NAMES:
                    try:
                        state = cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE)
                    except cv2.error:
                        state = -1
                    if state >= 1:
                        seen_windows.add(name)
                    elif state == 0 and name in seen_windows:
                        closed = True
                if closed:
                    exit_reason = "camera window closed"
                    break
                if key in (ord("q"), ord("Q"), 27):
                    exit_reason = "Q/Esc in a camera window"
                    break
                if key == ord(" "):
                    paused = not paused
                if key in (ord("r"), ord("R"), ord("n"), ord("N")):
                    reset_episode()
                elif done:
                    print(
                        f"end success={info.get('is_success', False)} | "
                        f"steps={info.get('elapsed_steps')} | reward={episode_reward:.2f}"
                    )
                    time.sleep(0.25)
                    reset_episode()
                time.sleep(0.001)
    finally:
        print(f"visualize ended: {exit_reason}", flush=True)
        environment.close()
        cv2.destroyAllWindows()
        time.sleep(1.0)


if __name__ == "__main__":
    main()
