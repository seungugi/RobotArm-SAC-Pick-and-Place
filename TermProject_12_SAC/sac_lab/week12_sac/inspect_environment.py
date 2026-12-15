"""Check the randomized task before and after completing the reward."""

import argparse

import numpy as np
from gymnasium.utils.env_checker import check_env

from .env import PushEnv
from .observation import OBSERVATION_SIZE, DETECTED_INDEX


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset-only", action="store_true")
    parser.add_argument("--pitch-probe", action="store_true", help="simulator only: probe folded pose before training")
    args = parser.parse_args()
    env = PushEnv()
    try:
        print("Observation:", env.observation_space)
        print("Action:", env.action_space)
        for scenario in env.scenario_names:
            obs, info = env.reset(seed=12, options={"scenario": scenario})
            assert env.observation_space.contains(obs)
            assert (obs.shape, obs.dtype) == ((OBSERVATION_SIZE,), np.dtype("float32"))
            green = np.round(info["object_position"], 4)
            blue = np.round(info["target_position"], 4)
            print(f"{scenario}: green={green} goal={blue} detected={int(obs[DETECTED_INDEX])} obs={np.round(obs, 3)}")
        if args.pitch_probe:
            from .control import clearance
            env.reset(seed=12, options={"scenario":"straight"})
            initial_pitch=float(env.physics.pitch); initial_tip=env.physics.tip.copy()
            # Diagnostic actions only, never used in training or on hardware.
            for i in range(12):
                action=np.array([.7,0.,.5 if i<6 else 0.,.25 if i<6 else 0.,-1. if i<8 else 0.], dtype=np.float32)
                obs,reward,terminated,truncated,info=env.step(action)
                terms=info['reward_terms']; c=clearance(env.physics.d.qpos[:6])
                print(f"probe {i+1:02d} tip_mm={np.round(env.physics.tip*1000,2)} pitch_deg={np.degrees(env.physics.pitch):.2f} min_clearance_mm={c.min()*1000:.2f} scale={info['ik_scale']} board={terms['gripper_board']+terms['link_board']}")
                assert np.isclose(sum(terms.values()),reward,atol=1e-6)
                assert not terminated and not truncated
                if terms['gripper_board'] or terms['link_board'] or c.min()<-.001:
                    raise RuntimeError('Board contact during folded-pose probe; inspect before training')
            if env.physics.tip[0]-initial_tip[0]<.01 or initial_pitch-env.physics.pitch<np.deg2rad(5.):
                raise RuntimeError('Insufficient forward/pitch response; inspect IK before training')
            print('Folded-pose probe passed (only this scripted simulation motion).')
            return
        if args.reset_only:
            return
        check_env(env, skip_render_check=True)
        env.reset(seed=12, options={"scenario": "straight"})
        action = np.array([0.5, -0.25, 1.0, 0.0, -1.0], dtype=np.float32)
        obs, reward, terminated, truncated, info = env.step(action)
        terms = info["reward_terms"]
        assert np.isfinite(reward) and all(np.isfinite(v) for v in terms.values())
        assert np.isclose(sum(terms.values()), reward, rtol=0, atol=1e-9)
        print("Action XYZ + gripper + pitch:", action)
        print("Reward terms:", terms)
        print("Previous XYZ action / measured displacement (normalized):", obs[10:13], obs[13:16])
        print("Pitch normalized, previous action, measured delta:", obs[16:19])
        print("Last jaw action:", obs[19])
        print("Motion progress ratio / blocked steps:", info["motion_progress_ratio"], info["blocked_steps"])
        print("Reward:", reward)
        print("Terminated / truncated:", terminated, truncated)
        print("Gymnasium API and reward sum OK")
    finally:
        env.close()


if __name__ == "__main__":
    main()
