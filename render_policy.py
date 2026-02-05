#!/usr/bin/env python3
import os
os.environ.setdefault('SUPPRESS_MA_PROMPT', '1')

import argparse
import numpy as np
import torch
import imageio

from utils.make_env import make_env
from algorithms.attention_sac import AttentionSAC


def load_model(model_path: str, use_gpu: bool):
    model = AttentionSAC.init_from_save(model_path, load_critic=False)
    if use_gpu and torch.cuda.is_available():
        model.prep_rollouts(device='gpu')
        device = torch.device('cuda')
    else:
        model.prep_rollouts(device='cpu')
        device = torch.device('cpu')
    return model, device


def run(env_id: str, model_path: str, steps: int, output: str, fps: int,
        use_gpu: bool, seed: int | None):
    env = make_env(env_id, discrete_action=True)
    if seed is not None:
        env.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if use_gpu and torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    model, device = load_model(model_path, use_gpu)
    obs = env.reset()
    frames = []
    total_rewards = np.zeros(env.n, dtype=np.float32)

    with torch.no_grad():
        for _ in range(steps):
            torch_obs = [
                torch.from_numpy(o).float().unsqueeze(0).to(device)
                for o in obs
            ]
            torch_actions = model.step(torch_obs, explore=False)
            actions = [a.squeeze(0).cpu().numpy() for a in torch_actions]

            obs, rewards, dones, infos = env.step(actions)
            total_rewards += np.array(rewards, dtype=np.float32)

            frame = env.render(mode='rgb_array')[0]
            frames.append(frame)

    imageio.mimsave(output, frames, fps=fps)
    env.close()

    print(f"Video saved: {output}")
    print(f"Total rewards: {[round(r, 2) for r in total_rewards.tolist()]}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Render MAAC policy to video')
    parser.add_argument('env_id', type=str, help='Environment id')
    parser.add_argument('model_path', type=str, help='Path to saved model.pt')
    parser.add_argument('--steps', type=int, default=500,
                        help='Number of environment steps to render')
    parser.add_argument('--output', type=str, default='policy_rollout.mp4',
                        help='Output video path')
    parser.add_argument('--fps', type=int, default=30,
                        help='Video frame rate')
    parser.add_argument('--use_gpu', action='store_true',
                        help='Use GPU for policy inference')
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed')

    args = parser.parse_args()

    run(
        env_id=args.env_id,
        model_path=args.model_path,
        steps=args.steps,
        output=args.output,
        fps=args.fps,
        use_gpu=args.use_gpu,
        seed=args.seed,
    )
