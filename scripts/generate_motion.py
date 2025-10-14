import dataclasses
import enum
import logging
import socket
import pathlib
import tqdm

import tyro
import torch
import numpy as np
import uuid

from openpi.policies import policy as _policy
from openpi.policies import policy_config as _policy_config
from openpi.training import config as _config
import openpi.training.data_loader as _data_loader
from typing import Dict, Any, Tuple, List

# 保持 Checkpoint 和 Args 的定义不变
@dataclasses.dataclass
class Checkpoint:
    """Load a policy from a trained checkpoint."""

    # Training config name (e.g., "pi0_aloha_sim").
    config: str
    # Checkpoint directory (e.g., "checkpoints/pi0_aloha_sim/exp/10000").
    dir: str

@dataclasses.dataclass
class Args:
    """Arguments for the serve_policy script."""

    # If provided, will be used in case the "prompt" key is not present in the data, or if the model doesn't have a default
    # prompt.
    prompt: str

    # Record the policy's behavior for debugging.
    record: bool = False

    # Specifies how to load the policy. If not provided, the default policy for the environment will be used.
    policy: Checkpoint = dataclasses.field(default_factory=Checkpoint)

    # Directory to save output files
    output_dir: pathlib.Path = pathlib.Path("output/tmp")
    
    # Num samples to generate
    num_samples: int = 16
    
    # Num steps to fix
    num_fixed_prefix: int = 0
    
    # Num frames to generate
    num_frames: int | None = None


def create_policy(args: Args) -> _policy.Policy:
    """Create a policy from the given arguments."""
    return _policy_config.create_trained_policy(
        _config.get_config(args.policy.config), args.policy.dir, default_prompt=args.prompt
    )

def _generate_trajectory(
    policy: _policy.Policy,
    config: _config.TrainConfig,
    args: Args,
) -> np.ndarray:
    num_frames = args.num_frames if args.num_frames is not None else config.model.action_horizon
    action_horizon = config.model.action_horizon

    if "droid" in args.policy.config:
        from openpi.policies import droid_policy as _droid_policy
        sample_input = _droid_policy.make_droid_example()
        initial_actions = _droid_policy.make_droid_action_example(action_horizon)
    elif "libero" in args.policy.config:
        from openpi.policies import libero_policy as _libero_policy
        use_joint = "joint" in args.policy.config
        sample_input = _libero_policy.make_libero_example(use_joint)
        initial_actions = _libero_policy.make_libero_action_example(action_horizon, use_joint)
    else:
        raise ValueError(f"Unknown policy config: {args.policy.config}")

    actions = np.repeat(initial_actions[np.newaxis, ...], args.num_samples, axis=0)
    mask = np.zeros(actions.shape[:-1]).astype(bool)
    mask[:, :args.num_fixed_prefix] = True # 固定前缀
    output_actions = []
    init_output = policy.sample(sample_input, {"actions": actions, "inpainting_mask": mask}, num_samples=args.num_samples)
    
    for i in range(action_horizon // 2):
        output_actions.append(init_output['actions'][:, i])

    with tqdm.trange(len(output_actions), num_frames, desc="Generating trajectory") as t:
        for _ in t:
            if len(output_actions) >= num_frames:
                break
            mask = np.zeros(actions.shape[:-1]).astype(bool)
            mask[:, :action_horizon // 2] = True
            actions[:, :action_horizon // 2] = np.stack(
                output_actions[-(action_horizon // 2):], axis=1
            )
            edit = {
                "actions": actions,
                "inpainting_mask": mask,
            }
            
            output = policy.sample(sample_input, edit, num_samples=args.num_samples)
            for i in range(action_horizon // 2):
                output_actions.append(output['actions'][:, i + action_horizon // 2])
            t.update(len(output_actions) - t.n)
    
    output_actions = np.stack(output_actions[:num_frames], axis=1)
    return output_actions

def _save_results(args: Args, output_actions: np.ndarray, prompt: str, signature: str) -> None:
    """
    将生成的动作序列和状态序列保存到文件。
    """
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    for i in range(args.num_samples):
        motion = {
            'actions': output_actions[i],
            'text': prompt
        }
        filename = args.output_dir / f'{prompt}_{i}_{signature}.npy'
        np.save(filename, motion)
        logging.info(f"Saved motion data to {filename}")

# --- 主函数 ---

def main(args: Args) -> None:
    """
    主函数：加载策略、获取数据、生成轨迹并保存结果。
    """
    signature = str(uuid.uuid4())[:8]
    policy = create_policy(args)
    config = _config.get_config(args.policy.config)
    output_actions = _generate_trajectory(policy, config, args)
    _save_results(args, output_actions, args.prompt, signature)
    
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True) 
    main(tyro.cli(Args))