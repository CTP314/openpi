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
    prompt: str | None = None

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

# --- 辅助函数 ---

def _initialize_data_components(args: Args) -> Tuple[Any, Any, str]:
    """
    初始化配置、数据集和数据加载器，并获取默认的 prompt。
    返回: config, dataset, prompt
    """
    config = _config.get_config(args.policy.config)
    data_config = config.data.create(config.assets_dirs, config.model)
    # 使用 _data_loader.create_torch_dataset 假设返回的是一个包含数据集元数据的对象
    dataset = _data_loader.create_torch_dataset(
        data_config=data_config, action_horizon=config.model.action_horizon, model_config=config.model, drop_last=False
    )
    transformed_dataset = _data_loader.transform_dataset(dataset, data_config)
    
    if args.prompt:
        prompt = args.prompt
    else:
        # 默认 prompt
        prompt = "pick up the black bowl between the plate and the ramekin and place it on the plate"
        
    return config, dataset, prompt

def _get_initial_data(config: Any, dataset: Any, prompt: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[np.ndarray], int]:
    """
    根据 prompt 在数据集中查找初始状态、图像和动作，如果没有找到则使用零初始化。
    返回: state, image, wrist_image, dataset_actions, states_sequence, ep_len
    """
    unwrapped_dataset = dataset._dataset
    
    # 初始化零数据
    state = np.zeros_like(dataset[0]['state'].numpy())
    image = np.zeros_like(dataset[0]['image'].numpy())
    wrist_image = np.zeros_like(dataset[0]['wrist_image'].numpy())
    dataset_actions = np.zeros_like(dataset[0]['actions'])
    
    ep_idx = -1
    ep_len = -1
    
    # 在数据集元数据中查找匹配的 prompt
    for k, v in unwrapped_dataset.meta.episodes.items():
        if prompt in v['tasks']:
            ep_idx = k
            ep_len = v['length']
            break
            
    states_sequence = [] # 用于保存整个轨迹的状态序列
    if ep_idx != -1:
        i = unwrapped_dataset.episode_data_index['from'][ep_idx].item()
        logging.info(f"Found matching prompt in dataset at index {i}. Using corresponding state and images.")
        
        data = dataset[i]
        state = data['state'].numpy()
        image = data['image'].numpy()
        wrist_image = data['wrist_image'].numpy()
        dataset_actions = dataset[i]['actions']
        
        # 提取整个轨迹的状态序列
        for j in tqdm.trange(ep_len, desc="Loading states"):
            idx = i + j
            # 确保索引在数据集范围内，且属于同一个 episode
            if idx < len(dataset) and unwrapped_dataset[idx]['episode_index'] == unwrapped_dataset[i]['episode_index']:
                states_sequence.append(dataset[idx]['state'].numpy())
            else:
                # 如果超出 episode 范围，则重复最后一个状态
                states_sequence.append(state)
        
    else:
        logging.warning(f"Prompt '{prompt}' not found in dataset. Using zero state and images.")
        # 如果未找到，初始化一个长度为 action_horizon 的零状态序列
        states_sequence = [state] * (ep_len if ep_len != -1 else config.model.action_horizon)
        if ep_len == -1:
             # 如果 ep_len 仍然是 -1 (未找到)，则使用 config 中的默认长度
             ep_len = config.model.action_horizon

    dataset_actions = dataset_actions.numpy()
    return state, image, wrist_image, dataset_actions, states_sequence, ep_len


def _generate_trajectory(
    policy: _policy.Policy,
    config: Any,
    args: Args,
    initial_state: np.ndarray,
    initial_image: np.ndarray,
    initial_wrist_image: np.ndarray,
    initial_actions: np.ndarray,
    prompt: str,
    ep_len: int
) -> np.ndarray:
    num_frames = args.num_frames if args.num_frames is not None else (ep_len if ep_len != -1 else config.model.action_horizon)
    action_horizon = config.model.action_horizon
    
    sample_input = {
        "observation/state": initial_state,
        "observation/image": initial_image,
        "observation/wrist_image": initial_wrist_image,
        "prompt": prompt,
    }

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
    
    output_actions = np.stack(output_actions[:num_frames], axis=1)
    return output_actions

def _save_results(args: Args, output_actions: np.ndarray, states_sequence: List[np.ndarray], prompt: str, signature: str) -> None:
    """
    将生成的动作序列和状态序列保存到文件。
    """
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    # 将状态序列转换为 numpy 数组并截断到与动作序列相同的长度
    states = np.stack(states_sequence[:output_actions.shape[1]], axis=0)
    
    for i in range(args.num_samples):
        motion = {
            'actions': output_actions[i],
            'states': states,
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
    
    # 1. 初始化配置和数据
    config, dataset, prompt = _initialize_data_components(args)

    # 2. 获取初始数据（状态、图像、动作）
    initial_state, initial_image, initial_wrist_image, initial_actions, states_sequence, ep_len = _get_initial_data(
        config, dataset, prompt
    )

    # 3. 创建策略
    policy = create_policy(args)

    # 4. 生成轨迹
    output_actions = _generate_trajectory(
        policy, 
        config, 
        args, 
        initial_state, 
        initial_image, 
        initial_wrist_image, 
        initial_actions, 
        prompt,
        ep_len
    )
    
    # 5. 保存结果
    _save_results(args, output_actions, states_sequence, prompt, signature)

# --- 运行入口 ---
    
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True) 
    # import ipdb; ipdb.set_trace() # 移除原代码中的断点
    main(tyro.cli(Args))