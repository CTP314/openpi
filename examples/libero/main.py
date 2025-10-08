import collections
import dataclasses
import logging
import math
import pathlib
import time
import sys

import imageio
from libero.libero import benchmark
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv
import numpy as np
from openpi_client import image_tools
from openpi_client import websocket_client_policy as _websocket_client_policy
import tqdm
import tyro
import pandas as pd
from typing import Optional, Literal, List

# LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256  # resolution used to render training data


@dataclasses.dataclass
class Args:
    #################################################################################################################
    # Model server parameters
    #################################################################################################################
    host: str = "0.0.0.0"
    port: int = 8000
    guidance_scale: float = 1.
    cfg_method: Literal["cfg", "cfg_zero_star", "cfg_pp"] = "cfg"
    resize_size: Optional[int] = 224
    replan_steps: int = 5
    controller: Literal["joint_position", "default"] = "default"

    #################################################################################################################
    # LIBERO environment-specific parameters
    #################################################################################################################
    task_suite_name: str = (
        "libero_spatial"  # Task suite. Options: libero_spatial, libero_object, libero_goal, libero_10, libero_90
    )
    task_ids: Optional[List[int]] = None  # List of task IDs to evaluate. If None, evaluate all tasks in the suite
    num_steps_wait: int = 10  # Number of steps to wait for objects to stabilize i n sim
    num_trials_per_task: int = 50  # Number of rollouts per task
    output_all_videos: bool = False  # Whether to output all videos or only failures
    record_denoising_log: bool = False  # Whether to record denoising log from diffusion model

    #################################################################################################################
    # Utils
    #################################################################################################################
    # video_out_path: str = "data/libero/videos"  # Path to save videos
    result_out_path: pathlib.Path = pathlib.Path("data/libero")

    seed: int = 7  # Random Seed (for reproducibility)


def eval_libero(args: Args) -> None:
    # Set random seed
    np.random.seed(args.seed)

    # Initialize LIBERO task suite
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[args.task_suite_name]()
    num_tasks_in_suite = task_suite.n_tasks
    tasks_in_suite = list(range(num_tasks_in_suite)) if args.task_ids is None else args.task_ids
    logging.info(f"Task suite: {args.task_suite_name}")

    date = time.strftime("%Y-%m-%d_%H-%M-%S")
    result_out_path = args.result_out_path / args.task_suite_name / date
    result_out_path.mkdir(parents=True, exist_ok=True)
    run_cmd = " ".join(sys.argv)
    (result_out_path / "run_cmd.txt").write_text(run_cmd)
    video_out_path = result_out_path / "videos"
    video_out_path.mkdir(parents=True, exist_ok=True)
    if args.record_denoising_log:
        denoising_log_path = result_out_path / "denoising_log"
        denoising_log_path.mkdir(parents=True, exist_ok=True)

    if args.task_suite_name == "libero_spatial":
        max_steps = 220  # longest training demo has 193 steps
    elif args.task_suite_name == "libero_object":
        max_steps = 280  # longest training demo has 254 steps
    elif args.task_suite_name == "libero_goal":
        max_steps = 300  # longest training demo has 270 steps
    elif args.task_suite_name == "libero_10":
        max_steps = 520  # longest training demo has 505 steps
    elif args.task_suite_name == "libero_90":
        max_steps = 400  # longest training demo has 373 steps
    else:
        raise ValueError(f"Unknown task suite: {args.task_suite_name}")

    client = _websocket_client_policy.WebsocketClientPolicy(args.host, args.port)

    results = []

    # Start evaluation
    total_episodes, total_successes = 0, 0
    for task_id in tqdm.tqdm(tasks_in_suite):
        # Get task
        task = task_suite.get_task(task_id)

        # Get default LIBERO initial states
        initial_states = task_suite.get_task_init_states(task_id)

        # Initialize LIBERO environment and task description
        env, task_description = _get_libero_env(task, LIBERO_ENV_RESOLUTION, args.seed, args.controller)

        libero_dummy_action = [0.0] * (env.env.action_dim - 1) + [-1.0]

        # Start episodes
        task_episodes, task_successes = 0, 0
        for episode_idx in tqdm.tqdm(range(args.num_trials_per_task)):
            logging.info(f"\nTask: {task_description}")

            # Reset environment
            env.reset()
            action_plan = collections.deque()

            # Set initial states
            obs = env.set_init_state(initial_states[episode_idx])

            # Setup
            t = 0
            replay_images = []
            denoising_log = []  # Only used if args.record_denoising_log is True

            logging.info(f"Starting episode {task_episodes+1}...")
            st_time = time.time()
            while t < max_steps + args.num_steps_wait:
                try:
                    # IMPORTANT: Do nothing for the first few timesteps because the simulator drops objects
                    # and we need to wait for them to fall
                    if t < args.num_steps_wait:
                        obs, reward, done, info = env.step(libero_dummy_action)
                        t += 1
                        continue

                    # Get preprocessed image
                    # IMPORTANT: rotate 180 degrees to match train preprocessing
                    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                    wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                    if args.resize_size is not None:
                        img = image_tools.convert_to_uint8(
                            image_tools.resize_with_pad(img, args.resize_size, args.resize_size)
                        )
                        wrist_img = image_tools.convert_to_uint8(
                            image_tools.resize_with_pad(wrist_img, args.resize_size, args.resize_size)
                        )

                    # Save preprocessed image for replay video
                    replay_images.append(img)

                    if not action_plan:
                        # Finished executing previous action chunk -- compute new chunk
                        # Prepare observations dict
                        if args.controller == "joint_position":
                            arm_state = obs["robot0_joint_pos"]
                        else:
                            arm_state = np.concatenate((obs["robot0_eef_pos"], _quat2axisangle(obs["robot0_eef_quat"])))
                        element = {
                            "observation/image": img,
                            "observation/wrist_image": wrist_img,
                            "observation/state": np.concatenate(
                                (
                                    arm_state,
                                    obs["robot0_gripper_qpos"],
                                )
                            ),
                            "prompt": str(task_description),
                            "guidance_scale": args.guidance_scale,
                            "cfg_method": args.cfg_method,
                        }

                        # Query model to get action
                        data = client.infer(element)
                        action_chunk = data["actions"]
                        if args.record_denoising_log:
                            denoising_log.append(data["denoising_log"])
                        assert (
                            len(action_chunk) >= args.replan_steps
                        ), f"We want to replan every {args.replan_steps} steps, but policy only predicts {len(action_chunk)} steps."
                        action_plan.extend(action_chunk[: args.replan_steps])

                    action = action_plan.popleft()

                    # Execute action in environment
                    if args.controller == "joint_position":
                        joint_state = action[: env.env.action_dim - 1]
                        action = np.concatenate([(joint_state - env.robots[0].controller.joint_pos) / 0.05, action[-1:]])
                    obs, reward, done, info = env.step(action.tolist())
                    if done:
                        task_successes += 1
                        total_successes += 1
                        break
                    t += 1

                except Exception as e:
                    logging.error(f"Caught exception: {e}")
                    break

            task_episodes += 1
            total_episodes += 1

            # Save a replay video of the episode
            suffix = "success" if done else "failure"
            task_segment = task_description.replace(" ", "_")
            output_path = video_out_path / f"rollout_{task_segment}_{suffix}.mp4" if not args.output_all_videos else video_out_path / f"rollout_{task_segment}_{episode_idx}_{suffix}.mp4"
            imageio.mimwrite(
                output_path,
                [np.asarray(x) for x in replay_images],
                fps=10,
            )
            results.append(dict(
                task_id=task_id,
                task_description=task_description,
                success=done,
                eval_time=time.time() - st_time,
            ))
            # Save results to CSV
            df = pd.DataFrame(results)
            df.to_csv(result_out_path / "results.csv", index=False)
            
            if args.record_denoising_log:
                denoising_log = np.concatenate(denoising_log, axis=0)  # (num_replans, num_diffusion_steps, action_dim)
                np.save(denoising_log_path / f"denoising_log_{task_segment}_{episode_idx}_{suffix}.npy", denoising_log)

            # Log current results
            logging.info(f"Success: {done}")
            logging.info(f"# episodes completed so far: {total_episodes}")
            logging.info(f"# successes: {total_successes} ({total_successes / total_episodes * 100:.1f}%)")

        # Log final results
        logging.info(f"Current task success rate: {float(task_successes) / float(task_episodes)}")
        logging.info(f"Current total success rate: {float(total_successes) / float(total_episodes)}")

    logging.info(f"Total success rate: {float(total_successes) / float(total_episodes)}")
    logging.info(f"Total episodes: {total_episodes}")

JOINT_POSITION_CONTROLLER= {
    "controller_configs": {
        'type': 'JOINT_POSITION', 'input_max': 1, 'input_min': -1, 
        'output_max': 0.05, 'output_min': -0.05, 'kp': 5000, 'damping_ratio': 1, 
        'impedance_mode': 'fixed', 'kp_limits': [0, 300], 'damping_ratio_limits': [0, 10], 
        'qpos_limits': None, 'interpolation': None, 'ramp_ratio': 0.2
    },
    "controller": "JOINT_POSITION"
}

def _get_libero_env(task, resolution, seed, controller):
    """Initializes and returns the LIBERO environment, along with the task description."""
    task_description = task.language
    task_bddl_file = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env_args = {"bddl_file_name": task_bddl_file, "camera_heights": resolution, "camera_widths": resolution}
    if controller == "joint_position":
        env_args.update(JOINT_POSITION_CONTROLLER)
    env = OffScreenRenderEnv(**env_args)
    env.seed(seed)  # IMPORTANT: seed seems to affect object positions even when using fixed initial state
    return env, task_description


def _quat2axisangle(quat):
    """
    Copied from robosuite: https://github.com/ARISE-Initiative/robosuite/blob/eafb81f54ffc104f905ee48a16bb15f059176ad3/robosuite/utils/transform_utils.py#L490C1-L512C55
    """
    # clip quaternion
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0

    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        # This is (close to) a zero degree rotation, immediately return
        return np.zeros(3)

    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    tyro.cli(eval_libero)
