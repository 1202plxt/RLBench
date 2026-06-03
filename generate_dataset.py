import os
import argparse
import numpy as np
from rlbench.environment import Environment
from rlbench.action_modes.action_mode import MoveArmThenGripper
from rlbench.action_modes.arm_action_modes import JointVelocity
from rlbench.action_modes.gripper_action_modes import Discrete
from rlbench.observation_config import ObservationConfig

def main():
    parser = argparse.ArgumentParser(description='Generate dataset on AutoDL for RLBench tasks')
    parser.add_argument('--task', type=str, required=True, help='Name of the task, e.g., ReachTarget')
    parser.add_argument('--save_path', type=str, default='/root/autodl-tmp/rlbench_data', help='Path to save the generated dataset')
    parser.add_argument('--episodes', type=int, default=100, help='Number of episodes to generate')
    parser.add_argument('--cameras', nargs='+', default=['front', 'left_shoulder', 'right_shoulder', 'wrist'], help='Cameras to save')
    parser.add_argument('--image_size', nargs=2, type=int, default=[128, 128], help='Image dimensions [width, height]')
    args = parser.parse_args()

    # Configure observations
    obs_config = ObservationConfig()
    obs_config.set_all(True)
    obs_config.left_shoulder_camera.image_size = args.image_size
    obs_config.right_shoulder_camera.image_size = args.image_size
    obs_config.front_camera.image_size = args.image_size
    obs_config.wrist_camera.image_size = args.image_size

    # Define action mode
    action_mode = MoveArmThenGripper(
        arm_action_mode=JointVelocity(),
        gripper_action_mode=Discrete()
    )

    # Init Environment
    env = Environment(
        action_mode,
        dataset_root=args.save_path,
        obs_config=obs_config,
        headless=True
    )
    env.launch()

    # Dynamically import the task
    import importlib
    task_module = importlib.import_module(f'rlbench.tasks.{args.task.lower()}')
    task_class = getattr(task_module, args.task)

    task = env.get_task(task_class)

    print(f"Generating {args.episodes} episodes for task {args.task}...")

    # Collect demonstrations and automatically save to the dataset_root
    import os
    import pickle
    from PIL import Image

    # Create root directory for the task
    task_dir = os.path.join(args.save_path, args.task, "all_variations", "episodes")
    os.makedirs(task_dir, exist_ok=True)

    try:
        for i in range(args.episodes):
            print(f"Generating episode {i}/{args.episodes}...")
            # Generate 1 episode at a time to prevent OOM
            demo = task.get_demos(1, live_demos=True)[0]

            # Create episode directory
            ep_dir = os.path.join(task_dir, f"episode{i}")
            os.makedirs(ep_dir, exist_ok=True)

            # Save low_dim data
            low_dim_data = []

            for step_idx, obs in enumerate(demo):
                # We save images first
                for camera in args.cameras:
                    cam_dir = os.path.join(ep_dir, f"{camera}_rgb")
                    os.makedirs(cam_dir, exist_ok=True)

                    img_data = getattr(obs, f"{camera}_rgb")
                    if img_data is not None:
                        img = Image.fromarray(img_data)
                        img.save(os.path.join(cam_dir, f"{step_idx}.png"))

                # We collect low dim data
                low_dim_data.append(obs.get_low_dim_data())

            # Save the low dim data using pickle
            with open(os.path.join(ep_dir, "low_dim_obs.pkl"), 'wb') as f:
                pickle.dump(low_dim_data, f)

            # Save the description
            with open(os.path.join(ep_dir, "variation_number.pkl"), 'wb') as f:
                pickle.dump(0, f)

            with open(os.path.join(ep_dir, "variation_descriptions.pkl"), 'wb') as f:
                # Get task description from the task object
                descriptions, _ = task.reset()
                pickle.dump(descriptions, f)

        print(f"Successfully generated and saved dataset to {args.save_path}")
    except Exception as e:
        print(f"Error during dataset generation: {e}")
    finally:
        env.shutdown()

if __name__ == '__main__':
    main()
