"""Lightweight task IDs and Lab registration for the SO-101 Arena plugin."""

from __future__ import annotations

import argparse
import sys

import gymnasium as gym
from isaaclab_arena.environments.isaaclab_interop import (
    environment_registration_callback,
    register_lab_task_placeholder,
)

from isaaclab_tasks.utils.task_registration import TASK_REGISTRATION_CALLBACK_KEY

STATE_TASK = "IsaacTutorial-Place-Vial-SO101"
CAMERA_TASK = "IsaacTutorial-Place-Vial-SO101-Camera"
_CONFIG = "isaaclab_tutorial.tasks.place_vial.config.so101"
STATE_PPO_AGENT = f"{_CONFIG}.agents.rsl_rl_ppo_cfg:SO101StatePPORunnerCfg"
CAMERA_PPO_AGENT = f"{_CONFIG}.agents.rsl_rl_ppo_cfg:SO101CameraPPORunnerCfg"
CAMERA_DISTILLATION_AGENT = f"{_CONFIG}.agents.rsl_rl_distillation_cfg:SO101CameraDistillationRunnerCfg"


def register_vial_tasks() -> None:
    """Advertise both vial tasks before Isaac Sim starts."""
    for task, config, agent in (
        (STATE_TASK, f"{_CONFIG}.env_cfg:SO101VialEnvCfg", STATE_PPO_AGENT),
        (CAMERA_TASK, f"{_CONFIG}.camera_env_cfg:SO101VialCameraEnvCfg", CAMERA_DISTILLATION_AGENT),
    ):
        if task in gym.registry:
            continue
        register_lab_task_placeholder(task)
        gym.spec(task).kwargs.update(
            env_cfg_entry_point=config,
            rsl_rl_cfg_entry_point=agent,
            default_agent="rsl_rl",
            **{TASK_REGISTRATION_CALLBACK_KEY: f"{__name__}.register_vial_environment"},
        )
        if task == CAMERA_TASK:
            gym.spec(task).kwargs["rsl_rl_ppo_cfg_entry_point"] = CAMERA_PPO_AGENT


def register_vial_environment() -> list[str]:
    """Translate tutorial preset flags, then let Arena build the selected Gym environment."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--task", required=True)
    parser.add_argument("--num_envs", type=int)
    parser.add_argument("--env_spacing", type=float)
    parser.add_argument("--presets", choices=("newton", "physx"))
    args, remaining = parser.parse_known_args()
    task = args.task.rsplit(":", 1)[-1]
    is_camera = task == CAMERA_TASK
    num_envs = args.num_envs if args.num_envs is not None else (1024 if is_camera else 4096)
    # Keep per-step report snapshots off by default in Lab workflows with thousands of environments.
    arena_args = ["--task", task, "--num_envs", str(num_envs), "--no-track_progress"]
    arena_args += ["--env_spacing", str(args.env_spacing if args.env_spacing is not None else 0.9)]

    backend = args.presets
    for token in remaining:
        key, _, value = token.partition("=")
        if key not in {"presets", "physics", "renderer"}:
            arena_args.append(token)
            continue
        for preset in value.split(","):
            if preset == "sim2real":
                arena_args.append("--sim2real")
            elif preset in {"newton_mjwarp", "physx"}:
                backend = backend or ("newton" if preset == "newton_mjwarp" else "physx")
            elif preset != "newton_renderer":
                raise ValueError(f"Unsupported vial task preset: {preset!r}")
    if backend is not None:
        arena_args += ["--presets", backend]

    original_argv = sys.argv
    try:
        sys.argv = [original_argv[0], *arena_args]
        lab_args = environment_registration_callback()
    finally:
        sys.argv = original_argv

    if is_camera:
        gym.spec(task).kwargs["rsl_rl_ppo_cfg_entry_point"] = CAMERA_PPO_AGENT
    return lab_args
