"""Arena plugin for the workshop's SO-101 vial placement environments."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

from isaaclab_arena.assets.asset import Asset
from isaaclab_arena.assets.register import register_asset, register_environment, register_task
from isaaclab_arena.embodiments.embodiment_base import EmbodimentBase
from isaaclab_arena.environments.arena_environment_factory import ArenaEnvironmentCfg, ArenaEnvironmentFactory
from isaaclab_arena.environments.isaaclab_arena_manager_based_env_cfg import IsaacLabArenaManagerBasedRLEnvCfg
from isaaclab_arena.progress_tracking.completion_criteria import CompletionCriteria
from isaaclab_arena.progress_tracking.tracked_event_cfg import TrackedEventCfg
from isaaclab_arena.tasks.task_base import TaskBase
from isaaclab_arena.tasks.task_termination_cfg import TaskTerminationCfg
from isaaclab_arena.utils.cameras import make_camera_observation_cfg
from isaaclab_arena.utils.configclass import combine_configclass_instances, make_configclass
from isaaclab_arena.utils.physics_backend import PhysicsBackend

from isaaclab.utils.configclass import configclass

from .mdp.progress import placement_progress
from .registration import CAMERA_DISTILLATION_AGENT, CAMERA_TASK, STATE_PPO_AGENT, STATE_TASK

if TYPE_CHECKING:
    from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment

    from isaaclab.assets import AssetBaseCfg

    from .config.so101.env_cfg import SO101VialEnvCfg


class WorkshopAsset(Asset):
    """Expose an existing workshop USD spawn under its original scene key."""

    def __init__(self, name: str, cfg: AssetBaseCfg):
        super().__init__(name=name)
        self.cfg = cfg

    def get_object_cfg(self):
        return self.name, self.cfg

    def get_event_cfgs(self):
        # The reset dataset places these assets together with the robot.
        return []


@register_asset
class SO101WorkshopEmbodiment(EmbodimentBase):
    """Calibrated SO-101 arm, joint actions, and optional workshop wrist RGB."""

    registry_name = "tutorial_so101"

    def __init__(self, template: SO101VialEnvCfg, enable_cameras: bool):
        super().__init__(enable_cameras=enable_cameras)
        scene_fields = [("robot", type(template.scene.robot), template.scene.robot)]
        if enable_cameras:
            camera = template.scene.wrist_camera
            scene_fields.append(("wrist_camera", type(camera), camera))
        self.scene_config = make_configclass("SO101EmbodimentSceneCfg", scene_fields)()
        self.action_config = template.actions
        self.observation_config = template.observations
        if enable_cameras:
            # Arena records the raw camera stream. The policy still uses its processed wrist_rgb history.
            self.observation_config = combine_configclass_instances(
                "SO101ObservationsCfg", template.observations, make_camera_observation_cfg(self.scene_config)
            )


def _vial_seated(env):
    return placement_progress(env).success


def _vial_grasped(env):
    return placement_progress(env).grasped


def _vial_lifted(env):
    return placement_progress(env).lifted


def _vial_inserted(env):
    return placement_progress(env).inserted


@register_task
class PlaceVialTask(TaskBase):
    """Place the vial upright in any rack hole using the workshop's task logic."""

    def __init__(self, template: SO101VialEnvCfg, track_progress: bool):
        super().__init__(
            episode_length_s=template.episode_length_s,
            task_description="Pick up the vial and place it upright in any hole in the rack.",
        )
        self.template = template
        self.track_progress = track_progress

    def get_scene_cfg(self):
        sensor_names = (
            "fixed_jaw_contact",
            "moving_jaw_contact",
            "vial_rack_contact",
            "fixed_jaw_support",
            "moving_jaw_support",
        )
        if hasattr(self.template.scene, "wrist_camera"):
            sensor_names += (
                "robot_visual",
                "desk_visual",
                "rack_visual",
                "vial_body_visual",
                "vial_cap_visual",
                "vial_label_visual",
            )
        scene_fields = []
        for name in sensor_names:
            value = getattr(self.template.scene, name)
            if value is not None:
                scene_fields.append((name, type(value), value))
        return make_configclass("PlaceVialSceneCfg", scene_fields)()

    def get_events_cfg(self):
        return self.template.events

    def get_rewards_cfg(self):
        return self.template.rewards

    def get_termination_cfg(self):
        terms = self.template.terminations
        return TaskTerminationCfg(
            timeout_s=self.episode_length_s,
            success=[CompletionCriteria(name="vial_seated", predicate_sequence=[_vial_seated])]
            if self.track_progress
            else [],
            failures={
                "vial_dropped": terms.vial_dropped,
                "vial_out_of_bounds": terms.vial_out_of_bounds,
                "unstable_robot": terms.unstable_robot,
            },
        )

    def get_tracked_events(self):
        if not self.track_progress:
            return []
        return [
            TrackedEventCfg("grasped", [_vial_grasped]),
            TrackedEventCfg("lifted", [_vial_lifted]),
            TrackedEventCfg("inserted", [_vial_inserted]),
        ]

    def get_mimic_env_cfg(self, arm_mode):
        raise NotImplementedError("The vial tutorial uses reinforcement learning and has no Mimic config.")


@configclass
class SO101ArenaEnvCfg(IsaacLabArenaManagerBasedRLEnvCfg):
    """Keep the tutorial's playback reset selection on the Arena-built configuration."""

    def play_mode(self):
        from .config.so101.env_cfg import configure_vial_playback

        requested_num_envs = self.scene.num_envs
        super().play_mode()
        configure_vial_playback(self, requested_num_envs, camera=hasattr(self.scene, "wrist_camera"))


@dataclass
class PlaceVialEnvironmentCfg(ArenaEnvironmentCfg):
    """Workshop settings shared by the state and wrist-camera tasks."""

    sim2real: bool = False
    """Enable workshop randomization for robot transfer."""
    evaluation_resets: bool = False
    """Use ordered home poses instead of the training curriculum."""
    track_progress: bool = False
    """Record workshop milestones through Arena during evaluation."""


@dataclass
class CameraPlaceVialEnvironmentCfg(PlaceVialEnvironmentCfg):
    enable_cameras: bool = True


@register_environment
class PlaceVialEnvironment(ArenaEnvironmentFactory[PlaceVialEnvironmentCfg]):
    name = STATE_TASK

    def build(self, cfg: PlaceVialEnvironmentCfg) -> IsaacLabArenaEnvironment:
        return _build_vial_environment(self.name, cfg, camera=False)


@register_environment
class CameraPlaceVialEnvironment(ArenaEnvironmentFactory[CameraPlaceVialEnvironmentCfg]):
    name = CAMERA_TASK

    def build(self, cfg: CameraPlaceVialEnvironmentCfg) -> IsaacLabArenaEnvironment:
        return _build_vial_environment(self.name, cfg, camera=True)


def _build_vial_environment(name: str, cfg: PlaceVialEnvironmentCfg, *, camera: bool) -> IsaacLabArenaEnvironment:
    from isaaclab_arena.assets.object_library import DirectionalLight, DomeLight
    from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
    from isaaclab_arena.scene.scene import Scene
    from isaaclab_arena.utils.pose import Pose

    from isaaclab_newton.physics import NewtonCfg

    from isaaclab_tasks.utils.hydra import resolve_presets

    from .config.so101.camera_env_cfg import SO101VialCameraEnvCfg
    from .config.so101.env_cfg import SO101VialEnvCfg, configure_vial_evaluation
    from .mdp.terminations import ArenaPlacementSuccess

    template_type = SO101VialCameraEnvCfg if camera else SO101VialEnvCfg
    presets = ["sim2real"] if cfg.sim2real else []
    template = resolve_presets(template_type(), ["newton_mjwarp", "newton_renderer", *presets])
    if cfg.evaluation_resets:
        configure_vial_evaluation(template.events)

    scene_cfg = template.scene
    assets = [WorkshopAsset(key, getattr(scene_cfg, key)) for key in ("desk", "rack", "vial")]
    if scene_cfg.support is not None:
        assets.append(WorkshopAsset("support", scene_cfg.support))
    assets.extend(
        (
            DomeLight(spawner_cfg=scene_cfg.light.spawn),
            DirectionalLight(
                name="key_light",
                prim_path=scene_cfg.key_light.prim_path,
                initial_pose=Pose(position_xyz=(0.0, 0.0, 0.0), rotation_xyzw=scene_cfg.key_light.init_state.rot),
                spawner_cfg=scene_cfg.key_light.spawn,
            ),
        )
    )

    def configure_env(env_cfg):
        env_cfg.decimation = template.decimation
        env_cfg.sim.dt = template.sim.dt
        env_cfg.sim.render_interval = template.sim.render_interval
        env_cfg.sim.default_visualizer_cfg = template.sim.default_visualizer_cfg
        env_cfg.scene.replicate_physics = True
        if isinstance(env_cfg.sim.physics, NewtonCfg):
            workshop_solver = template.sim.physics.solver_cfg
            env_cfg.sim.physics.solver_cfg = workshop_solver.replace(
                class_type=env_cfg.sim.physics.solver_cfg.class_type,
            )
        else:
            physx_template = resolve_presets(template_type(), ["physx", "newton_renderer", *presets])
            env_cfg.scene.robot = physx_template.scene.robot
            env_cfg.scene.vial = physx_template.scene.vial
            env_cfg.sim.physics.bounce_threshold_velocity = 0.01

        # Preserve the existing reset-aware milestone and success term. It is evaluated first so the
        # failure terms, the rewards, and Arena's progress recorder see the same step's measurements.
        success_term = template.terminations.success
        if cfg.track_progress:
            success_term = success_term.replace(func=ArenaPlacementSuccess)
        env_cfg.terminations = make_configclass(
            "VialTerminationsCfg",
            [
                ("success", type(success_term), success_term),
                *(
                    (field.name, field.type, getattr(env_cfg.terminations, field.name))
                    for field in fields(env_cfg.terminations)
                    if field.name != "success"
                ),
            ],
        )()
        return SO101ArenaEnvCfg(**{field.name: getattr(env_cfg, field.name) for field in fields(env_cfg)})

    return IsaacLabArenaEnvironment(
        name=name,
        scene=Scene(assets),
        embodiment=SO101WorkshopEmbodiment(template, enable_cameras=camera),
        task=PlaceVialTask(template, cfg.track_progress),
        env_cfg_callback=configure_env,
        rl_framework_entry_point="rsl_rl_cfg_entry_point",
        rl_policy_cfg=CAMERA_DISTILLATION_AGENT if camera else STATE_PPO_AGENT,
        default_physics_backend=PhysicsBackend.NEWTON,
    )
