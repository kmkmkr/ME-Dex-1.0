"""Collect a RoboTwin Clean50 episode with the ME-Dex TFA-2.0 sensor."""

import argparse
from importlib import import_module
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import yaml

from .tactile_force_field import TactileForceFieldCollector


ROBOTWIN = Path(__file__).resolve().parents[2] / "third_party" / "RoboTwin"
CLEAN50_LAYOUT = "tactile_replay_aloha_clean50_tfa2_full"
CAMERAS = ("head_camera", "left_camera", "right_camera")


class TactileRecording:
    """Add tactile to RoboTwin's saved observations for the replay pass."""

    def setup_demo(self, *, save_data=False, **kwargs):
        self._tactile_collector = None
        self._saving_frame = False
        super().setup_demo(save_data=False, **kwargs)
        self.save_data = save_data
        if not save_data:
            return

        meshes = Path("assets/embodiments/aloha-agilex/urdf/aloha_maniskill_sim/meshes")
        collector = TactileForceFieldCollector(
            self.robot,
            self.scene,
            self.scene.get_timestep(),
            self.save_dir,
            spec_version="TFA-2.0",
            mesh_paths=[meshes / filename for filename in ("link7.STL", "link8.STL") * 2],
        )
        # Record immediately after each physics step, including actions that
        # advance several steps between camera captures.
        step = self.scene.step

        def step_with_tactile():
            step()
            collector.record_physics_step()

        self.scene.step = step_with_tactile
        self._tactile_collector = collector

    def _take_picture(self):
        self._saving_frame = True
        try:
            super()._take_picture()
        finally:
            self._saving_frame = False

    def get_obs(self):
        observation = super().get_obs()
        if self._saving_frame and self._tactile_collector is not None:
            observation["tactile_force_field"] = self._tactile_collector.flush_frame()
        return observation

    def close_env(self, *args, **kwargs):
        if self._tactile_collector is not None:
            # Remove the callback before teardown, breaking its reference to
            # the collector, which owns a reference to the simulator scene.
            del self.scene.step
            self._tactile_collector = None
        return super().close_env(*args, **kwargs)


def verify_episode(path, reference_path, timestep, expected_frames):
    """Check temporal alignment and the sensor geometry against the release."""
    with h5py.File(path, "r") as generated, h5py.File(reference_path, "r") as reference:
        tactile = generated["tactile_force_field"]
        force = tactile["force_canonical"][:]
        support = tactile["support_mask"][:]
        interval = tactile["interval_seconds"][:]
        steps = tactile["physics_steps"][:]
        frames = generated["joint_action/vector"].shape[0]
        if not frames or frames != expected_frames or force.shape != (frames, 4, 3, 10, 14):
            raise ValueError(f"Unexpected frame count or tactile shape: {frames}, {force.shape}")
        if generated["joint_action/vector"].shape != (frames, 14) or any(
            generated[f"observation/{camera}/rgb"].shape != (frames,) for camera in CAMERAS
        ):
            raise ValueError("RoboTwin RGB and joint streams are not aligned with tactile")
        reference_support = reference["tactile_force_field/support_mask"]
        expected_support = reference_support[:] if reference_support.ndim == 3 else reference_support[0]
        if support.shape != (frames, 4, 10, 14) or not np.all(support == expected_support):
            raise ValueError("Generated tactile support differs from the Clean50 release")
        if not np.isfinite(force).all() or np.any(force * (support[:, :, None] == 0)):
            raise ValueError("Tactile force is nonfinite or nonzero outside the support")
        if (interval.shape != (frames,) or steps.shape != (frames,) or np.any(steps < 0)
                or np.sum(steps) == 0 or not np.allclose(interval, steps * timestep, rtol=0, atol=1e-8)):
            raise ValueError("Tactile timing is inconsistent with the recorded physics steps")
        return {
            "frames": frames,
            "force_shape": list(force.shape),
            "nonzero_tactile_frames": int(np.any(force != 0, axis=(1, 2, 3, 4)).sum()),
            "physics_steps": int(steps.sum()),
        }


def collect_episode(task_name, episode, dataset_root, assets_dir, output_dir):
    if not task_name.isidentifier() or not (ROBOTWIN / "envs" / f"{task_name}.py").is_file():
        raise ValueError(f"Unknown RoboTwin task: {task_name}")
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    source_dir = dataset_root / task_name / CLEAN50_LAYOUT
    seeds = [int(seed) for seed in (source_dir / "seed.txt").read_text().split()]
    if not 0 <= episode < len(seeds):
        raise ValueError(f"Episode index must be between 0 and {len(seeds) - 1}")
    seed = seeds[episode]
    instruction_path = source_dir / "instructions" / f"episode{episode}.json"
    reference_path = source_dir / "data" / f"episode{episode}.hdf5"
    for required in (instruction_path, reference_path, assets_dir / "objects",
                     assets_dir / "background_texture", assets_dir / "embodiments" / "aloha-agilex"):
        if not required.exists():
            raise FileNotFoundError(required)

    with (ROBOTWIN / "task_config" / "demo_clean.yml").open() as config:
        args = yaml.safe_load(config)
    robot_dir = assets_dir / "embodiments" / "aloha-agilex"
    with (robot_dir / "config.yml").open() as config:
        robot_config = yaml.safe_load(config)
    args.update(
        task_name=task_name, task_config="demo_clean", now_ep_num=episode, seed=seed, render_freq=0,
        left_robot_file=str(robot_dir), right_robot_file=str(robot_dir),
        left_embodiment_config=robot_config, right_embodiment_config=robot_config, dual_arm_embodied=True,
    )

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output_dir.name}-", dir=output_dir.parent) as work_dir:
        work_dir = Path(work_dir)
        (work_dir / "assets").symlink_to(assets_dir, target_is_directory=True)
        collection = work_dir / "collection"
        args["save_path"] = str(collection)
        previous_directory = Path.cwd()
        sys.path.insert(0, str(ROBOTWIN))
        try:
            # RoboTwin uses cwd-relative paths for objects and textures.
            os.chdir(work_dir)
            task_class = getattr(import_module(f"envs.{task_name}"), task_name)

            class RecordingTask(TactileRecording, task_class):
                pass

            task = RecordingTask()
            print(f"Planning {task_name} episode {episode} (seed {seed})", flush=True)
            task.setup_demo(need_plan=True, save_data=False, **args)
            try:
                task.play_once()
                if not task.plan_success or not task.check_success():
                    raise RuntimeError(f"Expert failed for {task_name}, seed {seed}")
                paths = {"left_joint_path": task.left_joint_path, "right_joint_path": task.right_joint_path}
            finally:
                task.close_env()

            print("Replaying with tactile recording", flush=True)
            task.setup_demo(need_plan=False, save_data=True, **args)
            try:
                task.set_path_lst(dict(paths, need_plan=False))
                task.play_once()
                if not task.plan_success or not task.check_success():
                    raise RuntimeError(f"Replay failed for {task_name}, seed {seed}")
                frames = task.FRAME_IDX
                timestep = task.scene.get_timestep()
                task.merge_pkl_to_hdf5_video()
                task.remove_data_cache()
            finally:
                task.close_env(clear_cache=True)
        finally:
            os.chdir(previous_directory)
            sys.path.remove(str(ROBOTWIN))

        (collection / "instructions").mkdir()
        shutil.copyfile(instruction_path, collection / "instructions" / instruction_path.name)
        summary = verify_episode(collection / "data" / reference_path.name, reference_path, timestep, frames)
        summary.update(task=task_name, episode=episode, seed=seed, physics_timestep_seconds=timestep)
        (collection / "collection.json").write_text(json.dumps(summary, indent=2) + "\n")
        collection.rename(output_dir)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--episode", required=True, type=int, help="Episode index in the Clean50 release")
    parser.add_argument("--dataset-root", required=True, type=Path, help="Existing ME-Dex Clean50 download")
    parser.add_argument("--assets-dir", required=True, type=Path, help="Prepared RoboTwin assets directory")
    parser.add_argument("--output-dir", required=True, type=Path, help="New directory for the recorded episode")
    args = parser.parse_args()
    summary = collect_episode(
        args.task, args.episode, args.dataset_root.resolve(), args.assets_dir.resolve(), args.output_dir.resolve(),
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
