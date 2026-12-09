# RoboTwin tactile data

`tactile_force_field.py` is the simulator-side collector used to add aligned
three-axis tactile force fields to RoboTwin demonstrations.

The collector does not reconstruct tactile values from an existing video file.
To create the Clean50 training set, replay the original Clean50 task episodes
with the same task, instruction, and seed, enable the collector in RoboTwin,
and save the tactile payload together with the RGB and qpos streams.

## Collect one Clean50 demonstration

Initialize the pinned RoboTwin submodule from the ME-Dex checkout.

```bash
git submodule update --init --recursive
```

Use a GPU for CuRobo planning and SAPIEN rendering. Point `--assets-dir` at the
prepared RoboTwin assets directory containing `embodiments`,
`background_texture`, and `objects`. See the
[RoboTwin setup instructions](https://robotwin-platform.github.io/doc/usage/robotwin-install.html).

Keep the Pixi environment and caches on the data volume. The example specifies
the H100 CUDA architecture.

```bash
DATA_ROOT=/lustre/data/ME-DEX
RUNTIME_DIR="$DATA_ROOT/robotwin-dev"
MANIFEST=training/robotwin_tactile/pixi.toml
mkdir -p "$RUNTIME_DIR/tmp"
export TMPDIR="$RUNTIME_DIR/tmp"
export XDG_CACHE_HOME="$RUNTIME_DIR/cache/xdg"
export PIP_CACHE_DIR="$RUNTIME_DIR/cache/pip"
export PYTHONPYCACHEPREFIX="$RUNTIME_DIR/cache/python"
export TORCH_CUDA_ARCH_LIST=9.0
pixi config set --local --manifest-path "$MANIFEST" detached-environments "$RUNTIME_DIR/environments"
pixi config set --local --manifest-path "$MANIFEST" cache.root "$RUNTIME_DIR/cache"
pixi install --manifest-path "$MANIFEST"
pixi run --manifest-path "$MANIFEST" install-curobo
pixi run --manifest-path "$MANIFEST" configure-curobo-h100
```

The H100 configuration switches CuRobo's fused optimizer kernels to their
PyTorch implementations to avoid an illegal CUDA instruction during planning
warmup. Run the configuration task again after reinstalling CuRobo.

Use a new output directory for each run. The episode index selects the seed
and instruction from the existing Clean50 download.

```bash
ASSETS_DIR=/lustre/data/robotwin/simulator/RoboTwin/assets
PYTHONPATH="$PWD" pixi run --manifest-path "$MANIFEST" \
  python -m training.robotwin_tactile.collect \
  --task adjust_bottle --episode 0 \
  --dataset-root "$DATA_ROOT" --assets-dir "$ASSETS_DIR" \
  --output-dir "$DATA_ROOT/verification/adjust_bottle-episode0"
```

The command plans a fresh expert trajectory for the selected seed, replays it
with tactile recording, and writes `data/episode0.hdf5`, `instructions/episode0.json`, the tactile
metadata, and a head-camera video. It checks that RGB, qpos, and tactile have
the same frame count, the sensor mask matches Clean50, and each measured time
interval matches the recorded physics steps. `collection.json` records the
seed and counts, including the number of frames with nonzero force.

Each saved frame contains `force_canonical` with shape `[4, 3, 10, 14]` and
channels `[normal, shear_u, shear_v]` in Newtons. Collection flushes after
each saved observation to follow RoboTwin's RGB/qpos capture schedule.
Intervals can vary at trajectory boundaries.

## Native tactile frames for policy rollouts

To get force observations at a fixed cadence, call `record_physics_step()`
after every simulator step and read `get_completed_frames()` at each
observation. The collector settings below give a 60 ms frame at the 4 ms
physics timestep, using the Clean50 sensor geometry.

```yaml
collect_data: true
tactile_force_field: true
tactile_force_field_config:
  spec_version: TFA-2.0
  height: 10
  width: 14
  grid_x_range: [-0.005, 0.070]
  grid_z_range: [-0.016, 0.011]
  mesh_paths:
    - assets/embodiments/aloha-agilex/urdf/aloha_maniskill_sim/meshes/link7.STL
    - assets/embodiments/aloha-agilex/urdf/aloha_maniskill_sim/meshes/link8.STL
    - assets/embodiments/aloha-agilex/urdf/aloha_maniskill_sim/meshes/link7.STL
    - assets/embodiments/aloha-agilex/urdf/aloha_maniskill_sim/meshes/link8.STL
  native_frame_physics_steps: 15
  completed_frame_queue_size: 64
```

The native API returns only completed frames at or before the observation time.
