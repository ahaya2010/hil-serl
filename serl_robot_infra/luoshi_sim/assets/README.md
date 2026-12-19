# AR5 candidate model assets

Source: [RokaeRobot/rokae_ros2](https://github.com/RokaeRobot/rokae_ros2/tree/d6a508c38513d4c39b2f10f14275d0e26df7fb43), Apache-2.0 (see LICENSE).

`source.json` pins the original URDF xacro documents, left/right STL meshes and license by commit, SHA-256 and byte length. `scripts/fetch_luoshi_assets.py` fetches them into ignored `cache/`; `--check-only` rejects missing or changed bytes. The simulation CLI always verifies this cache before running.

The derived MJCF is built by `luoshi_sim/model.py`: concrete URDF joint origins, axes, limits and inertias are transferred; ROS transmissions/control plugins are not executed. Visual meshes retain their millimetre-to-metre scale. Collision meshes use convex hulls with explicit neighboring-link exclusions. Fixed massless TCP placeholder inertia is omitted. Damping, armature, torque controller, mounts, cameras, table and fixed gripper/tool approximations are local additions.

This source is **AR5-5_07L/R-W4C4A2**. Site records previously named **AR5-5_0.7L/R-W4C1C5**. These variants have not been established as identical. DH AG-165-90 CAD and calibrated inertial/grasp properties are not included in the upstream arm files; this simulation uses clearly named fixed approximate tools.
