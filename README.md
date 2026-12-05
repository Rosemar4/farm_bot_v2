# Farm Bot — Autonomous Agricultural Mobile Robot

A simulated four-wheel differential-drive robot that travels through a farm environment, detects obstacles with a 360° LiDAR and turns toward the side with greater clearance when its forward path is obstructed.

The project explores reactive navigation for agricultural robots operating near crop rows, farm structures and equipment.

## Demonstration and results

https://github.com/user-attachments/assets/12f38394-97e0-48a4-a17e-bd8de1e3639f

![Farm Bot operating in the simulated agricultural environment](https://github.com/user-attachments/assets/e417cf81-365e-42d7-9247-a38cca036478)

The linked simulation demonstrates the integrated robot model and obstacle-avoidance system. The controller is configured to command forward motion at **0.5 m/s** and switch to a turn when the nearest forward-sector LiDAR return is **1.0 m or less**.

These are controller settings, not measured performance results. A repeatable collision-avoidance success rate, minimum clearance and traversal time have not yet been recorded.

Additional simulation media: [images.md](images.md).

## Robot and simulation environment

| Specification | Value |
| --- | --- |
| Drive configuration | Four-wheel differential drive |
| Chassis dimensions | 0.8 × 0.6 × 0.2 m |
| Wheel radius | 0.15 m |
| Wheelbase / wheel separation | 0.6 m / 0.6 m |
| Sensor | Simulated 2D GPU LiDAR |
| Horizontal field of view | 360° |
| Scan samples | 360 per scan |
| Configured LiDAR range | 0.2–10 m |
| Configured scan update rate | 10 Hz |
| Forward velocity command | 0.5 m/s |
| Angular velocity command | 0.8 rad/s |
| Forward obstacle threshold | 1.0 m |

The custom Gazebo world contains eight 30 m crop rows, irrigation channels, a barn, greenhouse, water tank, hay bales, farm equipment and perimeter fencing. The robot is defined in Xacro with four continuous wheel joints, inertial and collision properties, a fixed LiDAR mount and a differential-drive simulation plugin.

All robot hardware and LiDAR measurements in this repository are simulated; no physical robot is required.

## Technical approach

I implemented a reactive obstacle-avoidance controller in Python. It divides each incoming LiDAR scan into front, left and right sectors and compares their minimum valid positive range readings.

1. When the front sector is clear beyond 1.0 m, command forward motion.
2. When an obstacle is detected within or at 1.0 m, command zero forward velocity.
3. Compare the left and right sector clearances and rotate toward the clearer side; ties turn right.
4. Re-evaluate the decision as new scans arrive.

The controller is deliberately simple: it does not require a trained model, pre-built map or global path planner. It is a local, reactive navigation baseline rather than a SLAM or Nav2 implementation.

### System architecture

```mermaid
flowchart TD
    A["Gazebo farm environment"] --> B["360° simulated LiDAR"]
    B -->|"/scan via ros_gz_bridge"| C["ROS 2 obstacle avoidance node"]
    C --> D["Front, left and right sector minimums"]
    D --> E{"Front clearance > 1.0 m?"}
    E -->|Yes| F["Forward: 0.5 m/s"]
    E -->|No| G["Compare side clearances"]
    G --> H["Turn left or right: 0.8 rad/s"]
    F --> I["Publish /cmd_vel"]
    H --> I
    I -->|ros_gz_bridge| J["Gazebo differential-drive plugin"]
    J --> A
    J -->|"/odom via bridge"| K["ROS 2 odometry"]
```

### Software

ROS 2 Humble · Ubuntu 22.04 · Gazebo Fortress (Ignition) · Python (rclpy) · URDF/Xacro · ros_gz_bridge · ros_gz_sim

## Run the simulation

### Prerequisites

- ROS 2 Humble on Ubuntu 22.04 and Gazebo Fortress (`ign gazebo`).
- ROS 2 packages: `ros_gz_sim`, `ros_gz_bridge`, `robot_state_publisher`, `rclpy`, `xacro`, `sensor_msgs`, `geometry_msgs`, `nav_msgs`, `tf2_ros`.
- Git, colcon and an initialized rosdep installation.

### Build

```bash
source /opt/ros/humble/setup.bash
mkdir -p ~/farm_ws/src
cd ~/farm_ws/src
git clone https://github.com/Rosemar4/farm_bot.git
cd ~/farm_ws
rosdep install --from-paths src --ignore-src -r -y
colcon build --packages-select farm_bot
source install/setup.bash
```

### Launch

```bash
ros2 launch farm_bot farm_bot.launch.py
```

This launches the farm world, robot state publisher, robot spawner, ROS–Gazebo bridges and obstacle-avoidance node. The robot spawns at (0, 0, 0.2) m and begins reacting to LiDAR readings.

If Gazebo Fortress crashes with an OGRE/OpenGL error on WSL2, try software rendering:

```bash
LIBGL_ALWAYS_SOFTWARE=1 ros2 launch farm_bot farm_bot.launch.py
```

Software rendering may reduce the real-time simulation and sensor update rates.

### Inspect the running system

In another terminal:

```bash
source /opt/ros/humble/setup.bash
source ~/farm_ws/install/setup.bash
ros2 topic list
ros2 topic hz /scan
ros2 topic echo /cmd_vel
```

| Topic | Role |
| --- | --- |
| `/scan` | LiDAR measurements |
| `/cmd_vel` | Linear and angular velocity commands |
| `/odom` | Simulated odometry |

The three controller settings can be adjusted in [farm_bot/obstacle_avoidance.py](farm_bot/obstacle_avoidance.py). They are Python attributes, not runtime ROS parameters.

## Evaluation and limitations

For a quantitative benchmark, I would reset the robot to defined initial poses and repeat obstacle encounters with different obstacle positions, logging odometry, LiDAR and velocity commands.

| Proposed test | Metric |
| --- | --- |
| Clear path | Forward-motion command issued |
| Obstacle ahead | Forward motion stopped and a turn commanded |
| Left side more open | Correct left turn |
| Right side more open | Correct right turn |
| Repeated obstacle encounters | Collision-free completion rate, minimum clearance and traversal time |

These are proposed tests, not completed experiments. No success percentage is claimed.

The current approach has no global planner or explicit stale-LiDAR watchdog. An empty sector is treated as infinite clearance, and the fixed distance threshold does not account for all stopping dynamics or the full robot footprint. Local reactive decisions can also lead to oscillations or trapping. The controller is a simulation prototype, not a validated safety system for physical deployment.

## Project structure

```text
farm_bot/
├── farm_bot/
│   └── obstacle_avoidance.py   # Reactive LiDAR motion controller
├── launch/
│   └── farm_bot.launch.py     # Launch and topic bridges
├── urdf/
│   └── farm_bot.xacro        # Robot geometry, joints and sensor
├── worlds/
│   └── farm_world.sdf        # Agricultural simulation environment
├── resource/
├── test/
├── package.xml
├── setup.py
└── images.md                 # Additional simulation media
```

## Next steps

- Measure obstacle-avoidance performance over repeatable simulation trials.
- Add stale-sensor handling and footprint-aware clearance checks.
- Explore mapping, localization and goal-directed navigation using SLAM and Nav2.
- Extend perception with camera-based crop-row understanding.

A separate follow-on project, [Verdant Rover](https://github.com/Rosemar4/Verdant-Rover), builds on this robot's drive and sensor configuration to explore gesture-based human–robot control with LiDAR motion constraints.

## Author

Rosemary Ojoawo

## License

Apache-2.0 is declared in `setup.py`. The package manifest still contains a placeholder license declaration; the repository license metadata should be made consistent.
