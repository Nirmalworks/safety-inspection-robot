# Safety Inspection Robot

An autonomous mobile robot that patrols a fixed route in a building, stops at inspection
checkpoints, and checks each one for three safety hazards: **blocked exit**, **obstructed
walkway**, and **open door**. Each checkpoint result is logged with an annotated RGB-D image and
shown on a web dashboard so that facilities staff can review flagged locations.

Course project for AME 505 *Machine Learning for Engineering Applications* (USC, Fall 2026), Group 5.

## System overview

```
 lidar map ──► AMCL + EKF localization ──► Nav2 waypoint patrol ──► stop at checkpoint
                                                                          │
                                                                          ▼
 dashboard ◄── log + RGB / depth / 3D views ◄── fusion decision ◄── RGB-D capture
                                                     ▲
                    ┌────────────────────────────────┴───────────────────────────────┐
     frozen ResNet-18 (RGB + HHA) → classifier          RANSAC floor fit → OSHA free-width check
     + kNN "does this place look normal?" score          (0.71 m, 29 CFR 1910.37) + depth rule
```

| Component | Method | Package / file |
|---|---|---|
| Mapping | slam_toolbox (2D lidar) | `launch/mapping_2d.launch.py` |
| Localization | AMCL, omnidirectional motion model; EKF (15 Hz) over wheel odometry and IMU | `launch/navigation_2d.launch.py`, `config/ekf.yaml` |
| Navigation | Nav2 (DWB controller, collision monitor, no-spin behaviour tree with a short reverse recovery) | `config/nav2_params.yaml`, `config/navigate_no_spin.xml` |
| Patrol | Nav2 simple commander, checkpoint list per map | `ame505_bringup/patrol.py` |
| Burst capture | Every checkpoint: Nav2, then photo bursts with odometry-controlled nudges; localization checked (AMCL confidence, lidar-to-map match, jump vs odometry) before each drive and burst | `ame505_bringup/burst.py`, `scripts/burst_mode.sh` |
| Hazard baseline | Depth points projected to the robot frame; area inside the keep-clear zone | `ame505_bringup/keep_clear.py` |
| Object detection | Pretrained COCO YOLO26n (Ultralytics): live on the dashboard, offline over the dataset with CVAT pre-labels | `ame505_bringup/yolo_live.py`, `ml/yolo_coco.py` |
| Hazard model | Frozen ImageNet ResNet-18 features of the colour and HHA depth images → logistic regression, plus a kNN anomaly score per checkpoint | `ml/loso_eval.py`, `ml/anomaly_eval.py`, `ml/predict.py` |
| Pathway geometry | Per-frame RANSAC floor fit, OSHA 0.71 m free walking width in the RGB-D point cloud | `ml/ground.py`, `ml/pathway.py` |
| Fusion | Logistic regression on the CNN scores and the geometry (6 inputs per frame), majority vote per scene | `ml/fusion.py`, `ml/live_hazard.py` |
| Map cleaning | U-Net (erase-only) pre-trained on HouseExpo + KTH floor plans, fine-tuned on lab maps | `ml/map_clean/` |
| Operator UI | Flask + rclpy web dashboard (map, patrol, E-STOP, results, 3D URDF view, live YOLO) | `ame505_bringup/dashboard.py`, `web/index.html` |

## Results

Scene-level evaluation (one scene = one checkpoint visit, about 150 near-identical frames).
Full tables, method and caveats: [ml/README.md](ml/README.md) and the final report.

**Dataset 1** (2026-11-24/25, 21 reviewed scenes, leave-one-scene-out):

| Model | Accuracy | ROC AUC | Precision | Recall | False alarms | Scenes correct |
|---|---|---|---|---|---|---|
| Depth keep-clear rule (baseline) | 0.52 | – | 0.48 | 0.98 | 0.85 | 11 / 21 |
| HOG + colour → SVM (baseline) | – | – | 0.51 | 0.32 | 0.24 | 13 / 21 |
| ResNet-18 RGB + HHA → logistic regression | 0.82 | 0.88 | 0.91 | 0.66 | 0.05 | 18 / 21 |
| + checkpoint anomaly score | – | 0.95 | – | 0.80 | 0.27 | 8 / 9 hazard scenes |

**Dataset 2** (2026-11-30 patrol, 44 scenes with objects never used in development, trained on Dataset 1 only):

| Model | Accuracy | Balanced acc. | Recall | False alarms |
|---|---|---|---|---|
| HOG + SVM | 0.57 | 0.63 | 0.50 | 0.25 |
| CNN + logistic regression | 0.61 | 0.60 | 0.62 | 0.42 |
| OSHA free-width rule* | 0.70 | 0.72 | 0.69 | 0.25 |
| Fusion (CNN + geometry, logistic regression)* | 0.77 | 0.71 | 0.84 | 0.42 |
| Always "hazard" (reference) | 0.73 | 0.50 | 1.00 | 1.00 |

\* The OSHA rule's settings were revised after looking at Dataset 2, so these two rows are development results, not a blind test.

**Navigation:** EKF drift 0.15 m / 1.6° vs 0.62 m / 5.3° for wheel odometry over 17.1 m; 4 of 8 autonomous drives reached the goal (median goal error 0.59 m).
**Map cleaning:** the U-Net removes 73.9 % of clutter and keeps 96.6 % of the structure on 8 lab maps (ROSE² baseline: 26.3 % / 96.0 %).

**Demonstration video:** [Google Drive](https://drive.google.com/file/d/1w6UkevgPNFcUUjaonfwmny6inn8cXx76/view?usp=drive_link)

## Hardware and software

* **Robot:** Hiwonder JetAuto: Jetson Nano 4 GB, mecanum base, RPLidar A1, Orbbec Astra RGB-D camera, IMU
* **Software:** Ubuntu 22.04, ROS 2 Humble, slam_toolbox, Nav2, OpenCV, Ultralytics YOLO, scikit-learn
* **Offline tools** (`ml/`): Python 3.10+, NumPy, OpenCV, PyYAML, scikit-learn, PyTorch / torchvision, Ultralytics. No ROS needed (`pip install -r ml/requirements.txt`).

## Repository layout

```
safety-inspection-robot/
├── src/
│   ├── ame505_description/   URDF / xacro and meshes of the JetAuto
│   └── ame505_bringup/       launch files, Nav2 / SLAM configs, patrol, dataset capture, dashboard
├── maps/                     committed maps with their checkpoints / home (scripts/backup_map.sh)
├── ml/                       hazard detection: features, models, evaluation, OSHA pathway check, fusion, live scoring
│   ├── labels/               reviewed scene labels (Dataset 1 review, Dataset 2 labels)
│   └── map_clean/            U-Net occupancy-map cleaning
├── gtsam_experiments/        stand-alone GTSAM pose-graph experiments
├── scripts/                  environment, dashboard, map export, debug bundle, stop-all
├── docs/                     setup, navigation, localization, data collection, datasets, map cleaning, progress report
└── debug_logs/               trimmed logs and maps from robot sessions
```

## Quick start (on the robot)

```bash
source ~/ros2_ws/.robotrc && colcon build --symlink-install && ./scripts/setup_ssd_data.sh   # once
source scripts/env.sh                                                                         # every terminal
./scripts/dashboard.sh            # web UI at http://<robot-ip>:8505
```

From the dashboard: start mapping, then stop and save the map, start navigation, save checkpoints,
and run the patrol. Equivalent command-line steps:

```bash
ros2 launch ame505_bringup mapping_2d.launch.py map:=lab2d        # build a 2D map (Xbox: hold LB to drive)
./scripts/save_2d_map.sh lab2d                                    # save it while mapping runs
ros2 launch ame505_bringup navigation_2d.launch.py map:=lab2d     # AMCL + Nav2 (Xbox Y saves a checkpoint)
ros2 run ame505_bringup patrol --map lab2d                        # visit every checkpoint
ros2 run ame505_bringup capture_dataset --session s1 --checkpoint cp_01 --scene normal --n 6
./scripts/stop_all.sh                                             # stop all nodes and zero the motors
```

## Documentation

| Document | Contents |
|---|---|
| [docs/ROBOT.md](docs/ROBOT.md) | Hardware, software layout on the robot, working from a laptop |
| [docs/MAPPING_NAVIGATION.md](docs/MAPPING_NAVIGATION.md) | Step-by-step mapping, localization, navigation, patrol |
| [docs/LOCALIZATION.md](docs/LOCALIZATION.md) | Localization failure analysis and the AMCL configuration |
| [docs/JETSON_MEMORY.md](docs/JETSON_MEMORY.md) | Freeing RAM on the Jetson Nano: per-session cleanup script and one-time host settings |
| [docs/LAB_SESSION.md](docs/LAB_SESSION.md) | **Next robot session runbook:** re-map, checkpoints, camera calibration, first patrol, dataset S1 |
| [docs/DATA_COLLECTION.md](docs/DATA_COLLECTION.md) | RGB-D dataset protocol: checkpoints, scenes, sessions, splits |
| [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) | Build / run, TF tree, Jetson Nano constraints, code map |
| [docs/SIMULATION.md](docs/SIMULATION.md) | Run mapping, navigation and patrol on a laptop against a simulated base and lidar |
| [docs/ROBOT_SESSION_CHECKLIST.md](docs/ROBOT_SESSION_CHECKLIST.md) | Checklist for a robot test session: data to record, map, checkpoints |
| [ml/README.md](ml/README.md) | Hazard detection: datasets, models, leave-one-scene-out and new-day evaluation, fusion, live scoring |
| [ml/map_clean/README.md](ml/map_clean/README.md) | U-Net map cleaning: training data, training, evaluation |
| [docs/datasets/README.md](docs/datasets/README.md) | RGB-D dataset releases and their layout |
| [docs/GTSAM_SLAM.md](docs/GTSAM_SLAM.md) | Experimental GTSAM lidar / gyro SLAM |
| [gtsam_experiments/README.md](gtsam_experiments/README.md) | Stand-alone GTSAM pose-graph experiments and hardware guide |

## Branches

* `main`: reviewed, working code.
* `dev`: integration branch where all feature work is merged and tested together. Open pull requests from `dev` into `main`.
* `feature/*`, `fix/*`, `nav/*`, `sim/*`: one topic per branch, merged into `dev` first.

## Team

Leo Crampe (evaluation) · Nirmal Kumar Jagannathan (system integration) ·
Ryan O'Gorman (data preparation) · Soowhan Yi (model development)
