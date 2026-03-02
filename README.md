# GPS-Denied Navigation — EKF Sensor Fusion + Waypoint Tracking

A Python robotics simulation demonstrating autonomous navigation in GPS-denied 
environments using Extended Kalman Filter (EKF) sensor fusion and closed-loop 
waypoint tracking.

## Problem
Underwater robots, indoor drones, and submarines cannot rely on GPS.
This project simulates how a robot maintains accurate pose estimation and 
navigates to waypoints when GPS is intermittently unavailable.

## Approach
- **EKF sensor fusion** fuses noisy odometry + IMU (10Hz) with sparse GPS (1Hz)
- **GPS dropout windows** simulate underwater operation (zero GPS for 20+ seconds)
- **Pure Pursuit controller** navigates waypoints using EKF estimated pose
- **Uncertainty tracking** shows covariance growth during dropout and recovery

## Architecture
```
Sensor Simulator → EKF Estimator → Waypoint Controller → Evaluation
   data_gen.py       ekf.py          controller.py        run_demo.py
```

## Results
- EKF RMSE: ~0.4m over 60s mission
- Max drift during GPS dropout: ~2m
- Waypoint tracking: 8/8 reached, avg error < 0.5m

## Run
```bash
pip install numpy matplotlib pytest scipy
python src/run_demo.py     # full pipeline
pytest tests/ -v           # unit tests
```

## Outputs
| File | Description |
|------|-------------|
| `outputs/phase4_full_results.png` | 4-panel results plot |
| `outputs/metrics.json` | Quantitative evaluation |
| `data/sensors.csv` | Sensor log (reproducible) |
| `data/gps.csv` | GPS log with dropout markers |

## Tech Stack
Python 3 · NumPy · Matplotlib · pytest