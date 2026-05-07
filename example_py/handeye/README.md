# Hand-Eye Calibration (Eye-in-Hand)

This folder provides a minimal pipeline for eye-in-hand calibration:

1. Collect synchronized robot pose + image samples.
2. Estimate `camera_T_board` from each image.
3. Solve hand-eye for fixed transform.
4. Validate by checking `base_T_board` consistency.

Formula used in validation:

`base_T_board[i] = base_T_end[i] * end_T_camera * camera_T_board[i]`

## Files

- `config.yaml`: camera/board/session parameters.
- `collect_samples.py`: collect `base_T_end` and images.
- `estimate_target_pose.py`: detect chessboard + solvePnP -> `camera_T_board`.
- `solve_handeye.py`: OpenCV `calibrateHandEye`.
- `validate_handeye.py`: consistency check using the formula above.
- `utils_transform.py`: transform utilities.

## Install

```bash
pip install numpy opencv-python pyyaml spdlog flexivrdk
```

## Run

From this directory:

```bash
python collect_samples.py --config config.yaml
python estimate_target_pose.py --config config.yaml
python solve_handeye.py --config config.yaml --method TSAI
python validate_handeye.py --config config.yaml
```

## Notes

- This implementation assumes robot `tcp_pose` format is `[x,y,z,qw,qx,qy,qz]`.
- Confirm quaternion order from your robot firmware/API docs before using results.
- For robust calibration, collect 20-30+ diverse poses with rich orientation changes.
