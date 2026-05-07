#!/usr/bin/env python

"""Validate hand-eye result by checking base_T_board consistency across samples."""

import argparse
from pathlib import Path

import yaml
import numpy as np
import spdlog

from utils_transform import list_to_matrix, invert_T, rot_to_angle_deg, load_json


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml", help="Path to config YAML")
    args = parser.parse_args()

    logger = spdlog.ConsoleLogger("validate_handeye")
    cfg_path = Path(args.config).resolve()
    cfg = load_config(cfg_path)
    session_dir = cfg_path.parent / cfg["session"]["root_dir"] / cfg["session"]["name"]

    samples = load_json(str(session_dir / "handeye_samples.json"))["samples"]
    result = load_json(str(session_dir / "result_handeye.json"))
    end_T_cam = list_to_matrix(result["end_T_cam"])

    base_T_board_list = []
    for item in samples:
        base_T_end = list_to_matrix(item["base_T_end"])
        cam_T_board = list_to_matrix(item["camera_T_board"])
        # Your formula:
        # base_T_board = base_T_end * end_T_camera * camera_T_board
        base_T_board = base_T_end @ end_T_cam @ cam_T_board
        base_T_board_list.append(base_T_board)

    ref = base_T_board_list[0]
    trans_err_mm = []
    rot_err_deg = []

    for T in base_T_board_list[1:]:
        dT = invert_T(ref) @ T
        trans_err_mm.append(float(np.linalg.norm(dT[:3, 3]) * 1000.0))
        rot_err_deg.append(rot_to_angle_deg(dT[:3, :3]))

    logger.info(f"Validation samples: {len(base_T_board_list)}")
    if not trans_err_mm:
        logger.warn("Not enough samples for validation metrics")
        return

    logger.info(
        "base_T_board consistency: "
        f"translation mean={np.mean(trans_err_mm):.2f} mm, max={np.max(trans_err_mm):.2f} mm"
    )
    logger.info(
        "base_T_board consistency: "
        f"rotation mean={np.mean(rot_err_deg):.2f} deg, max={np.max(rot_err_deg):.2f} deg"
    )


if __name__ == "__main__":
    main()
