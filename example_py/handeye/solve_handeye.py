#!/usr/bin/env python

"""Solve eye-in-hand transform using OpenCV calibrateHandEye."""

import argparse
from pathlib import Path

import cv2
import yaml
import numpy as np
import spdlog

from utils_transform import (
    list_to_matrix,
    matrix_to_rt,
    rt_to_matrix,
    invert_T,
    matrix_to_list,
    load_json,
    save_json,
)


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_method(name):
    mapping = {
        "TSAI": cv2.CALIB_HAND_EYE_TSAI,
        "PARK": cv2.CALIB_HAND_EYE_PARK,
        "HORAUD": cv2.CALIB_HAND_EYE_HORAUD,
        "ANDREFF": cv2.CALIB_HAND_EYE_ANDREFF,
        "DANIILIDIS": cv2.CALIB_HAND_EYE_DANIILIDIS,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported method: {name}")
    return mapping[name]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml", help="Path to config YAML")
    parser.add_argument("--method", default="TSAI", help="TSAI/PARK/HORAUD/ANDREFF/DANIILIDIS")
    args = parser.parse_args()

    logger = spdlog.ConsoleLogger("solve_handeye")
    cfg_path = Path(args.config).resolve()
    cfg = load_config(cfg_path)
    session_dir = cfg_path.parent / cfg["session"]["root_dir"] / cfg["session"]["name"]

    data = load_json(str(session_dir / "handeye_samples.json"))
    samples = data["samples"]
    if len(samples) < 10:
        raise RuntimeError("Too few valid samples, need at least 10")

    R_gripper2base = []
    t_gripper2base = []
    R_target2cam = []
    t_target2cam = []

    for item in samples:
        T_be = list_to_matrix(item["base_T_end"])      # base_T_end
        T_cb = list_to_matrix(item["camera_T_board"])  # camera_T_board

        R_be, t_be = matrix_to_rt(T_be)
        R_cb, t_cb = matrix_to_rt(T_cb)

        R_gripper2base.append(R_be)
        t_gripper2base.append(t_be)
        R_target2cam.append(R_cb)
        t_target2cam.append(t_cb)

    method = parse_method(args.method.upper())
    R_cam2gripper, t_cam2gripper = cv2.calibrateHandEye(
        R_gripper2base,
        t_gripper2base,
        R_target2cam,
        t_target2cam,
        method=method,
    )

    cam_T_end = rt_to_matrix(R_cam2gripper, t_cam2gripper)
    end_T_cam = invert_T(cam_T_end)

    out = {
        "method": args.method.upper(),
        "cam_T_end": matrix_to_list(cam_T_end),
        "end_T_cam": matrix_to_list(end_T_cam),
    }
    out_path = session_dir / "result_handeye.json"
    save_json(str(out_path), out)
    logger.info(f"Saved hand-eye result to: {out_path}")

    t_norm_mm = float(np.linalg.norm(end_T_cam[:3, 3]) * 1000.0)
    logger.info(f"|end_T_cam translation| = {t_norm_mm:.2f} mm")


if __name__ == "__main__":
    main()
