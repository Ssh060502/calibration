#!/usr/bin/env python

"""Estimate camera_T_board for each sample image via chessboard + solvePnP."""

import argparse
from pathlib import Path

import cv2
import yaml
import numpy as np
import spdlog

from utils_transform import rt_to_matrix, matrix_to_list, load_json, save_json


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_object_points(cols, rows, square_size):
    obj = np.zeros((rows * cols, 3), np.float32)
    obj[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    obj[:, :2] *= float(square_size)
    return obj


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml", help="Path to config YAML")
    args = parser.parse_args()

    logger = spdlog.ConsoleLogger("estimate_target_pose")
    cfg_path = Path(args.config).resolve()
    cfg = load_config(cfg_path)

    session_dir = cfg_path.parent / cfg["session"]["root_dir"] / cfg["session"]["name"]
    samples_file = session_dir / "robot_samples.json"
    data = load_json(str(samples_file))
    samples = data["samples"]

    K = np.array(cfg["camera"]["K"], dtype=np.float64)
    dist = np.array(cfg["camera"]["dist"], dtype=np.float64).reshape(-1, 1)
    cols = int(cfg["board"]["cols"])
    rows = int(cfg["board"]["rows"])
    square_size = float(cfg["board"]["square_size_m"])
    obj_pts = build_object_points(cols, rows, square_size)
    pattern_size = (cols, rows)

    valid = []
    for item in samples:
        img_path = session_dir / item["image"]
        img = cv2.imread(str(img_path))
        if img is None:
            logger.warn(f"Image not found: {img_path}")
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ok, corners = cv2.findChessboardCorners(gray, pattern_size)
        if not ok:
            logger.warn(f"Chessboard not found: sample #{item['id']}")
            continue

        corners = cv2.cornerSubPix(
            gray,
            corners,
            winSize=(11, 11),
            zeroZone=(-1, -1),
            criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-4),
        )

        ok, rvec, tvec = cv2.solvePnP(obj_pts, corners, K, dist)
        if not ok:
            logger.warn(f"solvePnP failed: sample #{item['id']}")
            continue

        R, _ = cv2.Rodrigues(rvec)
        camera_T_board = rt_to_matrix(R, tvec)
        valid.append(
            {
                "id": item["id"],
                "image": item["image"],
                "base_T_end": item["base_T_end"],
                "camera_T_board": matrix_to_list(camera_T_board),
            }
        )

    out_file = session_dir / "handeye_samples.json"
    save_json(str(out_file), {"samples": valid})
    logger.info(f"Valid samples: {len(valid)}/{len(samples)}")
    logger.info(f"Saved handeye samples to: {out_file}")


if __name__ == "__main__":
    main()
