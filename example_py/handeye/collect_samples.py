#!/usr/bin/env python

"""Collect synchronized image and robot pose samples for hand-eye calibration."""

import argparse
import os
import time
from pathlib import Path

import cv2
import yaml
import spdlog
import flexivrdk

from utils_transform import pose_to_matrix, matrix_to_list, save_json


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_robot_ready(robot, logger):
    if robot.fault():
        logger.warn("Robot fault detected, trying to clear ...")
        if not robot.ClearFault():
            raise RuntimeError("Cannot clear robot fault")
    logger.info("Enabling robot ...")
    robot.Enable()
    while not robot.operational():
        time.sleep(0.2)
    logger.info("Robot is operational")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml", help="Path to config YAML")
    args = parser.parse_args()

    logger = spdlog.ConsoleLogger("collect_samples")
    cfg_path = Path(args.config).resolve()
    cfg = load_config(cfg_path)

    session_dir = cfg_path.parent / cfg["session"]["root_dir"] / cfg["session"]["name"]
    image_dir = session_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    # Connect robot.
    robot = flexivrdk.Robot(cfg["robot"]["serial_number"])
    ensure_robot_ready(robot, logger)

    # Open camera.
    cam = cv2.VideoCapture(int(cfg["camera"]["device_id"]))
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, int(cfg["camera"]["width"]))
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, int(cfg["camera"]["height"]))
    if not cam.isOpened():
        raise RuntimeError("Failed to open camera")

    target_count = int(cfg["collection"]["target_count"])
    samples = []
    logger.info("Press 's' to save sample, 'q' to quit")

    try:
        while True:
            ok, frame = cam.read()
            if not ok:
                logger.warn("Camera frame grab failed")
                continue

            text = f"samples: {len(samples)}/{target_count}"
            cv2.putText(frame, text, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow("handeye_collect", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key != ord("s"):
                continue

            # Capture robot state and image at nearly same time.
            tcp_pose = robot.states().tcp_pose.copy()
            base_T_end = pose_to_matrix(tcp_pose)
            idx = len(samples)
            img_name = f"{idx:04d}.png"
            img_path = image_dir / img_name
            cv2.imwrite(str(img_path), frame)

            samples.append(
                {
                    "id": idx,
                    "timestamp": time.time(),
                    "image": os.path.join("images", img_name).replace("\\", "/"),
                    "tcp_pose": [float(v) for v in tcp_pose],
                    "base_T_end": matrix_to_list(base_T_end),
                }
            )
            logger.info(f"Saved sample #{idx}")

            if len(samples) >= target_count:
                logger.info("Target sample count reached")
                break
    finally:
        cam.release()
        cv2.destroyAllWindows()

    output_path = session_dir / "robot_samples.json"
    save_json(str(output_path), {"samples": samples})
    logger.info(f"Saved robot samples to: {output_path}")


if __name__ == "__main__":
    main()
