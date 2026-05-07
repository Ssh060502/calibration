#!/usr/bin/env python

"""Collect hand-eye samples using Intel RealSense + Flexiv RDK.

This script saves the same sample format as collect_samples.py:
- image file
- tcp_pose
- base_T_end (4x4)
"""

import argparse
import os
import time
from pathlib import Path

import cv2
import yaml
import spdlog
import flexivrdk
import numpy as np
import pyrealsense2 as rs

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
    parser.add_argument(
        "--warmup_frames",
        type=int,
        default=30,
        help="Number of initial frames to skip for camera warm-up",
    )
    args = parser.parse_args()

    logger = spdlog.ConsoleLogger("collect_realsense")
    cfg_path = Path(args.config).resolve()
    cfg = load_config(cfg_path)

    session_dir = cfg_path.parent / cfg["session"]["root_dir"] / cfg["session"]["name"]
    image_dir = session_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    # Connect robot.
    robot = flexivrdk.Robot(cfg["robot"]["serial_number"])
    ensure_robot_ready(robot, logger)

    # RealSense pipeline setup.
    width = int(cfg["camera"]["width"])
    height = int(cfg["camera"]["height"])
    pipeline = rs.pipeline()
    rs_config = rs.config()
    rs_config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, 30)

    profile = pipeline.start(rs_config)
    logger.info(f"RealSense color stream started: {width}x{height}@30")

    # Warm-up to stabilize exposure/white balance.
    for _ in range(max(0, args.warmup_frames)):
        pipeline.wait_for_frames()

    # Query and save RealSense intrinsics for reference.
    color_profile = profile.get_stream(rs.stream.color).as_video_stream_profile()
    intr = color_profile.get_intrinsics()
    intr_data = {
        "width": intr.width,
        "height": intr.height,
        "fx": intr.fx,
        "fy": intr.fy,
        "ppx": intr.ppx,
        "ppy": intr.ppy,
        "distortion_model": str(intr.model),
        "coeffs": [float(c) for c in intr.coeffs],
        "K": [[intr.fx, 0.0, intr.ppx], [0.0, intr.fy, intr.ppy], [0.0, 0.0, 1.0]],
    }
    intr_path = session_dir / "realsense_intrinsics.json"
    save_json(str(intr_path), intr_data)
    logger.info(f"Saved RealSense intrinsics to: {intr_path}")

    target_count = int(cfg["collection"]["target_count"])
    samples = []
    logger.info("Press 's' to save sample, 'q' to quit")

    try:
        while True:
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if not color_frame:
                logger.warn("No color frame received")
                continue

            frame = np.asanyarray(color_frame.get_data())
            text = f"samples: {len(samples)}/{target_count}"
            cv2.putText(frame, text, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow("handeye_collect_realsense", frame)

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
                    "timestamp_pc": time.time(),
                    "timestamp_camera_ms": float(color_frame.get_timestamp()),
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
        pipeline.stop()
        cv2.destroyAllWindows()

    output_path = session_dir / "robot_samples.json"
    save_json(str(output_path), {"samples": samples})
    logger.info(f"Saved robot samples to: {output_path}")


if __name__ == "__main__":
    main()
