#!/usr/bin/env python

"""Utilities for homogeneous transform operations."""

import json
import numpy as np
import cv2


def pose_to_matrix(pose):
    """Convert tcp pose [x,y,z,qw,qx,qy,qz] to a 4x4 matrix."""
    if len(pose) != 7:
        raise ValueError("Expected pose with 7 values: [x,y,z,qw,qx,qy,qz]")

    x, y, z, qw, qx, qy, qz = pose
    R = quat_wxyz_to_rot([qw, qx, qy, qz])

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = [x, y, z]
    return T


def quat_wxyz_to_rot(quat_wxyz):
    qw, qx, qy, qz = quat_wxyz
    q = np.array([qw, qx, qy, qz], dtype=np.float64)
    q = q / np.linalg.norm(q)
    qw, qx, qy, qz = q

    return np.array(
        [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )


def matrix_to_rt(T):
    return T[:3, :3].copy(), T[:3, 3].reshape(3, 1).copy()


def rt_to_matrix(R, t):
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = np.array(t).reshape(3)
    return T


def invert_T(T):
    R = T[:3, :3]
    t = T[:3, 3]
    T_inv = np.eye(4, dtype=np.float64)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -R.T @ t
    return T_inv


def save_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def matrix_to_list(T):
    return np.array(T, dtype=np.float64).tolist()


def list_to_matrix(T_list):
    return np.array(T_list, dtype=np.float64)


def rot_to_angle_deg(R):
    rvec, _ = cv2.Rodrigues(R)
    return float(np.linalg.norm(rvec) * 180.0 / np.pi)
