# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Render a point cloud along a camera path as the equirectangular video Surround is conditioned on.

Each frame draws the points into the six 90-degree faces of a cube map with OpenGL point sprites
(pyrender, offscreen through EGL) and resamples the faces into one equirectangular frame. Pixels
that no point reaches stay black. The released models were trained on renders made this way:
3840x1920 frames from 960-pixel cube faces with 7-pixel points, encoded as H.264 at CRF 18; keep
those settings, and Surround resizes the video to the canvas it generates.

Cameras are camera-to-world matrices in the point cloud's frame with OpenCV axes (x right,
y down, z forward). Yaw 0 looks along the camera's z axis, which lands in the middle column of
the equirectangular frame.

    python -m surround.tools.render_point_cloud --points cloud.npz --path path.json --output render.mp4

``cloud.npz`` holds ``points`` [N, 3] and ``colors`` [N, 3] (uint8, or floats in [0, 1]);
``path.json`` holds ``fps`` and ``camera_to_world``, a list of 4x4 matrices.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from collections.abc import Iterable
from pathlib import Path

import cv2
import numpy as np

# Yaw and pitch in degrees of the cube faces: front, right, back, left, up, down.
CUBE_FACES = ((0, 0), (90, 0), (180, 0), (-90, 0), (0, 90), (0, -90))
# OpenCV camera axes to OpenGL camera axes (y up, looking down -z).
_OPENCV_TO_OPENGL = np.diag([1.0, -1.0, -1.0, 1.0])

# The render settings the released models were trained on.
RENDER_WIDTH = 3840
RENDER_HEIGHT = 1920
CUBE_SIZE = 960
POINT_SIZE = 7.0
VIDEO_CRF = 18


def face_basis(yaw_degrees: float, pitch_degrees: float) -> np.ndarray:
    """Rows: the right, down and forward axes of a cube face in the panorama camera's frame."""
    yaw = np.deg2rad(yaw_degrees)
    pitch = np.deg2rad(pitch_degrees)
    forward = np.array(
        [np.sin(yaw) * np.cos(pitch), -np.sin(pitch), np.cos(yaw) * np.cos(pitch)]
    )
    right = np.array([np.cos(yaw), 0.0, -np.sin(yaw)])
    down = np.cross(forward, right)
    return np.stack([right, down, forward])


class EquirectangularRenderer:
    """Point-cloud renders through a cube map, resampled to equirectangular frames."""

    def __init__(
        self,
        points: np.ndarray,  # [N,3]
        colors: np.ndarray,  # [N,3], uint8 or floats in [0,1]
        *,
        width: int = RENDER_WIDTH,
        height: int = RENDER_HEIGHT,
        cube_size: int = CUBE_SIZE,
        point_size: float = POINT_SIZE,
    ) -> None:
        if width != 2 * height:
            raise ValueError(f"an equirectangular frame is twice as wide as high, got {width}x{height}")
        # pyrender picks its OpenGL platform when imported; EGL renders without a display.
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
        import pyrender

        self._pyrender = pyrender
        self.width = width
        self.height = height
        self.cube_size = cube_size
        if colors.dtype == np.uint8:
            colors = colors.astype(np.float32) / 255.0
        self.scene = pyrender.Scene(bg_color=np.zeros(4), ambient_light=np.ones(3))
        self.scene.add(
            pyrender.Mesh.from_points(
                np.asarray(points, np.float32),
                colors=np.clip(colors, 0.0, 1.0).astype(np.float32),
            )
        )
        camera = pyrender.PerspectiveCamera(yfov=np.pi / 2, aspectRatio=1.0, znear=1e-4)
        self.camera = self.scene.add(camera, pose=np.eye(4))
        self.renderer = pyrender.OffscreenRenderer(
            cube_size, cube_size, point_size=point_size
        )
        self.map_x, self.map_y = self._face_lookup()

    def _face_lookup(self) -> tuple[np.ndarray, np.ndarray]:
        """Where each equirectangular pixel's ray lands in the row of bordered cube faces."""
        x = np.arange(self.width, dtype=np.float32) + 0.5
        y = np.arange(self.height, dtype=np.float32) + 0.5
        yaw = (x / self.width * 2.0 - 1.0) * np.pi
        pitch = (0.5 - y / self.height) * np.pi
        rays = np.empty((self.height, self.width, 3), np.float32)
        rays[..., 0] = np.cos(pitch)[:, None] * np.sin(yaw)[None]
        rays[..., 1] = -np.sin(pitch)[:, None]
        rays[..., 2] = np.cos(pitch)[:, None] * np.cos(yaw)[None]
        best = np.full((self.height, self.width), -np.inf, np.float32)
        face = np.zeros((self.height, self.width), np.int8)
        map_x = np.zeros((self.height, self.width), np.float32)
        map_y = np.zeros((self.height, self.width), np.float32)
        focal = self.cube_size / 2.0
        for index, angles in enumerate(CUBE_FACES):
            local = rays @ face_basis(*angles).T.astype(np.float32)
            # Each ray goes to the face it points most directly at.
            use = local[..., 2] > best
            z = np.maximum(local[..., 2], 1e-8)
            u = local[..., 0] / z * focal + self.cube_size / 2.0 - 0.5
            v = local[..., 1] / z * focal + self.cube_size / 2.0 - 0.5
            best[use] = local[..., 2][use]
            face[use] = index
            map_x[use] = u[use]
            map_y[use] = v[use]
        # Faces are laid side by side, each with a one-pixel border.
        bordered = self.cube_size + 2
        return map_x + 1 + face.astype(np.float32) * bordered, map_y + 1

    def render(self, camera_to_world: np.ndarray) -> np.ndarray:
        """One equirectangular frame [H, W, 3] uint8 from an OpenCV camera-to-world matrix."""
        pyrender = self._pyrender
        colors, masks = [], []
        for angles in CUBE_FACES:
            face_to_camera = np.eye(4)
            face_to_camera[:3, :3] = face_basis(*angles).T
            face_to_world = np.asarray(camera_to_world, np.float64) @ face_to_camera
            self.scene.set_pose(self.camera, face_to_world @ _OPENCV_TO_OPENGL)
            color, depth = self.renderer.render(self.scene, flags=pyrender.RenderFlags.FLAT)
            colors.append(cv2.copyMakeBorder(color, 1, 1, 1, 1, cv2.BORDER_REPLICATE))
            mask = (depth > 0).astype(np.uint8) * 255
            masks.append(cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_REPLICATE))
        color = cv2.remap(
            np.concatenate(colors, axis=1),
            self.map_x,
            self.map_y,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )
        mask = cv2.remap(
            np.concatenate(masks, axis=1),
            self.map_x,
            self.map_y,
            cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
        )
        color[mask == 0] = 0
        return color

    def close(self) -> None:
        self.renderer.delete()


def write_video(frames: Iterable[np.ndarray], path: Path, fps: float) -> int:
    """Encode RGB frames as H.264 (CRF 18, yuv420p) with ffmpeg; returns the frame count."""
    process: subprocess.Popen[bytes] | None = None
    count = 0
    for frame in frames:
        if process is None:
            height, width = frame.shape[:2]
            process = subprocess.Popen(
                [
                    "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "rawvideo", "-pix_fmt", "rgb24", "-s:v", f"{width}x{height}",
                    "-r", f"{fps:g}", "-i", "-", "-an",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", str(VIDEO_CRF),
                    "-pix_fmt", "yuv420p", str(path),
                ],
                stdin=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        assert process.stdin is not None
        process.stdin.write(np.ascontiguousarray(frame, np.uint8).tobytes())
        count += 1
    if process is None:
        raise ValueError("no frames to encode")
    assert process.stdin is not None and process.stderr is not None
    process.stdin.close()
    error = process.stderr.read().decode(errors="replace").strip()
    if process.wait() != 0:
        raise RuntimeError(f"ffmpeg failed for {path}: {error}")
    return count


def load_point_cloud(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path) as cloud:
        return cloud["points"], cloud["colors"]


def load_path(path: Path) -> tuple[np.ndarray, float]:
    """Camera-to-world matrices [T, 4, 4] and the frame rate of a ``path.json``."""
    data = json.loads(path.read_text())
    cameras = np.asarray(data["camera_to_world"], np.float64)
    if cameras.ndim != 3 or cameras.shape[1:] != (4, 4):
        raise ValueError(f"{path}: camera_to_world must be a list of 4x4 matrices")
    return cameras, float(data["fps"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--points", type=Path, required=True, help="point cloud .npz (points, colors)")
    parser.add_argument("--path", type=Path, required=True, help="camera path .json (fps, camera_to_world)")
    parser.add_argument("--output", type=Path, required=True, help="output .mp4")
    parser.add_argument("--width", type=int, default=RENDER_WIDTH)
    parser.add_argument("--cube-size", type=int, default=CUBE_SIZE)
    parser.add_argument("--point-size", type=float, default=POINT_SIZE)
    args = parser.parse_args()
    points, colors = load_point_cloud(args.points)
    cameras, fps = load_path(args.path)
    renderer = EquirectangularRenderer(
        points,
        colors,
        width=args.width,
        height=args.width // 2,
        cube_size=args.cube_size,
        point_size=args.point_size,
    )
    try:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        count = write_video((renderer.render(c2w) for c2w in cameras), args.output, fps)
    finally:
        renderer.close()
    print(f"wrote {count} frames at {fps:g} fps to {args.output}")


if __name__ == "__main__":
    main()
