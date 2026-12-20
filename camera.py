#!/usr/bin/env python3
"""
Lite6 Live Camera and Object Detection Module.

Features:
1. Render live MuJoCo overhead camera.
2. Detect colored objects using HSV segmentation.
3. Restrict detection to the table ROI.
4. Calculate object pixel centroids.
5. Convert pixel coordinates to MuJoCo world XY.
6. Display live segmentation and detection results.
"""

import cv2
import mujoco
import numpy as np


# ==================================================
# 1. CONFIGURATION
# ==================================================

CAMERA_WINDOW_WIDTH = 800
CAMERA_WINDOW_HEIGHT = 600

MINIMUM_AREA = 300

TABLE_SURFACE_Z = 0.78

TABLE_X_MIN = -0.60
TABLE_X_MAX = 0.60

TABLE_Y_MIN = -0.40
TABLE_Y_MAX = 0.40


# ==================================================
# 2. CAMERA CONFIGURATION
# ==================================================

PREFERRED_CAMERA_NAMES = (
    "top_camera",
    "overhead_camera",
    "camera_top",
    "fixed_camera",
)


# ==================================================
# 3. TABLE CALIBRATION
# ==================================================

TABLE_CORNERS = np.array([
    [143, 129],
    [656, 129],
    [656, 471],
    [143, 471]
], dtype=np.int32)


PIXEL_POINTS = np.array([
    [143, 129],
    [656, 129],
    [656, 471],
    [143, 471]
], dtype=np.float32)


WORLD_POINTS = np.array([
    [-0.60,  0.40],
    [ 0.60,  0.40],
    [ 0.60, -0.40],
    [-0.60, -0.40]
], dtype=np.float32)


# ==================================================
# 4. HSV COLOR RANGES
# ==================================================

COLOR_RANGES = {

    "red": [
        (
            np.array([0, 100, 50]),
            np.array([10, 255, 255])
        ),
        (
            np.array([170, 100, 50]),
            np.array([180, 255, 255])
        )
    ],

    "blue": [
        (
            np.array([95, 80, 50]),
            np.array([130, 255, 255])
        )
    ],

    "green": [
        (
            np.array([45, 80, 50]),
            np.array([90, 255, 255])
        )
    ],

    "purple": [
        (
            np.array([135, 70, 50]),
            np.array([165, 255, 255])
        )
    ]
}


DRAW_COLORS = {

    "red": (0, 0, 255),

    "blue": (255, 0, 0),

    "green": (0, 255, 0),

    "purple": (255, 0, 255)
}


# ==================================================
# 5. CAMERA CLASS
# ==================================================

class OverheadCamera:

    def __init__(self, model, data):

        self.model = model
        self.data = data

        self.camera_id = self.find_overhead_camera()

        self.renderer = mujoco.Renderer(
            self.model,
            height=CAMERA_WINDOW_HEIGHT,
            width=CAMERA_WINDOW_WIDTH
        )

        # Create table mask and homography
        self.table_mask = np.zeros(
            (
                CAMERA_WINDOW_HEIGHT,
                CAMERA_WINDOW_WIDTH
            ),
            dtype=np.uint8
        )

        cv2.fillPoly(
            self.table_mask,
            [TABLE_CORNERS],
            255
        )

        self.H, status = cv2.findHomography(
            PIXEL_POINTS,
            WORLD_POINTS,
            method=0
        )

        if self.H is None:
            raise RuntimeError(
                "Camera calibration failed!"
            )

        self.kernel = np.ones(
            (5, 5),
            dtype=np.uint8
        )

        self.last_detections = []

        print("[Camera] Initialized successfully.")

        print("[Camera] Homography matrix:")
        print(self.H)


    def get_object_by_color(self, requested_color):

        requested_color = requested_color.lower()

        detections = self.get_detections()

        matching_objects = [
            obj for obj in detections
            if obj["color"] == requested_color
        ]

        if len(matching_objects) == 0:
            raise RuntimeError(
                f"No {requested_color} object detected by camera."
            )

        if len(matching_objects) > 1:
            raise RuntimeError(
                f"Multiple {requested_color} objects detected. "
                "Cannot determine which object to pick."
            )

        return matching_objects[0]
    # ==================================================
    # 6. FIND OVERHEAD CAMERA
    # ==================================================

    def find_overhead_camera(self):

        camera_count = int(self.model.ncam)

        camera_names = [

            mujoco.mj_id2name(
                self.model,
                mujoco.mjtObj.mjOBJ_CAMERA,
                i
            ) or f"camera_{i}"

            for i in range(camera_count)
        ]

        for preferred in PREFERRED_CAMERA_NAMES:

            for camera_id, name in enumerate(camera_names):

                if name == preferred:

                    print(
                        f"[Camera] Using camera: {name}"
                    )

                    return camera_id

        for camera_id, name in enumerate(camera_names):

            lower_name = name.lower()

            if (
                "overhead" in lower_name
                or "top" in lower_name
            ):

                print(
                    f"[Camera] Using camera: {name}"
                )

                return camera_id

        raise ValueError(
            "Could not identify overhead camera. "
            f"Available cameras: {camera_names}"
        )


    # ==================================================
    # 7. DETECT OBJECTS
    # ==================================================

    def detect_objects(self, image):

        height, width = image.shape[:2]

        output = image.copy()

        segmentation = np.zeros_like(image)

        # Convert BGR to HSV
        hsv = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2HSV
        )

        detected_objects = []

        # Process each color
        for color_name, ranges in COLOR_RANGES.items():

            color_mask = np.zeros(
                (height, width),
                dtype=np.uint8
            )

            # Combine HSV ranges
            for lower, upper in ranges:

                partial_mask = cv2.inRange(
                    hsv,
                    lower,
                    upper
                )

                color_mask = cv2.bitwise_or(
                    color_mask,
                    partial_mask
                )

            # Restrict detection to table
            color_mask = cv2.bitwise_and(
                color_mask,
                self.table_mask
            )

            # Remove noise
            color_mask = cv2.morphologyEx(
                color_mask,
                cv2.MORPH_OPEN,
                self.kernel
            )

            color_mask = cv2.morphologyEx(
                color_mask,
                cv2.MORPH_CLOSE,
                self.kernel
            )

            # Find contours
            contours, _ = cv2.findContours(
                color_mask,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE
            )

            for contour in contours:

                area = cv2.contourArea(contour)

                if area < MINIMUM_AREA:
                    continue

                # Calculate centroid
                moments = cv2.moments(contour)

                if moments["m00"] == 0:
                    continue

                center_x = int(
                    moments["m10"] / moments["m00"]
                )

                center_y = int(
                    moments["m01"] / moments["m00"]
                )

                pixel_center = (
                    center_x,
                    center_y
                )

                # ==================================
                # PIXEL TO WORLD COORDINATES
                # ==================================

                pixel = np.array(
                    [[pixel_center]],
                    dtype=np.float32
                )

                world = cv2.perspectiveTransform(
                    pixel,
                    self.H
                )

                world_x = float(
                    world[0, 0, 0]
                )

                world_y = float(
                    world[0, 0, 1]
                )

                # ==================================
                # SAVE DETECTION
                # ==================================

                detection = {

                    "color": color_name,

                    "center_pixel": pixel_center,

                    "world_xy": (
                        world_x,
                        world_y
                    ),

                    "area": float(area),

                    "table_z": TABLE_SURFACE_Z
                }

                detected_objects.append(
                    detection
                )

                # ==================================
                # DRAW SEGMENTATION
                # ==================================

                draw_color = DRAW_COLORS[color_name]

                cv2.drawContours(
                    segmentation,
                    [contour],
                    -1,
                    draw_color,
                    thickness=cv2.FILLED
                )

                cv2.drawContours(
                    output,
                    [contour],
                    -1,
                    draw_color,
                    thickness=2
                )

                cv2.circle(
                    output,
                    pixel_center,
                    5,
                    (255, 255, 255),
                    -1
                )

                # Draw labels
                label = (
                    f"{color_name} "
                    f"({world_x:.3f}, {world_y:.3f})"
                )

                cv2.putText(
                    output,
                    label,
                    (
                        center_x - 60,
                        center_y - 15
                    ),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    draw_color,
                    2
                )

        # Draw table boundary
        cv2.polylines(
            output,
            [TABLE_CORNERS],
            True,
            (0, 255, 255),
            2
        )

        self.last_detections = detected_objects

        return output, segmentation, detected_objects


    # ==================================================
    # 8. LIVE CAMERA UPDATE
    # ==================================================

    def update(self):

        # Render live MuJoCo camera
        self.renderer.update_scene(
            self.data,
            camera=self.camera_id
        )

        frame = self.renderer.render()

        # RGB to BGR
        frame_bgr = cv2.cvtColor(
            frame,
            cv2.COLOR_RGB2BGR
        )

        # Detect objects in live frame
        output, segmentation, detections = (
            self.detect_objects(frame_bgr)
        )

        # Display original live camera
        cv2.imshow(
            "Lite6 - Overhead Camera",
            frame_bgr
        )

        # Display segmentation
        cv2.imshow(
            "Lite6 - Segmentation",
            segmentation
        )

        # Display object detection
        cv2.imshow(
            "Lite6 - Object Detection",
            output
        )

        cv2.waitKey(1)

        return detections


    # ==================================================
    # 9. GET DETECTED OBJECTS
    # ==================================================

    def get_detections(self):

        return self.last_detections


    # ==================================================
    # 10. PRINT DETECTIONS
    # ==================================================

    def print_detections(self):

        print(
            "\n========== DETECTED OBJECTS =========="
        )

        for obj in self.last_detections:

            world_x, world_y = obj["world_xy"]

            print(
                f"Color: {obj['color']}, "
                f"Pixel: {obj['center_pixel']}, "
                f"Area: {obj['area']:.1f}, "
                f"World X: {world_x:.4f}, "
                f"World Y: {world_y:.4f}"
            )

        print(
            "Total objects:",
            len(self.last_detections)
        )


    # ==================================================
    # 11. CLOSE CAMERA
    # ==================================================

    def close(self):

        self.renderer.close()

        cv2.destroyAllWindows()

        print("[Camera] Camera closed.")