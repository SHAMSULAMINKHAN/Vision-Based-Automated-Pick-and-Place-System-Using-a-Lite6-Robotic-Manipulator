#!/usr/bin/env python3
"""
Lite6 MuJoCo pick-and-place controller.

Responsibilities
-----------------
1. Load ONE MuJoCo model and ONE MjData instance.
2. Open the MuJoCo passive viewer.
3. Initialize the separate overhead camera module.
4. Receive task commands over localhost TCP as newline-delimited JSON.
5. Select a free-joint object by its simulated visual color.
6. Pick it using vacuum/object collision detection and a weld equality.
7. Place its geometric centre at the requested table XY position.
8. Return the robot to the joint configuration present at startup.

Run from the Dobot project root:
    python scripts/new.py
"""

from __future__ import annotations

import json
import math
import queue
import socket
import threading
import time

from dataclasses import dataclass
from typing import Optional

import mujoco
import mujoco.viewer
import numpy as np

# Separate camera module
from camera import OverheadCamera
from result import ExperimentLogger

experiment = ExperimentLogger()


# =============================================================================
# 1. CONFIGURATION
# =============================================================================

MODEL_PATH = "scripts/scene.xml"

# Lite6 arm
JOINT_NAMES = (
    "joint1", "joint2", "joint3",
    "joint4", "joint5", "joint6",
)

TCP_SITE_NAME = "end_effector"
GRIPPER_BODY_NAME = "gripper_body"
VACUUM_GEOM_NAME = "gripper_lite_body_c"
WELD_NAME = "vacuum_weld"

# Table surface height
DEFAULT_TABLE_SURFACE_Z = 0.78

# Motion clearances (metres)
PICK_APPROACH_CLEARANCE = 0.02
PLACE_APPROACH_CLEARANCE = 0.10
LIFT_CLEARANCE = 0.12
DESCENT_INCREMENT = 0.002
MAX_PICK_DESCENT_BELOW_OBJECT_TOP = 0.025
PLACE_SURFACE_CLEARANCE = 0.003

# Timing
APPROACH_DURATION = 1.0
JOINT_MOVE_DURATION = 1.0
DESCENT_STEP_DURATION = 0.045
SETTLE_DURATION = 0.1
VIEWER_SYNC_EVERY_STEPS = 1

# IK
POSITION_TOLERANCE = 0.0015
ORIENTATION_TOLERANCE = np.deg2rad(1.5)
MAX_IK_ITERATIONS = 1200
DAMPING = 0.035
ORIENTATION_WEIGHT = 0.30
MAX_IK_JOINT_STEP = 0.05

# Suction tool local +Z points down
TARGET_TCP_AXIS = np.array([0.0, 0.0, -1.0], dtype=float)

# Color matching
COLOR_RGB = {
    "red":    np.array([1.0, 0.0, 0.0]),
    "blue":   np.array([0.0, 0.0, 1.0]),
    "green":  np.array([0.0, 1.0, 0.0]),
    "purple": np.array([1.0, 0.0, 1.0]),
}

COLOR_TOLERANCE = 0.48

# TCP communication
SERVER_HOST = "127.0.0.1"
SERVER_PORT = 5005


# =============================================================================
# 2. DATA STRUCTURES AND GLOBAL VARIABLES
# =============================================================================

@dataclass
class ObjectGeometry:
    body_id: int
    geom_ids: list[int]
    center: np.ndarray
    minimum_z: float
    maximum_z: float

    @property
    def height(self) -> float:
        return float(self.maximum_z - self.minimum_z)

    @property
    def half_height(self) -> float:
        return 0.5 * self.height

    @property
    def top_z(self) -> float:
        return float(self.maximum_z)


task_queue: queue.Queue = queue.Queue()

status_clients: list[socket.socket] = []
status_clients_lock = threading.Lock()

server_stop = threading.Event()

viewer = None
camera = None


# =============================================================================
# 3. GENERAL UTILITIES
# =============================================================================

def log(message: str) -> None:
    print(f"[Lite6] {message}", flush=True)


def send_json_line(sock: socket.socket, payload: dict) -> None:

    message = json.dumps(payload, separators=(",", ":")) + "\n"

    sock.sendall(message.encode("utf-8"))


def publish_status(state: str, message: str, **extra) -> None:

    payload = {
        "type": "status",
        "state": state,
        "message": message,
        **extra,
    }

    log(f"{state.upper()}: {message}")

    dead_clients = []

    with status_clients_lock:

        for client in status_clients:

            try:
                send_json_line(client, payload)

            except OSError:
                dead_clients.append(client)

        for client in dead_clients:

            try:
                status_clients.remove(client)
            except ValueError:
                pass

            try:
                client.close()
            except OSError:
                pass


# =============================================================================
# 4. TCP COMMUNICATION SERVER
# =============================================================================

def client_connection_loop(client: socket.socket, address) -> None:

    log(f"Control-panel connection from {address}")

    with status_clients_lock:
        status_clients.append(client)

    buffer = b""

    try:

        client.settimeout(0.5)

        while not server_stop.is_set():

            try:
                chunk = client.recv(4096)

            except socket.timeout:
                continue

            if not chunk:
                break

            buffer += chunk

            while b"\n" in buffer:

                raw_line, buffer = buffer.split(b"\n", 1)

                if not raw_line.strip():
                    continue

                try:

                    command = json.loads(raw_line.decode("utf-8"))

                    task_queue.put(command)

                    send_json_line(client, {
                        "type": "ack",
                        "accepted": True,
                        "message": "Task received by MuJoCo controller",
                    })

                except (json.JSONDecodeError, UnicodeDecodeError) as exc:

                    send_json_line(client, {
                        "type": "ack",
                        "accepted": False,
                        "message": f"Invalid JSON command: {exc}",
                    })

    except OSError:
        pass

    finally:

        with status_clients_lock:

            try:
                status_clients.remove(client)
            except ValueError:
                pass

        try:
            client.close()
        except OSError:
            pass

        log(f"Control-panel connection closed: {address}")


def communication_server() -> None:

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)

    server.setsockopt(
        socket.SOL_SOCKET,
        socket.SO_REUSEADDR,
        1
    )

    server.bind((SERVER_HOST, SERVER_PORT))

    server.listen(5)

    server.settimeout(0.5)

    log(
        f"Waiting for control-panel commands on "
        f"{SERVER_HOST}:{SERVER_PORT}"
    )

    try:

        while not server_stop.is_set():

            try:
                client, address = server.accept()

            except socket.timeout:
                continue

            thread = threading.Thread(
                target=client_connection_loop,
                args=(client, address),
                daemon=True,
            )

            thread.start()

    finally:
        server.close()


# =============================================================================
# 5. LOAD THE SINGLE MUJOCO SIMULATION
# =============================================================================

def require_id(object_type, name: str) -> int:

    object_id = mujoco.mj_name2id(
        model,
        object_type,
        name
    )

    if object_id < 0:
        raise ValueError(
            f"Could not find '{name}' in {MODEL_PATH}"
        )

    return int(object_id)


log(f"Loading model: {MODEL_PATH}")

model = mujoco.MjModel.from_xml_path(MODEL_PATH)

data = mujoco.MjData(model)

dt = float(model.opt.timestep)


# =============================================================================
# 6. FIND ROBOT AND GRIPPER IDS
# =============================================================================

tcp_site_id = require_id(
    mujoco.mjtObj.mjOBJ_SITE,
    TCP_SITE_NAME
)

gripper_body_id = require_id(
    mujoco.mjtObj.mjOBJ_BODY,
    GRIPPER_BODY_NAME
)

vacuum_geom_id = require_id(
    mujoco.mjtObj.mjOBJ_GEOM,
    VACUUM_GEOM_NAME
)

weld_id = require_id(
    mujoco.mjtObj.mjOBJ_EQUALITY,
    WELD_NAME
)


# =============================================================================
# 7. FIND JOINTS AND ACTUATORS
# =============================================================================

joint_ids = []
qpos_addresses = []
dof_addresses = []
actuator_ids = []

for joint_name in JOINT_NAMES:

    joint_id = require_id(
        mujoco.mjtObj.mjOBJ_JOINT,
        joint_name
    )

    if model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_HINGE:
        raise ValueError(
            f"{joint_name} is not a hinge joint"
        )

    matches = np.where(
        model.actuator_trnid[:, 0] == joint_id
    )[0]

    if len(matches) != 1:

        raise ValueError(
            f"Expected exactly one actuator for {joint_name}; "
            f"found {len(matches)}"
        )

    joint_ids.append(joint_id)

    qpos_addresses.append(
        int(model.jnt_qposadr[joint_id])
    )

    dof_addresses.append(
        int(model.jnt_dofadr[joint_id])
    )

    actuator_ids.append(
        int(matches[0])
    )


joint_ids = np.asarray(joint_ids, dtype=int)

qpos_addresses = np.asarray(
    qpos_addresses,
    dtype=int
)

dof_addresses = np.asarray(
    dof_addresses,
    dtype=int
)

actuator_ids = np.asarray(
    actuator_ids,
    dtype=int
)

joint_limits = model.jnt_range[joint_ids].copy()


# =============================================================================
# 8. INITIALIZE SIMULATION
# =============================================================================

data.eq_active[weld_id] = 0

mujoco.mj_forward(model, data)

INITIAL_Q = data.qpos[qpos_addresses].copy()

jacobian_position = np.zeros((3, model.nv))

jacobian_rotation = np.zeros((3, model.nv))

log("MuJoCo model loaded.")

log(
    f"Initial joint configuration: "
    f"{np.round(INITIAL_Q, 4).tolist()}"
)


# =============================================================================
# 9. INITIALIZE SEPARATE CAMERA MODULE
# =============================================================================

camera = OverheadCamera(model, data)


# =============================================================================
# 10. OBJECT COLOR AND GEOMETRY
# =============================================================================

def is_free_joint_body(body_id: int) -> bool:

    first = int(model.body_jntadr[body_id])

    count = int(model.body_jntnum[body_id])

    for joint_id in range(first, first + count):

        if model.jnt_type[joint_id] == mujoco.mjtJoint.mjJNT_FREE:
            return True

    return False


def geom_rgb(geom_id: int) -> np.ndarray:

    material_id = int(model.geom_matid[geom_id])

    if material_id >= 0:
        return model.mat_rgba[material_id, :3].copy()

    return model.geom_rgba[geom_id, :3].copy()


def body_matches_color(
    body_id: int,
    requested_color: str
) -> bool:

    target_rgb = COLOR_RGB[requested_color]

    first_geom = int(model.body_geomadr[body_id])

    geom_count = int(model.body_geomnum[body_id])

    for geom_id in range(
        first_geom,
        first_geom + geom_count
    ):

        material_id = int(model.geom_matid[geom_id])

        alpha = (
            model.mat_rgba[material_id, 3]
            if material_id >= 0
            else model.geom_rgba[geom_id, 3]
        )

        if alpha < 0.5:
            continue

        rgb = geom_rgb(geom_id)

        if float(np.linalg.norm(rgb - target_rgb)) <= COLOR_TOLERANCE:
            return True

    return False


def find_object_by_color(requested_color: str) -> int:

    if requested_color not in COLOR_RGB:

        raise ValueError(
            f"Unsupported color '{requested_color}'. Choose: "
            + ", ".join(COLOR_RGB.keys())
        )

    candidates = []

    for body_id in range(1, model.nbody):

        if not is_free_joint_body(body_id):
            continue

        if body_id == gripper_body_id:
            continue

        if body_matches_color(body_id, requested_color):

            body_name = mujoco.mj_id2name(
                model,
                mujoco.mjtObj.mjOBJ_BODY,
                body_id
            ) or f"body_{body_id}"

            candidates.append((body_id, body_name))

    if len(candidates) == 0:

        raise RuntimeError(
            f"No movable object with simulated color "
            f"'{requested_color}' was found."
        )

    if len(candidates) > 1:

        names = [name for _, name in candidates]

        raise RuntimeError(
            f"More than one movable object matches "
            f"'{requested_color}': {names}. "
            "Make the selected color unique before starting."
        )

    body_id, body_name = candidates[0]

    log(
        f"Selected {requested_color} object: {body_name}"
    )

    return body_id


# =============================================================================
# 11. OBJECT GEOMETRY MEASUREMENT
# =============================================================================

def geom_vertical_half_extent(geom_id: int) -> float:

    geom_type = model.geom_type[geom_id]

    size = model.geom_size[geom_id]

    rotation = data.geom_xmat[geom_id].reshape(3, 3)

    world_z_in_geom = rotation[2, :]

    if geom_type == mujoco.mjtGeom.mjGEOM_SPHERE:
        return float(size[0])

    if geom_type == mujoco.mjtGeom.mjGEOM_BOX:

        return float(
            np.sum(
                np.abs(world_z_in_geom) * size[:3]
            )
        )

    if geom_type == mujoco.mjtGeom.mjGEOM_CYLINDER:

        axial = (
            abs(float(world_z_in_geom[2]))
            * float(size[1])
        )

        radial = math.sqrt(
            max(
                0.0,
                1.0 - float(world_z_in_geom[2]) ** 2
            )
        )

        return axial + radial * float(size[0])

    if geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE:

        axial = (
            abs(float(world_z_in_geom[2]))
            * float(size[1])
        )

        return axial + float(size[0])

    if geom_type == mujoco.mjtGeom.mjGEOM_ELLIPSOID:

        return float(
            np.linalg.norm(world_z_in_geom * size[:3])
        )

    if geom_type == mujoco.mjtGeom.mjGEOM_MESH:

        return float(model.geom_rbound[geom_id])

    raise RuntimeError(
        f"Unsupported geom type {int(geom_type)}"
    )


def get_object_geometry(body_id: int) -> ObjectGeometry:

    first_geom = int(model.body_geomadr[body_id])

    geom_count = int(model.body_geomnum[body_id])

    if geom_count <= 0:
        raise RuntimeError(
            "Selected object body has no geoms."
        )

    geom_ids = list(
        range(
            first_geom,
            first_geom + geom_count
        )
    )

    lower_values = []

    upper_values = []

    for geom_id in geom_ids:

        half_extent = geom_vertical_half_extent(geom_id)

        geom_center_z = float(
            data.geom_xpos[geom_id, 2]
        )

        lower_values.append(
            geom_center_z - half_extent
        )

        upper_values.append(
            geom_center_z + half_extent
        )

    minimum_z = float(min(lower_values))

    maximum_z = float(max(upper_values))

    body_position = data.xpos[body_id].copy()

    center = np.array([
        body_position[0],
        body_position[1],
        0.5 * (minimum_z + maximum_z),
    ])

    return ObjectGeometry(
        body_id=body_id,
        geom_ids=geom_ids,
        center=center,
        minimum_z=minimum_z,
        maximum_z=maximum_z,
    )


# =============================================================================
# 12. INVERSE KINEMATICS
# =============================================================================


def solve_ik(target_position: np.ndarray, seed: np.ndarray) -> np.ndarray:
    target_position = np.asarray(target_position, dtype=float)
    q = np.asarray(seed, dtype=float).copy()

    saved_qpos = data.qpos.copy()

    # IK attempt information
    iterations_used = 0
    converged = False
    error_message = ""

    final_position_error = None
    final_orientation_error = None

    attempt_number = experiment.ik_call_count + 1

    try:
        for iteration in range(1, MAX_IK_ITERATIONS + 1):
            iterations_used = iteration

            data.qpos[qpos_addresses] = q
            mujoco.mj_forward(model, data)

            # Current TCP position and orientation
            current_position = data.site_xpos[tcp_site_id].copy()
            rotation = data.site_xmat[tcp_site_id].reshape(3, 3)

            current_axis = rotation[:, 2].copy()

            # Calculate position error
            position_error = target_position - current_position
            final_position_error = float(np.linalg.norm(position_error))

            # Calculate orientation error
            cross_error = np.cross(current_axis, TARGET_TCP_AXIS)

            dot_value = float(
                np.clip(
                    np.dot(current_axis, TARGET_TCP_AXIS),
                    -1.0,
                    1.0
                )
            )

            final_orientation_error = math.acos(dot_value)

            # Check convergence
            if (
                final_position_error < POSITION_TOLERANCE
                and final_orientation_error < ORIENTATION_TOLERANCE
            ):
                converged = True
                return q.copy()

            # Calculate Jacobian
            mujoco.mj_jacSite(
                model,
                data,
                jacobian_position,
                jacobian_rotation,
                tcp_site_id
            )

            jp = jacobian_position[:, dof_addresses]
            jr = jacobian_rotation[:, dof_addresses]

            jacobian = np.vstack((
                jp,
                ORIENTATION_WEIGHT * jr
            ))

            error = np.concatenate((
                position_error,
                ORIENTATION_WEIGHT * cross_error
            ))

            # Damped least-squares IK
            system = (
                jacobian @ jacobian.T
                + (DAMPING ** 2) * np.eye(6)
            )

            dq = jacobian.T @ np.linalg.solve(system, error)

            # Limit joint movement per iteration
            dq = np.clip(
                dq,
                -MAX_IK_JOINT_STEP,
                MAX_IK_JOINT_STEP
            )

            q += dq

            # Apply joint limits
            q = np.clip(
                q,
                joint_limits[:, 0],
                joint_limits[:, 1]
            )

        raise RuntimeError(
            "IK did not converge for TCP target "
            f"{np.round(target_position, 4).tolist()}"
        )

    except Exception as exc:
        error_message = str(exc)
        raise

    finally:
        # Store this IK attempt in the existing experiment logger
        try:
            experiment.record_ik(
                target_position=target_position,
                converged=converged,
                iterations=iterations_used,
                final_position_error=final_position_error,
                final_orientation_error=(
                    np.rad2deg(final_orientation_error)
                    if final_orientation_error is not None
                    else None
                ),
                error=error_message
            )

            # Print IK attempt information
            status = "SUCCESS" if converged else "FAILED"

            position_text = (
                f"{final_position_error:.6f} m"
                if final_position_error is not None
                else "N/A"
            )

            orientation_text = (
                f"{np.rad2deg(final_orientation_error):.4f} deg"
                if final_orientation_error is not None
                else "N/A"
            )

            log(
                f"IK Attempt #{attempt_number} | "
                f"Status: {status} | "
                f"Iterations: {iterations_used} | "
                f"Position Error: {position_text} | "
                f"Orientation Error: {orientation_text}"
            )

            if error_message:
                log(f"IK Error: {error_message}")

        except Exception as log_error:
            log(f"WARNING: Could not record IK attempt: {log_error}")

        finally:
            # Restore simulation state
            data.qpos[:] = saved_qpos
            mujoco.mj_forward(model, data)


# =============================================================================
# 13. PHYSICS STEPPING AND JOINT MOVEMENT
# =============================================================================

def simulation_step(
    duration: float,
    target_body_id: Optional[int] = None
) -> bool:

    steps = max(
        1,
        int(duration / dt)
    )

    for step in range(steps):

        mujoco.mj_step(model, data)

        if (
            target_body_id is not None
            and vacuum_contact_detected(target_body_id)
        ):

            if viewer is not None and viewer.is_running():
                viewer.sync()

            camera.update()

            return True

        if step % VIEWER_SYNC_EVERY_STEPS == 0:

            if viewer is not None and viewer.is_running():
                viewer.sync()

            camera.update()

            time.sleep(
                dt * VIEWER_SYNC_EVERY_STEPS
            )

    return False


def command_joints(
    target_q: np.ndarray,
    duration: float
) -> None:

    target_q = np.asarray(
        target_q,
        dtype=float
    )

    data.ctrl[actuator_ids] = target_q

    simulation_step(duration)


def move_tcp(
    target_position: np.ndarray,
    seed: np.ndarray,
    duration: float
) -> np.ndarray:

    target_q = solve_ik(
        target_position,
        seed
    )

    command_joints(
        target_q,
        duration
    )

    return target_q


def descend_until_contact(
    start_position: np.ndarray,
    lowest_z: float,
    seed: np.ndarray,
    target_body_id: int,
    step_duration: float,
) -> tuple[bool, np.ndarray]:

    current_q = seed.copy()

    z_values = np.arange(
        float(start_position[2]) - DESCENT_INCREMENT,
        float(lowest_z) - 1e-9,
        -DESCENT_INCREMENT,
    )

    for index, z_value in enumerate(z_values):

        target = np.array([
            start_position[0],
            start_position[1],
            z_value,
        ])

        current_q = solve_ik(
            target,
            current_q
        )

        data.ctrl[actuator_ids] = current_q

        if simulation_step(
            step_duration,
            target_body_id=target_body_id
        ):

            log(
                f"Contact detected during descent "
                f"step {index + 1}."
            )

            current_q = data.qpos[
                qpos_addresses
            ].copy()

            data.ctrl[actuator_ids] = current_q

            return True, current_q

    current_q = data.qpos[
        qpos_addresses
    ].copy()

    data.ctrl[actuator_ids] = current_q

    return False, current_q


# =============================================================================
# 14. VACUUM CONTACT AND WELD
# =============================================================================

def vacuum_contact_detected(
    target_body_id: int
) -> bool:

    first_geom = int(
        model.body_geomadr[target_body_id]
    )

    geom_count = int(
        model.body_geomnum[target_body_id]
    )

    target_geom_ids = set(
        range(
            first_geom,
            first_geom + geom_count
        )
    )

    for contact_index in range(data.ncon):

        contact = data.contact[contact_index]

        if (
            contact.geom1 == vacuum_geom_id
            and contact.geom2 in target_geom_ids
        ):
            return True

        if (
            contact.geom2 == vacuum_geom_id
            and contact.geom1 in target_geom_ids
        ):
            return True

    return False


def activate_vacuum(
    target_body_id: int
) -> None:

    model.eq_obj1id[weld_id] = gripper_body_id

    model.eq_obj2id[weld_id] = target_body_id

    gripper_position = data.xpos[
        gripper_body_id
    ].copy()

    object_position = data.xpos[
        target_body_id
    ].copy()

    gripper_rotation = (
        data.xmat[gripper_body_id]
        .reshape(3, 3)
        .copy()
    )

    object_rotation = (
        data.xmat[target_body_id]
        .reshape(3, 3)
        .copy()
    )

    relative_position = (
        gripper_rotation.T
        @ (object_position - gripper_position)
    )

    relative_rotation = (
        gripper_rotation.T
        @ object_rotation
    )

    relative_quaternion = np.zeros(4)

    mujoco.mju_mat2Quat(
        relative_quaternion,
        relative_rotation.reshape(-1),
    )

    model.eq_data[weld_id, 3:6] = relative_position

    model.eq_data[weld_id, 6:10] = relative_quaternion

    data.eq_active[weld_id] = 1

    mujoco.mj_forward(model, data)

    log("Vacuum weld activated.")


def deactivate_vacuum() -> None:

    data.eq_active[weld_id] = 0

    mujoco.mj_forward(model, data)

    log("Vacuum weld released.")


# =============================================================================
# 15. TASK COMMAND PARSING
# =============================================================================

def parse_task(
    command: dict
) -> tuple[str, np.ndarray]:

    if not isinstance(command, dict):
        raise ValueError(
            "Command must be a JSON object."
        )

    color = str(
        command.get("color", "")
    ).strip().lower()

    if color not in COLOR_RGB:

        raise ValueError(
            "Task must contain a supported color: "
            + ", ".join(COLOR_RGB.keys())
        )

    destination = command.get("destination")

    if (
        not isinstance(destination, (list, tuple))
        or len(destination) not in (2, 3)
    ):

        raise ValueError(
            "destination must contain "
            "[x, y] or [x, y, table_surface_z]."
        )

    destination_values = np.asarray(
        destination,
        dtype=float
    )

    if not np.all(np.isfinite(destination_values)):

        raise ValueError(
            "Destination coordinates must be finite numbers."
        )

    destination_xyz = np.array([
        float(destination_values[0]),
        float(destination_values[1]),
        (
            float(destination_values[2])
            if len(destination_values) == 3
            else DEFAULT_TABLE_SURFACE_Z
        ),
    ])

    return color, destination_xyz



def execute_sorting_sequence(commands):

    total = len(commands)

    for index, command in enumerate(commands):

        color = command["color"]

        publish_status(
            "sorting",
            f"Sorting object {index + 1}/{total}: {color}"
        )

        execute_pick_and_place(command)

    publish_status(
        "returning_home",
        "All objects sorted. Returning to initial position."
    )

    command_joints(INITIAL_Q, JOINT_MOVE_DURATION)

    publish_status(
        "completed",
        "All objects sorted successfully. Robot returned home."
    )




# =============================================================================
# 16. PICK AND PLACE TASK
# =============================================================================

def execute_pick_and_place(
    command: dict
) -> None:

    color, destination = parse_task(command)

    target_body_id = find_object_by_color(color)
    object_name = mujoco.mj_id2name(
        model,
        mujoco.mjtObj.mjOBJ_BODY,
        target_body_id
    )

    if object_name is None:
        object_name = f"body_{target_body_id}"

    data.eq_active[weld_id] = 0

    mujoco.mj_forward(model, data)

    # Get object position from live overhead camera
    camera_detection = camera.get_object_by_color(color)
    

    camera_x, camera_y = camera_detection["world_xy"]
    # Store camera-detected position for experiment logging
    camera_position = np.array([
        camera_x,
        camera_y
    ], dtype=float)

    # Still use MuJoCo to measure object height
    object_info = get_object_geometry(target_body_id)

    object_top_z = object_info.top_z
    object_half_height = object_info.half_height

    # Camera coordinates are now the source of XY position
    camera_object_center = np.array([
        camera_x,
        camera_y,
        object_info.center[2]
    ])

    log(
        f"Camera detected {color} object at "
        f"X={camera_x:.4f}, Y={camera_y:.4f}"
    )

    publish_status(
        "preparing",
        f"Selected {color} object. "
        "Calculating pick and place targets.",
        object_body_id=int(target_body_id),
        object_height=float(object_info.height),
    )

    log(
        f"Object centre estimate: "
        f"{np.round(object_info.center, 4)}"
    )

    log(
        f"Object height: {object_info.height:.4f} m"
    )

    log(
        f"Object top Z: {object_top_z:.4f} m"
    )


    # Start recording experiment data

    experiment.start_object(
        color=color,
        shape=object_name,
        camera_position=camera_position,
        actual_position=object_info.center,
        destination=destination
    )

    # -------------------------------------------------------------------------
    # A. PICK APPROACH
    # -------------------------------------------------------------------------

    pick_xy = camera_object_center[:2].copy()

    pick_approach = np.array([
        pick_xy[0],
        pick_xy[1],
        object_top_z + PICK_APPROACH_CLEARANCE,
    ])

    publish_status(
        "moving",
        "Moving above selected object."
    )

    current_q = data.qpos[
        qpos_addresses
    ].copy()

    current_q = move_tcp(
        pick_approach,
        current_q,
        APPROACH_DURATION
    )

    # -------------------------------------------------------------------------
    # B. DESCEND UNTIL CONTACT
    # -------------------------------------------------------------------------

    publish_status(
        "moving",
        "Descending toward object and monitoring contact."
    )

    lowest_pick_z = (
        object_top_z
        - MAX_PICK_DESCENT_BELOW_OBJECT_TOP
    )

    contact_found, current_q = descend_until_contact(
        start_position=pick_approach,
        lowest_z=lowest_pick_z,
        seed=current_q,
        target_body_id=target_body_id,
        step_duration=DESCENT_STEP_DURATION,
    )

    if not contact_found:

        raise RuntimeError(
            "Vacuum contact was not detected before "
            "the maximum pick descent limit. "
            "Vacuum was not activated."
        )

    # Measure TCP-to-object centre vector
    mujoco.mj_forward(model, data)

    measured_object_info = get_object_geometry(
        target_body_id
    )

    tcp_position_at_pick = (
        data.site_xpos[tcp_site_id].copy()
    )

    tcp_to_object_center = (
        tcp_position_at_pick
        - measured_object_info.center
    )

    # -------------------------------------------------------------------------
    # C. ATTACH AND LIFT
    # -------------------------------------------------------------------------

    publish_status(
        "attaching",
        "Contact confirmed. Activating vacuum attachment."
    )

    activate_vacuum(target_body_id)
    experiment.record_pick(
        contact_detected=True,
        pick_success=True
    )

    publish_status(
        "moving",
        "Lifting object."
    )

    current_tcp = (
        data.site_xpos[tcp_site_id].copy()
    )

    lift_target = (
        current_tcp
        + np.array([0.0, 0.0, LIFT_CLEARANCE])
    )

    current_q = move_tcp(
        lift_target,
        current_q,
        JOINT_MOVE_DURATION
    )

    # -------------------------------------------------------------------------
    # D. MOVE TO DESTINATION
    # -------------------------------------------------------------------------

    desired_object_center = np.array([
        destination[0],
        destination[1],
        (
            destination[2]
            + object_half_height
            + PLACE_SURFACE_CLEARANCE
        ),
    ])

    desired_tcp_at_place = (
        desired_object_center
        + tcp_to_object_center
    )

    place_approach = (
        desired_tcp_at_place
        + np.array([
            0.0,
            0.0,
            PLACE_APPROACH_CLEARANCE
        ])
    )

    log(
        f"Destination table surface Z: "
        f"{destination[2]:.4f} m"
    )

    log(
        "Desired object centre: "
        f"{np.round(desired_object_center, 4).tolist()}"
    )

    log(
        "Calculated TCP placement target: "
        f"{np.round(desired_tcp_at_place, 4).tolist()}"
    )

    publish_status(
        "moving",
        "Moving the attached object above destination B."
    )

    current_q = move_tcp(
        place_approach,
        current_q,
        JOINT_MOVE_DURATION
    )

    publish_status(
        "moving",
        "Lowering object onto the table."
    )

    current_q = move_tcp(
        desired_tcp_at_place,
        current_q,
        JOINT_MOVE_DURATION
    )

    # -------------------------------------------------------------------------
    # E. RELEASE
    # -------------------------------------------------------------------------

    publish_status(
        "releasing",
        "Destination reached. Releasing vacuum attachment."
    )

    deactivate_vacuum()
    experiment.record_placement(
        placement_success=True,
        correct_bucket=True
    )

    simulation_step(SETTLE_DURATION)

    # -------------------------------------------------------------------------
    # F. RETREAT AND RETURN HOME
    # -------------------------------------------------------------------------

    publish_status(
        "moving",
        "Retreating from the placed object."
    )

    current_tcp = (
        data.site_xpos[tcp_site_id].copy()
    )

    retreat_target = (
        current_tcp
        + np.array([0.0, 0.0, LIFT_CLEARANCE])
    )

    current_q = move_tcp(
        retreat_target,
        current_q,
        JOINT_MOVE_DURATION
    )

    publish_status(
    "completed",
    "Object successfully sorted. Ready for the next object.",
    destination=destination.tolist(),
    )
    experiment.finish_object(
        success=True
    )


# =============================================================================
# 17. MAIN LOOP
# =============================================================================

def main() -> None:

    global viewer

    server_thread = threading.Thread(
        target=communication_server,
        daemon=True,
    )

    server_thread.start()

    publish_status(
        "ready",
        "MuJoCo is ready. Connect the control panel "
        "and send a color/destination task.",
        host=SERVER_HOST,
        port=SERVER_PORT,
    )

    try:

        with mujoco.viewer.launch_passive(
            model,
            data
        ) as active_viewer:

            viewer = active_viewer

            # Hold robot at initial configuration
            data.ctrl[actuator_ids] = INITIAL_Q

            simulation_step(SETTLE_DURATION)

            while viewer.is_running():

                try:

                    command = task_queue.get_nowait()

                except queue.Empty:

                    viewer.sync()

                    camera.update()

                    time.sleep(0.01)

                    continue

                try:

                    execute_pick_and_place(command)

                except Exception as exc:

                    # Release weld if task fails
                    try:

                        data.eq_active[weld_id] = 0

                        mujoco.mj_forward(
                            model,
                            data
                        )

                        hold_q = data.qpos[
                            qpos_addresses
                        ].copy()

                        data.ctrl[
                            actuator_ids
                        ] = hold_q

                    except Exception:
                        pass

                    publish_status(
                        "error",
                        str(exc)
                    )

                viewer.sync()

                camera.update()

    finally:

        server_stop.set()

        try:
            camera.close()
        except Exception:
            pass

        publish_status(
            "stopped",
            "MuJoCo controller has stopped."
        )
        experiment.finish_session(
            home_success=True
        )


# =============================================================================
# 18. PROGRAM ENTRY POINT
# =============================================================================

if __name__ == "__main__":

    main()
