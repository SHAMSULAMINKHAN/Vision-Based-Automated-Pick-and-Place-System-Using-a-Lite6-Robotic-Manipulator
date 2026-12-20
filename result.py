
import os
import csv
import json
import threading
from datetime import datetime


# ============================================================
# CONFIGURATION
# ============================================================

DATA_DIRECTORY = "data"

OBJECT_CSV = os.path.join(
    DATA_DIRECTORY,
    "object_experiment_results.csv"
)

IK_CSV = os.path.join(
    DATA_DIRECTORY,
    "ik_experiment_results.csv"
)

SESSION_JSON = os.path.join(
    DATA_DIRECTORY,
    "experiment_sessions.json"
)


OBJECT_FIELDS = [
    "session_id",
    "timestamp",
    "object_color",
    "object_shape",

    "camera_x",
    "camera_y",

    "actual_x",
    "actual_y",

    "position_error",

    "destination_x",
    "destination_y",

    "contact_detected",
    "pick_success",
    "placement_success",

    "correct_bucket",
    "collision_detected",

    "ik_total_calls",
    "ik_successful_calls",
    "ik_failed_calls",
    "ik_total_iterations",
    "ik_average_iterations",

    "final_status",
    "error"
]


IK_FIELDS = [
    "session_id",
    "object_color",
    "ik_call",
    "target_x",
    "target_y",
    "target_z",
    "converged",
    "iterations",
    "final_position_error",
    "final_orientation_error",
    "error"
]


# ============================================================
# EXPERIMENT LOGGER
# ============================================================

class ExperimentLogger:

    def __init__(self):

        os.makedirs(
            DATA_DIRECTORY,
            exist_ok=True
        )

        self.lock = threading.Lock()

        self.session_id = datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )

        self.object_results = []
        self.ik_results = []

        self.current_object = None

        self.ik_call_count = 0

        self.create_csv_files()

        print(
            f"[Experiment] Session started: "
            f"{self.session_id}"
        )

    # --------------------------------------------------------
    # CREATE CSV FILES
    # --------------------------------------------------------

    def create_csv_files(self):

        files = [
            (OBJECT_CSV, OBJECT_FIELDS),
            (IK_CSV, IK_FIELDS)
        ]

        for filename, fields in files:

            if not os.path.exists(filename):

                with open(
                    filename,
                    "w",
                    newline=""
                ) as file:

                    writer = csv.DictWriter(
                        file,
                        fieldnames=fields
                    )

                    writer.writeheader()

    # --------------------------------------------------------
    # START OBJECT
    # --------------------------------------------------------

    def start_object(
        self,
        color,
        shape,
        camera_position,
        actual_position,
        destination
    ):

        self.ik_call_count = 0
        self.ik_results = []

        camera_x, camera_y = camera_position[:2]
        actual_x, actual_y = actual_position[:2]

        position_error = (
            (camera_x - actual_x) ** 2
            +
            (camera_y - actual_y) ** 2
        ) ** 0.5

        self.current_object = {

            "session_id": self.session_id,

            "timestamp": datetime.now().isoformat(),

            "object_color": color,

            "object_shape": shape,

            "camera_x": camera_x,
            "camera_y": camera_y,

            "actual_x": actual_x,
            "actual_y": actual_y,

            "position_error": position_error,

            "destination_x": destination[0],
            "destination_y": destination[1],

            "contact_detected": False,

            "pick_success": False,

            "placement_success": False,

            "correct_bucket": False,

            "collision_detected": False,

            "ik_total_calls": 0,

            "ik_successful_calls": 0,

            "ik_failed_calls": 0,

            "ik_total_iterations": 0,

            "ik_average_iterations": 0,

            "final_status": "IN_PROGRESS",

            "error": ""
        }

        print(
            f"[Experiment] Recording {color} {shape}"
        )

        print(
            f"[Experiment] Camera localization error: "
            f"{position_error:.5f} m"
        )

    # --------------------------------------------------------
    # RECORD IK RESULT
    # --------------------------------------------------------

    def record_ik(
        self,
        target_position,
        converged,
        iterations,
        final_position_error=None,
        final_orientation_error=None,
        error=""
    ):

        if self.current_object is None:
            return

        self.ik_call_count += 1

        target_position = list(target_position)

        result = {

            "session_id": self.session_id,

            "object_color": self.current_object[
                "object_color"
            ],

            "ik_call": self.ik_call_count,

            "target_x": target_position[0],

            "target_y": target_position[1],

            "target_z": target_position[2],

            "converged": bool(converged),

            "iterations": int(iterations),

            "final_position_error": (
                final_position_error
                if final_position_error is not None
                else ""
            ),

            "final_orientation_error": (
                final_orientation_error
                if final_orientation_error is not None
                else ""
            ),

            "error": str(error)
        }

        self.ik_results.append(result)

        with self.lock:

            with open(
                IK_CSV,
                "a",
                newline=""
            ) as file:

                writer = csv.DictWriter(
                    file,
                    fieldnames=IK_FIELDS
                )

                writer.writerow(result)

    # --------------------------------------------------------
    # UPDATE PICK RESULT
    # --------------------------------------------------------

    def record_pick(
        self,
        contact_detected,
        pick_success
    ):

        if self.current_object is None:
            return

        self.current_object[
            "contact_detected"
        ] = bool(contact_detected)

        self.current_object[
            "pick_success"
        ] = bool(pick_success)

    # --------------------------------------------------------
    # UPDATE PLACEMENT RESULT
    # --------------------------------------------------------

    def record_placement(
        self,
        placement_success,
        correct_bucket
    ):

        if self.current_object is None:
            return

        self.current_object[
            "placement_success"
        ] = bool(placement_success)

        self.current_object[
            "correct_bucket"
        ] = bool(correct_bucket)

    # --------------------------------------------------------
    # RECORD COLLISION
    # --------------------------------------------------------

    def record_collision(self, detected=True):

        if self.current_object is None:
            return

        if detected:
            self.current_object[
                "collision_detected"
            ] = True

    # --------------------------------------------------------
    # FINISH OBJECT
    # --------------------------------------------------------

    def finish_object(
        self,
        success,
        error=""
    ):

        if self.current_object is None:
            return

        successful_ik = sum(
            1 for result in self.ik_results
            if result["converged"]
        )

        failed_ik = (
            len(self.ik_results) - successful_ik
        )

        total_iterations = sum(
            result["iterations"]
            for result in self.ik_results
        )

        total_calls = len(self.ik_results)

        average_iterations = (
            total_iterations / total_calls
            if total_calls > 0
            else 0
        )

        self.current_object.update({

            "ik_total_calls": total_calls,

            "ik_successful_calls": successful_ik,

            "ik_failed_calls": failed_ik,

            "ik_total_iterations": total_iterations,

            "ik_average_iterations": round(
                average_iterations, 2
            ),

            "final_status": (
                "SUCCESS" if success else "FAILED"
            ),

            "error": str(error)
        })

        with self.lock:

            with open(
                OBJECT_CSV,
                "a",
                newline=""
            ) as file:

                writer = csv.DictWriter(
                    file,
                    fieldnames=OBJECT_FIELDS
                )

                writer.writerow(self.current_object)

        self.object_results.append(
            self.current_object.copy()
        )

        print(
            f"[Experiment] {self.current_object['object_color']} "
            f"finished: "
            f"{self.current_object['final_status']}"
        )

        print(
            f"[Experiment] IK calls: {total_calls}, "
            f"successful: {successful_ik}, "
            f"failed: {failed_ik}"
        )

        self.current_object = None

    # --------------------------------------------------------
    # FINISH SESSION
    # --------------------------------------------------------

    def finish_session(self, home_success=None):

        total_objects = len(self.object_results)

        successful_objects = sum(
            1 for obj in self.object_results
            if obj["final_status"] == "SUCCESS"
        )

        failed_objects = (
            total_objects - successful_objects
        )

        total_ik = sum(
            obj["ik_total_calls"]
            for obj in self.object_results
        )

        successful_ik = sum(
            obj["ik_successful_calls"]
            for obj in self.object_results
        )

        failed_ik = sum(
            obj["ik_failed_calls"]
            for obj in self.object_results
        )

        session_data = {

            "session_id": self.session_id,

            "timestamp": datetime.now().isoformat(),

            "total_objects": total_objects,

            "successful_objects": successful_objects,

            "failed_objects": failed_objects,

            "sorting_success_rate": (
                successful_objects / total_objects * 100
                if total_objects else 0
            ),

            "total_ik_calls": total_ik,

            "successful_ik_calls": successful_ik,

            "failed_ik_calls": failed_ik,

            "ik_success_rate": (
                successful_ik / total_ik * 100
                if total_ik else 0
            ),

            "home_success": home_success
        }

        # Store session summaries as JSON lines.
        with self.lock:

            with open(
                SESSION_JSON,
                "a"
            ) as file:

                file.write(
                    json.dumps(session_data) + "\n"
                )

        print("\n========== EXPERIMENT SUMMARY ==========")

        print("Session:", self.session_id)

        print("Objects:", total_objects)

        print("Successful:", successful_objects)

        print("Failed:", failed_objects)

        print(
            "Sorting success rate:",
            round(
                session_data["sorting_success_rate"],
                2
            ),
            "%"
        )

        print("Total IK calls:", total_ik)

        print("Successful IK:", successful_ik)

        print("Failed IK:", failed_ik)

        print(
            "IK success rate:",
            round(
                session_data["ik_success_rate"],
                2
            ),
            "%"
        )

        print("Home position success:", home_success)

        print("========================================")
