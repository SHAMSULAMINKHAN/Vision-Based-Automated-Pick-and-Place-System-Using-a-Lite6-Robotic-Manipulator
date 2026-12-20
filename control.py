import tkinter as tk
from tkinter import ttk, messagebox
import socket
import json
import threading


# ============================================================
# CONFIGURATION
# ============================================================

SERVER_HOST = "127.0.0.1"
SERVER_PORT = 5005

COLORS = [
    "red",
    "blue",
    "green",
    "purple",
]

# Bucket positions from scene.xml
BUCKETS = {
    "Bucket 1": [0.30, 0.00],
    "Bucket 2": [0.30, 0.11],
    "Bucket 3": [0.30, 0.22],
    "Bucket 4": [0.30, 0.33],
}


# ============================================================
# CONTROL PANEL
# ============================================================

class ControlPanel:

    def __init__(self, root):

        self.root = root

        self.root.title("Lite6 Robot - Control Panel")
        self.root.geometry("520x700")
        self.root.resizable(False, False)

        self.busy = False
        self.sorting_order = []

        self.create_interface()

    # ========================================================
    # INTERFACE
    # ========================================================

    def create_interface(self):

        main = ttk.Frame(self.root, padding=20)
        main.pack(fill="both", expand=True)

        # TITLE
        ttk.Label(
            main,
            text="LITE6 PICK AND PLACE",
            font=("Arial", 19, "bold")
        ).pack(pady=(0, 5))

        ttk.Label(
            main,
            text="MuJoCo Robot Control Interface",
            font=("Arial", 10)
        ).pack(pady=(0, 15))

        # ----------------------------------------------------
        # COLOR SELECTION
        # ----------------------------------------------------

        color_frame = ttk.LabelFrame(
            main,
            text="1. Select Object Color",
            padding=12
        )

        color_frame.pack(fill="x", pady=8)

        self.color_var = tk.StringVar(value="red")

        row = ttk.Frame(color_frame)
        row.pack(fill="x")

        self.color_dropdown = ttk.Combobox(
            row,
            textvariable=self.color_var,
            values=COLORS,
            state="readonly",
            font=("Arial", 10)
        )

        self.color_dropdown.pack(
            side="left",
            fill="x",
            expand=True
        )

        ttk.Button(
            row,
            text="Add Color",
            command=self.add_color
        ).pack(side="left", padx=(8, 0))

        # ----------------------------------------------------
        # SORTING ORDER
        # ----------------------------------------------------

        order_frame = ttk.LabelFrame(
            main,
            text="2. Object Sorting Order",
            padding=12
        )

        order_frame.pack(fill="x", pady=8)

        self.order_list = tk.Listbox(
            order_frame,
            height=5,
            font=("Arial", 11)
        )

        self.order_list.pack(
            side="left",
            fill="both",
            expand=True
        )

        buttons = ttk.Frame(order_frame)
        buttons.pack(side="right", padx=(10, 0))

        ttk.Button(
            buttons,
            text="Move Up",
            command=self.move_up
        ).pack(fill="x", pady=3)

        ttk.Button(
            buttons,
            text="Move Down",
            command=self.move_down
        ).pack(fill="x", pady=3)

        ttk.Button(
            buttons,
            text="Remove",
            command=self.remove_color
        ).pack(fill="x", pady=3)

        ttk.Button(
            buttons,
            text="Clear All",
            command=self.clear_order
        ).pack(fill="x", pady=3)

        # ----------------------------------------------------
        # BUCKET DESTINATIONS
        # ----------------------------------------------------

        bucket_frame = ttk.LabelFrame(
            main,
            text="3. Bucket Destinations (scene.xml)",
            padding=12
        )

        bucket_frame.pack(fill="x", pady=8)

        for bucket, position in BUCKETS.items():

            ttk.Label(
                bucket_frame,
                text=(
                    f"{bucket}: "
                    f"X = {position[0]:.2f} m, "
                    f"Y = {position[1]:.2f} m"
                ),
                font=("Arial", 10)
            ).pack(anchor="w", pady=3)

        ttk.Label(
            bucket_frame,
            text=(
                "The first selected color goes to Bucket 1, "
                "the second to Bucket 2, and so on."
            ),
            foreground="gray",
            wraplength=440,
            font=("Arial", 9)
        ).pack(anchor="w", pady=(8, 0))

        # ----------------------------------------------------
        # START PICK AND PLACE BUTTON
        # ----------------------------------------------------

        self.start_button = ttk.Button(
            main,
            text="START PICK AND PLACE",
            command=self.start_task
        )

        self.start_button.pack(
            fill="x",
            pady=(18, 10),
            ipady=12
        )

        # ----------------------------------------------------
        # ROBOT STATUS
        # ----------------------------------------------------

        status_frame = ttk.LabelFrame(
            main,
            text="4. Robot Status",
            padding=12
        )

        status_frame.pack(fill="x", pady=8)

        self.status_var = tk.StringVar(
            value="Waiting for task..."
        )

        self.status_label = ttk.Label(
            status_frame,
            textvariable=self.status_var,
            font=("Arial", 10, "bold"),
            foreground="blue",
            wraplength=440
        )

        self.status_label.pack(anchor="w")

        self.progress_var = tk.StringVar(
            value="Progress: 0 / 0"
        )

        ttk.Label(
            status_frame,
            textvariable=self.progress_var,
            font=("Arial", 9)
        ).pack(anchor="w", pady=(8, 0))

        ttk.Label(
            main,
            text="MuJoCo Lite6 Simulation",
            foreground="gray",
            font=("Arial", 8)
        ).pack(side="bottom", pady=(10, 0))

    # ========================================================
    # ADD COLOR
    # ========================================================

    def add_color(self):

        color = self.color_var.get()

        if color in self.sorting_order:

            messagebox.showwarning(
                "Duplicate Color",
                f"{color} is already selected."
            )

            return

        if len(self.sorting_order) >= len(BUCKETS):

            messagebox.showwarning(
                "Bucket Limit",
                "Only four buckets are available."
            )

            return

        self.sorting_order.append(color)

        self.refresh_order()

    # ========================================================
    # REFRESH ORDER
    # ========================================================

    def refresh_order(self):

        self.order_list.delete(0, tk.END)

        for index, color in enumerate(self.sorting_order):

            bucket = list(BUCKETS.keys())[index]

            self.order_list.insert(
                tk.END,
                f"{index + 1}. {color.upper()}  ->  {bucket}"
            )

        self.progress_var.set(
            f"Progress: 0 / {len(self.sorting_order)}"
        )

    # ========================================================
    # MOVE UP
    # ========================================================

    def move_up(self):

        selection = self.order_list.curselection()

        if not selection:
            return

        index = selection[0]

        if index == 0:
            return

        self.sorting_order[index - 1], self.sorting_order[index] = (
            self.sorting_order[index],
            self.sorting_order[index - 1]
        )

        self.refresh_order()

        self.order_list.selection_set(index - 1)

    # ========================================================
    # MOVE DOWN
    # ========================================================

    def move_down(self):

        selection = self.order_list.curselection()

        if not selection:
            return

        index = selection[0]

        if index >= len(self.sorting_order) - 1:
            return

        self.sorting_order[index + 1], self.sorting_order[index] = (
            self.sorting_order[index],
            self.sorting_order[index + 1]
        )

        self.refresh_order()

        self.order_list.selection_set(index + 1)

    # ========================================================
    # REMOVE COLOR
    # ========================================================

    def remove_color(self):

        selection = self.order_list.curselection()

        if not selection:
            return

        self.sorting_order.pop(selection[0])

        self.refresh_order()

    # ========================================================
    # CLEAR ORDER
    # ========================================================

    def clear_order(self):

        self.sorting_order.clear()

        self.refresh_order()

    # ========================================================
    # BUILD TASKS
    # ========================================================

    def build_tasks(self):

        tasks = []

        for index, color in enumerate(self.sorting_order):

            bucket_name = list(BUCKETS.keys())[index]

            task = {
                "color": color,
                "destination": BUCKETS[bucket_name]
            }

            tasks.append(task)

        return tasks

    # ========================================================
    # START PICK AND PLACE
    # ========================================================

    def start_task(self):

        if self.busy:
            return

        if not self.sorting_order:

            messagebox.showwarning(
                "No Objects Selected",
                "Please add at least one object color."
            )

            return

        tasks = self.build_tasks()

        summary = "\n".join(
            f"{task['color'].upper()} -> "
            f"Bucket {index + 1} "
            f"{task['destination']}"
            for index, task in enumerate(tasks)
        )

        confirm = messagebox.askyesno(
            "Confirm Pick and Place",
            "The robot will execute the following sequence:\n\n"
            + summary
            + "\n\nStart robot movement?"
        )

        if not confirm:
            return

        self.busy = True

        self.start_button.config(state="disabled")

        self.set_status(
            "Connecting to MuJoCo...",
            "orange"
        )

        threading.Thread(
            target=self.send_tasks,
            args=(tasks,),
            daemon=True
        ).start()

    # ========================================================
    # SEND TASKS TO NEW.PY
    # ========================================================

    def send_tasks(self, tasks):

        try:

            with socket.socket(
                socket.AF_INET,
                socket.SOCK_STREAM
            ) as client:

                client.settimeout(10.0)

                client.connect(
                    (SERVER_HOST, SERVER_PORT)
                )

                # Send each task and wait for its acknowledgement.
                for index, task in enumerate(tasks):

                    message = json.dumps(task) + "\n"

                    client.sendall(
                        message.encode("utf-8")
                    )

                    response = b""

                    while b"\n" not in response:

                        chunk = client.recv(4096)

                        if not chunk:
                            raise ConnectionError(
                                "MuJoCo connection closed."
                            )

                        response += chunk

                    line, response = response.split(b"\n", 1)

                    ack = json.loads(
                        line.decode("utf-8")
                    )

                    if not ack.get("accepted", False):

                        raise RuntimeError(
                            ack.get(
                                "message",
                                "Task rejected by MuJoCo."
                            )
                        )

                    self.root.after(
                        0,
                        self.update_progress,
                        index + 1,
                        len(tasks)
                    )

                    self.root.after(
                        0,
                        self.set_status,
                        f"Task {index + 1} accepted: "
                        f"{task['color']} -> Bucket {index + 1}",
                        "green"
                    )

                self.root.after(
                    0,
                    self.set_status,
                    "All tasks sent. Robot execution may still be in progress.",
                    "green"
                )

        except Exception as error:

            self.root.after(
                0,
                self.set_status,
                f"Communication error: {error}",
                "red"
            )

        finally:

            self.root.after(
                0,
                self.finish_task
            )

    # ========================================================
    # PROGRESS
    # ========================================================

    def update_progress(self, current, total):

        self.progress_var.set(
            f"Tasks accepted: {current} / {total}"
        )

    # ========================================================
    # STATUS
    # ========================================================

    def set_status(self, message, color):

        self.status_var.set(message)

        self.status_label.config(
            foreground=color
        )

    # ========================================================
    # FINISH
    # ========================================================

    def finish_task(self):

        self.busy = False

        self.start_button.config(
            state="normal"
        )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    root = tk.Tk()

    app = ControlPanel(root)

    root.mainloop()
