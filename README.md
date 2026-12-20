# Vision-Based Automated Pick-and-Place System Using Dobot Lite6 and MuJoCo

A vision-guided robotic manipulation and automated object-sorting system developed using the Dobot Lite6 robotic arm, MuJoCo physics simulation, and an overhead camera localization module.

The system identifies objects based on their visual colors, estimates their positions using an overhead camera, calculates robot movements using inverse kinematics, and performs automated pick-and-place operations using a simulated vacuum gripper.

# Project Overview

This project implements an automated robotic sorting system that integrates computer vision, robotic kinematics, physics simulation, and real-time task communication.

The Lite6 robotic manipulator identifies and sorts four differently colored objects:

🔴 Red cube
🔵 Blue sphere
🟢 Green cylinder
🟣 Purple rectangle

The robot receives sorting commands through a TCP communication interface, identifies the requested object, approaches it, detects gripper contact, activates a simulated vacuum attachment, and places the object at the specified destination.

The complete system operates inside the MuJoCo physics simulation environment.

# Features
Vision-Based Object Localization: Uses an overhead camera module to identify objects and estimate their world coordinates.
Color-Based Object Selection: Identifies movable objects according to their simulated visual colors.
Inverse Kinematics: Implements a damped least-squares numerical IK solver for TCP position and orientation control.
Vacuum-Based Grasping: Uses contact detection and MuJoCo weld equality constraints to simulate object attachment.
Automated Pick-and-Place: Executes approach, descent, grasping, lifting, transportation, placement, and retreat.
Collision Monitoring: Monitors contact information from the MuJoCo simulation.
TCP Communication: Receives task commands through a localhost TCP server using newline-delimited JSON.
Experiment Logging: Records camera localization errors, IK convergence, iteration counts, grasping results, and placement outcomes.
Performance Evaluation: Generates CSV datasets and JSON session summaries for experimental analysis.
System Architecture

The system consists of the following main components:

Overhead Camera: Detects object colors and estimates object positions.
Object Detection: Identifies the requested object using its simulated visual color.
Inverse Kinematics: Calculates the required six-joint configuration.
Lite6 Controller: Executes joint movements through MuJoCo actuators.
Vacuum Gripper: Detects contact and attaches objects using a weld constraint.
Experiment Logger: Records performance measurements and experimental outcomes.
TCP Communication Server: Receives sorting commands from an external control panel.

