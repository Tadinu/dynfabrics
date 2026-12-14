import os
from enum import Enum
from abc import ABC, abstractmethod
from typing import List, Optional
import gymnasium as gym
import numpy as np
from dynfabrics.envs.sensors.sensor import Sensor
import mujoco as mj


class ControlMode(Enum):
    torque = 0
    acceleration = 1
    velocity = 2


class GenericRobot(ABC):
    """GenericRobot."""

    _castor_wheels = []

    def __init__(self, desc_path: str, n: int = 0, mode=ControlMode.velocity):
        """Constructor for generic robot.

        Parameters
        ----------

        n: int : Degrees of freedom of the robot
        desc_path: str : Full path to urdf file
        """
        if not os.path.exists(desc_path):
            # If file not in the working directory search the robotmodels package
            if "_" in desc_path:
                robot_name = desc_path.split("_")[0]
                model_name = desc_path.split(".")[0]
            else:
                robot_name = desc_path.split(".")[0]
                model_name = None
            self._robot_model: mj.MjModel = None
            self._desc_path = desc_path
        else:
            self._desc_path = desc_path
        self._sensors: List[Sensor] = []
        self._robot: mj.MjSpec = mj.MjSpec.from_file(self._desc_path)
        self._mode = ControlMode(mode)
        self.set_degrees_of_freedom(n)
        self._link_names = []
        self.set_joint_names()
        self.extract_joint_ids()
        self.read_limits()

    def robot_model(self) -> Optional[mj.MjModel]:
        return self._robot_model

    def set_degrees_of_freedom(self, n):
        if n > 0:
            self._n = n
        else:
            self._n: int = len(self._robot.actuators)

    def n(self) -> int:
        return self._n

    def ns(self) -> int:
        return self.n()

    def reset(self, pos: np.ndarray, vel: np.ndarray,
              mount_position: np.ndarray,
              mount_orientation: np.ndarray) -> None:
        """Resets the robot to an initial state.

        Parameters
        ----------
        pos: np.ndarray:
            Initial joint positions
        vel: np.ndarray:
            Initial joint velocities
        mount_position: np.ndarray:
            Mounting position
        mount_orientation: np.ndarray:
            Mounting orientation

        """
        pass

    def set_joint_names(self) -> None:
        """Sets joint indices for urdf parsing.

        Input the names of joints manually.

        """
        pass

    def read_limits(self) -> None:
        """Read and set the joint limits."""
        pass

    def set_acceleration_limits(self):
        pass

    def extract_joint_ids(self) -> None:
        """Automated extraction of joint ids

        Extract joint ids by the joint names.

        """
        if not hasattr(self, "_joint_names"):
            return
        self._joints = [i for i, joint in enumerate(self._robot.joints) if joint.name in self._joint_names]
        if hasattr(self, "_robot"):
            self._joint_ids = []
            self._castor_joints = []
            for name in self._joint_names:
                for joint in self._robot.joints:
                    joint_name = joint.name
                    link_name = joint.parent.name
                    if joint_name == name:
                        self._joint_ids.append(self._robot.joint(joint_name).id)
                    self._link_names.append(link_name)
                    if joint_name in self._castor_wheels:
                        self._castor_joints.append(self._robot.joint(joint_name).id)

    def get_observation_space(self) -> gym.spaces.Dict:
        """Get observation space."""
        return gym.spaces.Dict(
            {
                "joint_state": gym.spaces.Dict(
                    {
                        "position": gym.spaces.Box(
                            low=self._limit_pos_j[0, :],
                            high=self._limit_pos_j[1, :],
                            dtype=float,
                        ),
                        "velocity": gym.spaces.Box(
                            low=self._limit_vel_j[0, :],
                            high=self._limit_vel_j[1, :],
                            dtype=float,
                        ),
                    }
                )
            }
        )

    def check_state(self, pos: np.ndarray, vel: np.ndarray) -> tuple:
        """Filters state of the robot and returns a valid state."""

        if not isinstance(pos, np.ndarray) or not pos.size == self.n():
            pos = np.zeros(self.n())
        if not isinstance(vel, np.ndarray) or not vel.size == self.n():
            vel = np.zeros(self.n())
        return pos, vel

    def get_torque_spaces(self) -> tuple:
        """Get observation space and action space when using torque control."""
        ospace = self.get_observation_space()
        uu = self._limit_tor_j[1, :]
        ul = self._limit_tor_j[0, :]
        aspace = gym.spaces.Box(low=ul, high=uu, dtype=float)
        return (ospace, aspace)

    def get_velocity_spaces(self) -> tuple:
        """Get observation space and action space when using velocity
        control."""
        ospace = self.get_observation_space()
        uu = self._limit_vel_j[1, :]
        ul = self._limit_vel_j[0, :]
        aspace = gym.spaces.Box(low=ul, high=uu, dtype=float)
        return (ospace, aspace)

    def get_acceleration_spaces(self) -> tuple:
        """Get observation space and action space when using acceleration
        control."""
        ospace = self.get_observation_space()
        uu = self._limit_acc_j[1, :]
        ul = self._limit_acc_j[0, :]
        aspace = gym.spaces.Box(low=ul, high=uu, dtype=float)
        return (ospace, aspace)

    def disable_velocity_control(self):
        """Disables velocity control for all controlled joints.
        """
        self._friction = 0.0
        for i in range(self._n):
            act = self._robot.joint(self._joint_ids[i]).actuator
            if act.type == mj.mjtActuator.mjACTUATOR_VELOCITY:
                self._robot.delete(act)

    def apply_torque_action(self, torques) -> None:
        pass

    def apply_velocity_action(self, vels) -> None:
        pass

    def apply_acceleration_action(self, accs) -> None:
        pass

    def apply_action(self, action, dt=None) -> None:
        if self._mode == ControlMode.torque:
            self.apply_torque_action(action)
        elif self._mode == ControlMode.velocity:
            self.apply_velocity_action(action)
        elif self._mode == ControlMode.acceleration:
            self.apply_acceleration_action(action, dt)
        else:
            raise Exception(f"ControlMode {self._mode} not implemented")

    def get_spaces(self):
        if self._mode == ControlMode.torque:
            return self.get_torque_spaces()
        elif self._mode == ControlMode.velocity:
            return self.get_velocity_spaces()
        elif self._mode == ControlMode.acceleration:
            return self.get_acceleration_spaces()
        else:
            raise Exception(f"ControlMode {self._mode} not implemented")

    def update_state(self) -> None:
        """Updates the state of the robot.

        This function reads current joint position and velocities from the
        physics engine.

        """
        pass

    def sense(self, obstacles: dict, goals: dict, t: float) -> None:
        """Updates the sensing of the robot's sensors."""
        self.sensor_observation = {}
        for sensor in self._sensors:
            self.sensor_observation[sensor.name()] = sensor.sense(
                self._robot, obstacles, goals, t
            )
            # self.sensor_observation.update(sensor.sense(self._robot, obst_ids, goal_ids))

    def get_observation(self, obstacles: dict, goals: dict, t: float) -> dict:
        """Updates all observation and concatenate joint states and sensor
        observation."""
        self.update_state()
        self.sense(obstacles, goals, t)
        return {**self.state, **self.sensor_observation}

    def add_sensor(self, sensor: Sensor) -> int:
        """Adds sensor to the robot."""
        self._sensors.append(sensor)
        return sensor.get_observation_size()

    def sensors(self) -> list:
        return self._sensors
