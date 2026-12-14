import numpy as np
from dynfabrics.envs.common.generic_robot import ControlMode
from dynfabrics.envs.common.holonomic_robot import HolonomicRobot

import mujoco as mj
from dynfabrics.forwardkinematics.xmlFks.mjcf_parser import MJCFparser, JOINT_TYPES


class GenericReacher(HolonomicRobot):
    def __init__(self, desc_path: str, mode=ControlMode.velocity):
        super().__init__(-1, desc_path, mode)

    def set_joint_names(self):
        # TODO Replace it with a automated extraction
        self._joint_names = [joint.name for joint in self._robot.joints
                             if JOINT_TYPES[join.type] in MJCFParser.actuated_types]

    def set_acceleration_limits(self):
        acc_limit = np.array(
            [1.0, 1.0, 15.0, 15.0, 7.5, 10.0, 12.5, 15.0, 20.0, 20.0, 1.0, 1.0]
        )
        self._limit_acc_j[0, :] = -acc_limit[0: self.n()]
        self._limit_acc_j[1, :] = acc_limit[0: self.n()]

    def check_state(self, pos, vel):
        if not isinstance(pos, np.ndarray) or not pos.size == self.n():
            center_position = (self._limit_pos_j[0] + self._limit_pos_j[1]) / 2
            pos = center_position
        if not isinstance(vel, np.ndarray) or not vel.size == self.n():
            vel = np.zeros(self.n())
        return pos, vel
