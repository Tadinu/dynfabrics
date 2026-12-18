from copy import deepcopy
import os
import shutil
import logging
import gymnasium as gym
import numpy as np
from typing_extensions import List

import mujoco as mj
from dynfabrics.forwardkinematics.xmlFks.generic_xml_fk import GenericXMLFk
from dynfabrics.mpscenes.goals.goal_composition import GoalComposition
from dynfabrics.mpscenes.goals.sub_goal import SubGoalType
from dynfabrics.mpscenes.obstacles.box_obstacle import BoxObstacle
from dynfabrics.mpscenes.obstacles.sphere_obstacle import SphereObstacle
from dynfabrics.planner.parameterized_planner import ParameterizedFabricPlanner
from dynfabrics.envs.sensors.full_sensor import FullSensor
from dynfabrics.envs.generic_mujoco.generic_mujoco_env import GenericMujocoEnv
from dynfabrics.envs.common.generic_robot import GenericRobot, ControlMode

from dynfabrics.planner.non_holonomic_parameterized_planner import NonHolonomicParameterizedFabricPlanner
from dynfabrics.envs.robots.generic.generic_diff_drive_robot import GenericDiffDriveRobot

logging.basicConfig(level=logging.INFO)
"""
Fabrics example for the boxer robot.
"""

xml_file = "./boxer/xml/boxer.xml"


def initalize_environment(render: bool = True):
    """
    Initializes the simulation environment.

    Adds an obstacle and goal visualizaion to the environment and
    steps the simulation once.
    
    Params
    ----------
    render
        Boolean toggle to set rendering on (True) or off (False).
    """
    robots = [
        GenericDiffDriveRobot(
            desc_path=xml_file,
            mode=ControlMode.velocity,
            actuated_wheels=["wheel_right_joint", "wheel_left_joint"],
            castor_wheels=["rotacastor_right_joint", "rotacastor_left_joint"],
            wheel_radius=0.08,
            wheel_distance=0.494,
            spawn_rotation=0.0,
            facing_direction='-y',
        ),
    ]

    full_sensor = FullSensor(
        goal_mask=["position", "weight"],
        obstacle_mask=['position', 'size'],
        variance=0.0,
        physics_engine_name="mujoco"
    )

    # OBSTACLES
    static_obst_dict = {
        "type": "sphere",
        "geometry": {"position": [-0.3, -4.0, 0.0], "radius": 1.0},
    }
    obst1 = SphereObstacle(name="staticObst1", content_dict=static_obst_dict)
    obstacles = [obst1]  # Add additional obstacles here.

    # GOALS
    goal_dict = {
        "subgoal0": {
            "weight": 1.0,
            "is_primary_goal": True,
            "indices": [0, 1],
            "parent_link": 'world',
            "child_link": 'chassis_link',
            "desired_pose": [0.0, -6.0, 0.0, 1, 0, 0, 0],
            "epsilon": 0.1,
            "type": SubGoalType.CARTESIAN
        }
    }
    goal = GoalComposition(name="goal", content_dict=goal_dict)
    env = GenericMujocoEnv(robots=robots, obstacles=obstacles, goals=goal.sub_goals()[0:1],
                           sensors=[full_sensor],
                           render=render)
    pos0 = np.zeros(env.scene_model.nq)
    vel0 = np.zeros(env.scene_model.nv)
    vel0[0] = 1.0
    env.reset(pos=pos0, vel=vel0)
    return env, goal


def set_planner(goal: GoalComposition, dt: float):
    """
    Initializes the fabric planner for the point robot.

    This function defines the forward kinematics for collision avoidance,
    and goal reaching. These components are fed into the fabrics planner.

    In the top section of this function, an example for optional reconfiguration
    can be found. Commented by default.

    Params
    ----------
    goal: StaticSubGoal
        The goal to the motion planning problem.
    """
    degrees_of_freedom = 3
    # Optional reconfiguration of the planner with collision_geometry/finsler, remove for defaults.
    collision_geometry = "-2.0 / (x ** 2) * xdot ** 2"
    collision_finsler = "1.0/(x**2) * (1 - ca.heaviside(xdot))* xdot**2"
    forward_kinematics = GenericXMLFk(
        xml_file,
        root_link="world",
        end_links=["chassis_link"],
        base_type="diffdrive",
    )
    planner = NonHolonomicParameterizedFabricPlanner(
        degrees_of_freedom,
        forward_kinematics,
        collision_geometry=collision_geometry,
        collision_finsler=collision_finsler,
        l_offset="0.1/ca.norm_2(xdot)",
    )
    collision_links = ["chassis_link"]
    self_collision_links = {}
    # The planner hides all the logic behind the function set_components.
    planner.set_components(
        collision_links=collision_links,
        goal=goal,
        number_obstacles_sphere=1,
    )
    planner.concretize(time_step=dt)
    return planner


def run_boxer_example(n_steps=10000, render=True):
    """
    Set the gym environment, the planner and run point robot example.
    
    Params
    ----------
    n_steps
        Total number of simulation steps.
    render
        Boolean toggle to set rendering on (True) or off (False).
    """
    (env, goal) = initalize_environment(render)
    planner = set_planner(goal, env.dt)
    observation, *_ = env.step(np.zeros(2))
    # env.reconfigure_camera(3.000001907348633, -90.00001525878906, -94.20011138916016, (0.15715950727462769, -2.938774585723877, -0.02000000700354576))

    robot_base = env.scene_data.body('chassis_link')
    for _ in range(n_steps):
        robot = observation['robot_0']
        full_sensor = robot['FullSensor']
        goals = full_sensor['goals']
        goal_pos = lambda i: goals[i]['position']

        from scipy.spatial.transform import Rotation
        euler = Rotation.from_matrix(robot_base.xmat.reshape(3, 3)).as_euler("xyz", degrees=False)
        robot_x, robot_y = robot_base.xpos[0], robot_base.xpos[1]
        robot_theta = euler[2]

        robot_vel = np.zeros(6, dtype=np.float64)
        mj.mj_objectVelocity(env.scene_model, env.scene_data, mj.mjtObj.mjOBJ_BODY,
                             robot_base.id, robot_vel, flg_local=0)
        robot_thetadot = robot_vel[2]
        robot_xdot, robot_ydot = robot_vel[3], robot_vel[4]
        arguments = dict(
            q=[robot_x, robot_y, robot_theta],
            qdot=[robot_xdot, robot_ydot, robot_thetadot],
            qudot=[robot_ydot, robot_thetadot],
            x_ref_goal_0_leaf=goal_pos(0)[:2],
            xdot_ref_goal_0_leaf=np.zeros(2),
            xddot_ref_goal_0_leaf=np.zeros(2),
            weight_goal_0=robot['FullSensor']['goals'][0]['weight'],
            m_rot=0.2,
            m_base_x=1.5,
            m_base_y=1.5,
            m_arm=1.0,
            x_obst_0=robot['FullSensor']['obstacles'][0]['position'],
            radius_obst_0=robot['FullSensor']['obstacles'][0]['size'],
            radius_body_chassis_link=0.5,
        )
        action = planner.compute_action(**arguments)
        print(action)
        observation, *_, = env.step(action)
    env.close()
    return {}


if __name__ == "__main__":
    res = run_boxer_example(n_steps=10000, render=True)
