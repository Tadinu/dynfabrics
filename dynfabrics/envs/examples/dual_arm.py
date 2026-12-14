import numpy as np

from dynfabrics.envs.robots.generic import GenericReacher
from dynfabrics.envs.common.urdf_env import RobotEnv


def run_dual_arm(n_steps=5000, render=False, goal=True, obstacles=True):
    robots = [
        GenericReacher(urdf="dualArm.urdf", mode=ControlMode.velocity),
    ]
    env: RobotEnv = RobotEnv(
        dt=0.01, robots=robots, render=render
    )
    action = np.array([0.3, 0.0, 0.0, 0.0, 0.0])
    ob = env.reset()
    print(f"Initial observation : {ob}")
    history = []
    for _ in range(n_steps):
        ob, *_ = env.step(action)
        history.append(ob)
    env.close()
    return history


if __name__ == "__main__":
    run_dual_arm(render=True)
