import numpy as np

from dynfabrics.envs.robots.generic import GenericReacher
from dynfabrics.envs.common.urdf_env import RobotEnv


def run_mobile_reacher(n_steps=1000, render=False, goal=True, obstacles=True):
    robots = [
        GenericReacher(urdf="mobilePanda_with_gripper.urdf", mode=ControlMode.velocity),
    ]
    env: RobotEnv = RobotEnv(
        dt=0.01, robots=robots, render=render, num_sub_steps=200,
    )
    action = np.zeros(env.n())
    action[0] = 0.1
    action[5] = -0.0
    action[-1] = 3.5
    ob = env.reset()
    print(f"Initial observation : {ob}")
    history = []
    for i in range(n_steps):
        if (int(i / 100)) % 2 == 0:
            action[-1] = -0.01
            action[-2] = -0.01
        else:
            action[-1] = 0.01
            action[-2] = 0.01
        ob, *_ = env.step(action)
        history.append(ob)
    env.close()
    return history


if __name__ == "__main__":
    run_mobile_reacher(render=True)
