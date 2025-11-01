import irsim
import time
import numpy as np

env = irsim.make("test_multi_rotation.yaml")

velocity = np.array([[0], [3]])
# velocity = [np.array([[1.0], [0.0]]), np.array([[0], [3]])]

# print(type(env.robot))
print(dir(env.robot))

for _i in range(10):
    
    # env.robot.vel_max = np.array([[1], [3.0]])
    # env.step(velocity, action_id=[0, 1])
    env.step(velocity, action_id=[])
    # print(env.robot.state[2])
    env.render()
    time.sleep(0.5)
    # print("Rotating on axis----", env.robot.velocity, env.robot.get_vel_range())
    print("Robot angle:", env.robot.state, env.robot_list[0].state, env.robot_list[1].state)

for _i in range(5):
    # env.robot.set_velocity(velocity)
    # env.robot.set_wheel_velocity(v_l=-0.5, v_r=0.5)
    # env.robot.set_control(0.0, 1.0) 
    # env.robot.set_state([9,9,0])
    # env.robot.set_goal([1,1,0])
    # env.robot.static = True
    
    # env.step(velocity)
    # env.robot.set_velocity([1, 0])
    env.step()
    print(env.robot.state[2])
    env.render()
    time.sleep(0.1)
    # print("Moving to goal----", env.robot.velocity, env.robot.get_vel_range())

    if env.done():
        break

env.end()
