import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import irsim
import os
import time
import math
from io import BytesIO
from config_manager import ConfigManager


class SimulationRunner:
    """
    Handles running the IR-SIM simulation using the ir-sim library
    """
    
    def __init__(self, config_path, map_path):
        self.config_path = config_path
        self.map_path = map_path
        self.paused = False
        self.stopped = False
        self.env = None
        self.frame_dir = os.path.join(os.path.dirname(__file__), 'animation_buffer')
        self.config_manager = ConfigManager(config_path)
        
        # Create frames directory
        os.makedirs(self.frame_dir, exist_ok=True)
        
        # Clean up old frames
        for file in os.listdir(self.frame_dir):
            if file.endswith('.png'):
                os.remove(os.path.join(self.frame_dir, file))
        
        # Load map image for background overlay
        if os.path.exists(map_path):
            print(f"Loading map from {map_path}")
            self.map_image = Image.open(map_path)
            print(f"Map loaded with size: {self.map_image.size}")
        else:
            self.map_image = None
            print(f"Warning: Map not found at {map_path}")
        
        # Initialize ir-sim environment
        try:
            self.env = irsim.make(config_path, save_ani=True, display=False, full=True)
            print(f"Initialized ir-sim environment from {config_path}")
        except Exception as e:
            print(f"Error initializing ir-sim: {e}")
            raise

    # function to get dataframe subset from grid_df that are yet to be mapped by any robot
    def get_unmapped_grid_points(self, grid_df):
        """
        Get subset of grid points that are yet to be mapped by any robot.
        
        Parameters:
            grid_df (pd.DataFrame): DataFrame containing grid points with 'mapped_by_robot' column.
        
        Returns:
            pd.DataFrame: Subset of grid points not yet mapped.
        """
        unmapped_df = grid_df[grid_df['mapped_by_robot'].isnull()].copy()
        return unmapped_df
    
    # function to find grid point closest to the robot's current position using grid_df and robot position
    def get_closest_grid_point(self, grid_df, current_state):
        """
        Find the closest grid point to the robot's current position.
        
        Parameters:
            grid_df (pd.DataFrame): DataFrame containing grid points with 'x' and 'y' columns.
            robot_position (tuple): Current position of the robot as (x, y).
        
        Returns:
            tuple: Closest grid point coordinates (x, y).
        """
        robot_x, robot_y = current_state[:2]
        distances = np.sqrt((grid_df['x'] - robot_x) ** 2 + (grid_df['y'] - robot_y) ** 2)
        closest_index = distances.idxmin()

        # Get the closest point coordinates
        # closest_point = (grid_df.at[closest_index, 'x'], grid_df.at[closest_index, 'y'])
        closest_x, closest_y = grid_df.loc[closest_index, ["x", "y"]]
        closest_point = [float(closest_x), float(closest_y), 0]

        # closest_point = [grid_df.at[closest_index, 'x'], grid_df.at[closest_index, 'y']]
        print("Closest point found:", closest_point)
        return closest_point
    
    def draw_grid_points(self, grid_df):
        # Make a copy to avoid modifying the original DataFrame
        plot_df = grid_df.copy()

        # Create a color column based on conditions
        plot_df['color'] = 'whitesmoke'  # default color
        plot_df.loc[plot_df['mapped_by_robot'].notnull(), 'color'] = 'yellow'
        plot_df.loc[plot_df['visited_by_robot'].notnull(), 'color'] = 'red'  # red takes precedence

        # Draw all points with their respective colors
        self.env.draw_points(
            plot_df[['x', 'y']].values.tolist(),
            s=10,
            c=plot_df['color'].values.tolist(),
            marker='o',
            zorder=1,
            alpha=0.5
        )

    # Function to check if a point is in LiDAR FOV and visible
    def is_point_in_lidar_fov(self, robot_id, point):

        # # usage:
        # pt = (5.0, 2.0)
        # if is_point_in_lidar_fov(env, robot_id, pt):
        #     print("Point is in LiDAR FOV and visible")
        # else:
        #     print("Point is not in LiDAR FOV (or occluded)")

        small_eps = 1e-6

        # get pose
        state = self.env.robot_list[robot_id].state
        x_r, y_r, theta_r = state.flatten()

        # get lidar offset
        x_off, y_off, theta_off = self.env.get_lidar_offset(id=robot_id)

        # world → robot frame
        dx = point[0] - x_r
        dy = point[1] - y_r
        xr =  np.cos(-theta_r)*dx - np.sin(-theta_r)*dy
        yr =  np.sin(-theta_r)*dx + np.cos(-theta_r)*dy

        # robot → lidar frame
        xl = xr - x_off
        yl = yr - y_off
        x_lidar = np.cos(-theta_off)*xl - np.sin(-theta_off)*yl
        y_lidar = np.sin(-theta_off)*xl + np.cos(-theta_off)*yl

        # compute bearing & range
        range_pt = np.hypot(x_lidar, y_lidar)
        bearing = np.arctan2(y_lidar, x_lidar)

        # get scan config
        scan = self.env.get_lidar_scan(id=robot_id)
        angle_min = scan["angle_min"]
        angle_max = scan["angle_max"]
        angle_inc = scan["angle_increment"]
        range_min = scan["range_min"]
        range_max = scan["range_max"]
        ranges_array = scan["ranges"]

        # check envelope
        if not (range_min <= range_pt <= range_max):
            return False
        if not (angle_min <= bearing <= angle_max):
            return False

        # optional visibility check
        idx = int((bearing - angle_min) / angle_inc)
        if idx < 0 or idx >= len(ranges_array):
            return False
        if ranges_array[idx] + small_eps < range_pt:
            # something closer blocked the ray
            return False

        return True
    
    # Function to filter points in a dataframe which are within FOV
    def df_filter_points_in_fov(self, df, robot_id):

        mask = df.apply(lambda row: self.is_point_in_lidar_fov(robot_id, (row['x'], row['y'])), axis=1)
        return df[mask].reset_index(drop=True)
    
    def rotate_until_detection(self, df, robot_id):
        """
        Rotates the robot on its axis until points are detected in its FOV 
        or until max_rotations is reached.

        Args:
            robot: The RobotDiff object (from ir-sim)
            env: The environment object
            max_rotations (int): Maximum number of rotation steps
            w (float): Angular velocity (rad/s)
        """

        velocity = np.array([[0], [3]])  # [linear_velocity, angular_velocity]
        # self.env.robot.vel_max = np.array([[1], [3.0]])
        max_rotations = 15

        for i in range(max_rotations):

            print(f"Rotation attempt {i+1}.........&&&&&&&&&&..........&&&&&&&&&&&..........")
            # Rotate in place
            self.env.step(velocity)

            # Check for points in field of view
            unmapped_in_fov_df = self.df_filter_points_in_fov(df, robot_id)
            if unmapped_in_fov_df.empty is False:
                print(f"Detection found at rotation {i+1}%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%")
                return unmapped_in_fov_df
        else:
            print("No detection after max rotations.%%%%%%%%%%%%%%%%%%%%%%%%%")

        # return None if no points detected
        return None



    # Function to assign next goal to robot based on unmapped grid points
    def identify_next_goal(self, grid_df, robot_id):

        unmapped_df = self.get_unmapped_grid_points(grid_df)
        if unmapped_df.empty:
            print("No unmapped grid points left.")
            return None, None
            
        # Get points wihin LiDAR FOV
        unmapped_in_fov_df = self.df_filter_points_in_fov(unmapped_df, robot_id)
        if unmapped_in_fov_df.empty:
            print("No unmapped grid points in LiDAR FOV. assigning rotation to find points.>>>>>>>>>>>>>>>>>>>")
            next_goal = None
        else:  
            # Get current robot position
            current_state = self.env.robot_list[robot_id].state
            next_goal = self.get_closest_grid_point(unmapped_in_fov_df, current_state)

            print("Next goal identified:", next_goal, "current state:", current_state)
        
        return next_goal


    def run(self, grid_df, robots_df):
        """
        Run ir-sim simulation and yield frames
        
        Yields:
            dict: Frame data with matplotlib figure or status
        """
        if not self.env:
            yield {'status': 'error', 'message': 'Environment not initialized'}
            return
        
        current_step = 0
        max_steps = 3000  # Maximum simulation steps
        velocity = np.array([[0], [3]])  # [linear_velocity, angular_velocity]
        goal_threshold = 0.2  # 20 cm threshold

        next_goal_array = []
        rotation_id_array = []

        # interate through each robot of robots_df and assign next goal
        for i, robot in enumerate(self.env.robot_list):
            next_goal_array.append(self.identify_next_goal(grid_df, i))

            if next_goal_array[i] is None:
                # Append i to rotation_id_array to indicate rotation needed
                rotation_id_array.append(i)
                # robot.set_goal(None)  # Clear current goal
                print("1. No next goal assigned to robot", {i}, "rotating to find points.")
            else:
                grid_df.loc[(grid_df['x'] == next_goal_array[i][0]) & (grid_df['y'] == next_goal_array[i][1]), 'mapped_by_robot'] = 0 
                print("1. Next goal assigned to robot:",{i}, next_goal_array[i])
                robot.set_goal(next_goal_array[i])

        while current_step < max_steps and not self.stopped:
            if self.paused:
                time.sleep(0.1)
                continue
            
            try:

                # if next_goal is not None:
                #     print("Continuing to next goal:", next_goal_array)
                # else:
                #     print("No next goal assigned, ending simulation.")
                #     yield {'status': 'completed'}
                #     break

                # self.draw_grid_points(grid_df)

                # print("rotation_id_array:", rotation_id_array)
                # print("current goal of robot", self.env.robot_list[0].goal)

                # Step the ir-sim environment (this saves frame automatically)
                self.env.step(velocity, action_id=rotation_id_array)
                # self.env.step()

                self.env.render()

                rotation_id_array = []

                for i, robot in enumerate(self.env.robot_list):

                    current_state = self.env.robot_list[i].state

                    print(f"next goal for robot {i} with current state {np.array(current_state[:2]).flatten()} is {next_goal_array[i]}")

                    if next_goal_array[i] is None:
                        next_goal_array[i] = self.identify_next_goal(grid_df, i)
                        if next_goal_array[i] is None:
                            # Append i to rotation_id_array to indicate rotation needed
                            rotation_id_array.append(i)
                            # robot.set_goal(None)  # Clear current goal
                            print("2. No next goal assigned", i, "rotating to find points.")
                        else:
                            grid_df.loc[(grid_df['x'] == next_goal_array[i][0]) & (grid_df['y'] == next_goal_array[i][1]), 'mapped_by_robot'] = 0 
                            print("2. Next goal assigned to robot:", i, next_goal_array[i])
                            robot.set_goal(next_goal_array[i])
                    else:
                        # If current_state is less than or equal to goal_threshold, consider it reached and update visited status 
                        # and also change the color of that point on plot to green using env.draw_points.
                        if math.hypot(current_state[0] - next_goal_array[i][0], current_state[1] - next_goal_array[i][1]) <= goal_threshold:
                            grid_df.loc[(grid_df['x'] == next_goal_array[i][0]) & (grid_df['y'] == next_goal_array[i][1]), 'visited_by_robot'] = 0
                            print("Goal", grid_df['x'], grid_df['y'], "reached by robot:", i, "Updating visited status.")
                            next_goal_array[i] = self.identify_next_goal(grid_df, i)
                            # robot.set_goal([next_goal_array[i]])
                            if next_goal_array[i] is None:
                                # Append i to rotation_id_array to indicate rotation needed
                                rotation_id_array.append(i)
                                # robot.set_goal(None)  # Clear current goal
                                print("3. No next goal assigned", i, "rotating to find points.")
                            else:
                                grid_df.loc[(grid_df['x'] == next_goal_array[i][0]) & (grid_df['y'] == next_goal_array[i][1]), 'mapped_by_robot'] = 0 
                                print("3. Next goal assigned to robot:", i, next_goal_array[i])
                                robot.set_goal(next_goal_array[i])

                # Read the saved frame from ir-sim
                frame_path = os.path.join(self.frame_dir, f'simulation_config_{current_step+1:03d}.png')
                
                # Wait a bit for file to be written
                time.sleep(0.02)
                
                # Read the frame if it exists
                if os.path.exists(frame_path):
                    with open(frame_path, 'rb') as f:
                        frame_bytes = f.read()
                    yield {'frame': frame_bytes, 'status': 'running'}
                    print("Simuilation running")
                else:
                    print(f"Warning: Frame not found at {frame_path}")
                
                # # Check if simulation is done
                # if self.env.done():
                #     print("Simulation completed: All robots reached their goals")
                #     yield {'status': 'completed'}
                #     break
                
                # Check if grid_df shows all grid points reached by robots 
                # or marked as unreachable (visited_by_robot not None)
                if grid_df['visited_by_robot'].notnull().all():
                    print("Simulation completed: All grid points visited or marked unreachable")
                    yield {'status': 'completed'}
                    break

                current_step += 1
                time.sleep(0.05)  # Control frame rate
                
            except Exception as e:
                print(f"Error during simulation step: {e}")
                import traceback
                traceback.print_exc()
                yield {'status': 'error', 'message': str(e)}
                break
        
        if current_step >= max_steps:
            print("Simulation completed: Max steps reached")
            yield {'status': 'completed'}
    
    
    def set_paused(self, paused):
        """Pause or resume simulation"""
        self.paused = paused
        print(f"Simulation {'paused' if paused else 'resumed'}")
    
    def stop(self):
        """Stop simulation"""
        self.stopped = True
        print("Simulation stopped")
    
    def cleanup(self):
        """Clean up resources"""
        # if self.env:
        #     self.env.end()
        # plt.close('all')

    def cleanup_frames(self):
        print("Cleaning up frames............................")
        # Clean up frame files
        if os.path.exists(self.frame_dir):
            for file in os.listdir(self.frame_dir):
                if file.endswith('.png'):
                    try:
                        os.remove(os.path.join(self.frame_dir, file))
                    except:
                        pass
        print("Frame cleanup done............................")


