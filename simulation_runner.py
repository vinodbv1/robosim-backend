import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import irsim
from irsim.lib.path_planners.a_star import AStarPlanner
import os
import time
import math
from config_manager import ConfigManager
from scipy import ndimage


class PIDController:
    """Simple PID controller for path following"""
    
    def __init__(self, kp_linear=1.5, ki_linear=0.0, kd_linear=0.15,
                 kp_angular=3.0, ki_angular=0.0, kd_angular=0.3):
        self.kp_linear = kp_linear
        self.ki_linear = ki_linear
        self.kd_linear = kd_linear
        
        self.kp_angular = kp_angular
        self.ki_angular = ki_angular
        self.kd_angular = kd_angular
        
        self.linear_error_sum = 0.0
        self.angular_error_sum = 0.0
        self.prev_linear_error = 0.0
        self.prev_angular_error = 0.0
        self.dt = 0.1  # Sample time
    
    def reset(self):
        """Reset PID controller state"""
        self.linear_error_sum = 0.0
        self.angular_error_sum = 0.0
        self.prev_linear_error = 0.0
        self.prev_angular_error = 0.0
    
    def control(self, current_state, target_point):
        """
        Calculate control commands using PID
        
        Args:
            current_state: Robot current state [x, y, theta]
            target_point: Target point [x, y, z]
        
        Returns:
            [linear_velocity, angular_velocity]
        """
        # Extract current position and heading
        current_x = current_state[0][0]
        current_y = current_state[1][0]
        current_theta = current_state[2][0]
        
        # Calculate errors
        dx = target_point[0][0] - current_x
        dy = target_point[1][0] - current_y
        distance_error = math.hypot(dx, dy)
        
        # Calculate desired heading
        desired_theta = math.atan2(dy, dx)
        
        # Calculate angular error (normalized)
        angular_error = desired_theta - current_theta
        while angular_error > math.pi:
            angular_error -= 2 * math.pi
        while angular_error < -math.pi:
            angular_error += 2 * math.pi
        
        # PID for linear velocity
        self.linear_error_sum += distance_error * self.dt
        linear_error_diff = (distance_error - self.prev_linear_error) / self.dt
        
        linear_velocity = (self.kp_linear * distance_error + 
                          self.ki_linear * self.linear_error_sum + 
                          self.kd_linear * linear_error_diff)
        
        # PID for angular velocity
        self.angular_error_sum += angular_error * self.dt
        angular_error_diff = (angular_error - self.prev_angular_error) / self.dt
        
        angular_velocity = (self.kp_angular * angular_error + 
                           self.ki_angular * self.angular_error_sum + 
                           self.kd_angular * angular_error_diff)
        
        # Update previous errors
        self.prev_linear_error = distance_error
        self.prev_angular_error = angular_error
        
        # Apply velocity limits
        linear_velocity = max(-3.0, min(3.0, linear_velocity))
        angular_velocity = max(-3.0, min(3.0, angular_velocity))
        
        # Reduce linear velocity when angular error is large
        if abs(angular_error) > 0.5:
            linear_velocity *= 0.3
        
        return [linear_velocity, angular_velocity]


class SimulationRunner:
    """
    Handles running the IR-SIM simulation using the ir-sim library
    Enhanced with frontier-based exploration and PID path following
    """
    
    def __init__(self, config_path, map_path):
        self.config_path = config_path
        self.map_path = map_path
        self.paused = False
        self.stopped = False
        self.env = None
        self.frame_dir = os.path.join(os.path.dirname(__file__), 'animation_buffer')
        self.config_manager = ConfigManager(config_path)
        self.rotation_count = []
        self.finished = False
        self.ref_path_list = []
        self.robot_info = []
        self.path_indices = []  # Track current path index for each robot
        self.pid_controllers = []  # PID controller for each robot
        
        # Frontier-based exploration caches for optimization
        self.frontier_cache = {}
        self.frontier_cache_step = -1
        self.grid_shape = None
        self.x_coords = None
        self.y_coords = None
        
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

    def _initialize_grid_coordinates(self, grid_df):
        """Initialize coordinate mapping for frontier detection (optimization)"""
        if self.x_coords is None or self.y_coords is None:
            self.x_coords = sorted(grid_df['x'].unique())
            self.y_coords = sorted(grid_df['y'].unique())
            self.grid_shape = (len(self.y_coords), len(self.x_coords))
            print(f"Initialized grid coordinates: {self.grid_shape}")

    def get_unmapped_grid_points(self, grid_df):
        """Get subset of grid points that are yet to be mapped by any robot."""
        return grid_df[grid_df['mapped_by_robot'].isnull()].copy()
    
    def get_mapped_grid_points(self, grid_df):
        """Get subset of grid points that are mapped by any robot."""
        return grid_df[grid_df['mapped_by_robot'].notnull()].copy()

    def get_closest_grid_point(self, grid_df, current_state):
        """Find the closest grid point to the robot's current position."""
        if grid_df.empty:
            return None
            
        robot_x, robot_y = current_state[0][0], current_state[1][0]
        distances = np.sqrt((grid_df['x'] - robot_x) ** 2 + (grid_df['y'] - robot_y) ** 2)
        closest_index = distances.idxmin()

        closest_x, closest_y = grid_df.loc[closest_index, ["x", "y"]]
        closest_point = [float(closest_x), float(closest_y), 0]

        print("Closest point found:", closest_point)
        return closest_point

    def get_farthest_grid_point_in_fov(self, grid_df, current_state):
        """Find the farthest grid point from the robot's current position."""
        if grid_df.empty:
            return None
            
        robot_x, robot_y = current_state[0][0], current_state[1][0]
        distances = np.sqrt((grid_df['x'] - robot_x) ** 2 + (grid_df['y'] - robot_y) ** 2)
        farthest_index = distances.idxmax()

        farthest_x, farthest_y = grid_df.loc[farthest_index, ["x", "y"]]
        farthest_point = [float(farthest_x), float(farthest_y), 0]

        print("Farthest point in FOV found:", farthest_point)
        return farthest_point

    def find_frontier_points(self, grid_df, current_step):
        """Find frontier points - unmapped cells adjacent to mapped cells."""
        # Check cache validity
        if (self.frontier_cache_step == current_step and 
            'frontiers' in self.frontier_cache):
            return self.frontier_cache['frontiers']
        
        # Initialize coordinate system if needed
        self._initialize_grid_coordinates(grid_df)
        
        if len(self.x_coords) < 2 or len(self.y_coords) < 2:
            return []
        
        # Create occupancy grid (0=unmapped, 1=mapped)
        occupancy = np.zeros(self.grid_shape, dtype=np.int8)
        
        # Fill occupancy grid
        for _, point in grid_df.iterrows():
            try:
                x_idx = self.x_coords.index(point['x'])
                y_idx = self.y_coords.index(point['y'])
                occupancy[y_idx, x_idx] = 1 if pd.notnull(point['mapped_by_robot']) else 0
            except ValueError:
                continue
        
        # Find frontier points using morphological operations
        mapped_mask = (occupancy == 1)
        unmapped_mask = (occupancy == 0)
        
        # Dilate mapped regions by 1 pixel
        kernel = np.ones((3, 3), dtype=np.uint8)
        dilated_mapped = ndimage.binary_dilation(mapped_mask, structure=kernel)
        
        # Frontier = unmapped cells adjacent to mapped cells
        frontier_mask = unmapped_mask & dilated_mapped
        
        # Convert back to world coordinates
        frontier_points = []
        frontier_indices = np.where(frontier_mask)
        
        for i, j in zip(frontier_indices[0], frontier_indices[1]):
            if i < len(self.y_coords) and j < len(self.x_coords):
                world_x = self.x_coords[j]
                world_y = self.y_coords[i]
                frontier_points.append((world_x, world_y))
        
        # Cache the results
        self.frontier_cache = {'frontiers': frontier_points}
        self.frontier_cache_step = current_step
        
        print(f"Found {len(frontier_points)} frontier points")
        return frontier_points

    def get_best_frontier_point(self, frontier_points, current_state, assigned_goals):
        """Select the best frontier point based on distance and availability."""
        if not frontier_points:
            return None
            
        robot_pos = np.array([current_state[0][0], current_state[1][0]])
        
        # Filter out assigned goals
        available_frontiers = []
        for fx, fy in frontier_points:
            if (fx, fy) not in assigned_goals:
                # Check if point is accessible (white pixel in map)
                if self.map_image is not None:
                    pixel_x = int(fx * 50)
                    pixel_y = int(self.map_image.size[1] - fy * 50)
                    
                    if (0 <= pixel_x < self.map_image.size[0] and 
                        0 <= pixel_y < self.map_image.size[1]):
                        if self.map_image.getpixel((pixel_x, pixel_y)) == 255:
                            available_frontiers.append((fx, fy))
                    else:
                        available_frontiers.append((fx, fy))
                else:
                    available_frontiers.append((fx, fy))
        
        if not available_frontiers:
            return None
        
        # Select closest available frontier
        frontier_array = np.array(available_frontiers)
        distances = np.linalg.norm(frontier_array - robot_pos, axis=1)
        closest_idx = np.argmax(distances)
        
        best_frontier = available_frontiers[closest_idx]
        return [float(best_frontier[0]), float(best_frontier[1]), 0]

    def mark_all_fov_points_as_mapped(self, grid_df, robot_id):
        """Mark all grid points currently in the robot's LiDAR FOV as mapped."""
        points_in_fov = self.df_filter_points_in_fov(grid_df, robot_id)
        
        if not points_in_fov.empty:
            for _, point in points_in_fov.iterrows():
                mask = (grid_df['x'] == point['x']) & (grid_df['y'] == point['y'])
                grid_df.loc[mask, 'mapped_by_robot'] = robot_id
            
            print(f"Robot {robot_id} mapped {len(points_in_fov)} FOV points")
            return len(points_in_fov)
        
        return 0

    def get_robot_assigned_goals(self, next_goal_array):
        """Get list of coordinates that are already assigned as goals to robots."""
        assigned_goals = []
        for goal in next_goal_array:
            if goal is not None:
                assigned_goals.append((goal[0], goal[1]))
        return assigned_goals

    def filter_out_assigned_goals(self, grid_df, assigned_goals):
        """Filter out grid points that are already assigned as goals to other robots."""
        if not assigned_goals:
            return grid_df
        
        mask = True
        for goal_x, goal_y in assigned_goals:
            point_mask = (grid_df['x'] == goal_x) & (grid_df['y'] == goal_y)
            mask = mask & ~point_mask
        
        return grid_df[mask].copy()
    
    def draw_grid_points(self, grid_df):
        """Draw grid points with colors based on mapping status."""
        plot_df = grid_df.copy()

        plot_df['color'] = 'whitesmoke'  # unmapped
        plot_df.loc[plot_df['mapped_by_robot'].notnull(), 'color'] = 'red'  # mapped

        self.env.draw_points(
            plot_df[['x', 'y']].values.tolist(),
            s=10,
            c=plot_df['color'].values.tolist(),
            marker='o',
            zorder=1,
            alpha=0.5
        )

    def is_point_in_lidar_fov(self, robot_id, point):
        """Check if a point is in LiDAR FOV and visible"""
        small_eps = 1e-6

        state = self.env.robot_list[robot_id].state
        x_r, y_r, theta_r = state.flatten()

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

        # visibility check
        idx = int((bearing - angle_min) / angle_inc)
        if idx < 0 or idx >= len(ranges_array):
            return False
        if ranges_array[idx] + small_eps < range_pt:
            return False

        return True
    
    def df_filter_points_in_fov(self, df, robot_id):
        """Filter points in a dataframe which are within FOV"""
        if df.empty:
            return df
            
        mask = df.apply(lambda row: self.is_point_in_lidar_fov(robot_id, (row['x'], row['y'])), axis=1)
        return df[mask].reset_index(drop=True)

    def identify_next_goal(self, grid_df, robot_id, next_goal_array, exploration_strategy="frontier_based", current_step=0):
        """Identify next goal for robot using frontier-based exploration as primary strategy."""
        current_state = self.env.robot_list[robot_id].state
        assigned_goals = self.get_robot_assigned_goals(next_goal_array)
        
        # Primary strategy: Frontier-based exploration
        if exploration_strategy == "frontier_based" or exploration_strategy == "farthest_in_fov":
            print(f"Robot {robot_id}: Using frontier-based exploration")
            
            frontier_points = self.find_frontier_points(grid_df, current_step)
            
            if frontier_points:
                next_goal = self.get_best_frontier_point(frontier_points, current_state, assigned_goals)
                if next_goal:
                    print(f"Robot {robot_id}: Frontier goal found:", next_goal)
                    return next_goal
                else:
                    print(f"Robot {robot_id}: All frontier points assigned/inaccessible, trying FOV strategy")
            else:
                print(f"Robot {robot_id}: No frontiers found, trying FOV strategy")
        
        # Fallback 1: FOV-based strategies
        unmapped_df = self.get_unmapped_grid_points(grid_df)
        in_fov_df = self.df_filter_points_in_fov(unmapped_df, robot_id)
        available_fov = self.filter_out_assigned_goals(in_fov_df, assigned_goals)
        
        if not available_fov.empty:
            if exploration_strategy == "closest_in_fov":
                print(f"Robot {robot_id}: Using closest_in_fov fallback")
                next_goal = self.get_closest_grid_point(available_fov, current_state)
            else:
                print(f"Robot {robot_id}: Using farthest_in_fov fallback")
                next_goal = self.get_farthest_grid_point_in_fov(available_fov, current_state)
                
            if next_goal:
                print(f"Robot {robot_id}: FOV goal found:", next_goal)
                return next_goal
        
        # Fallback 2: Any accessible unmapped point
        available_unmapped = self.filter_out_assigned_goals(unmapped_df, assigned_goals)
        if not available_unmapped.empty and self.map_image is not None:
            for _, point in available_unmapped.iterrows():
                pixel_x = int(point['x'] * 50)
                pixel_y = int(self.map_image.size[1] - point['y'] * 50)
                
                if (0 <= pixel_x < self.map_image.size[0] and 
                    0 <= pixel_y < self.map_image.size[1]):
                    if self.map_image.getpixel((pixel_x, pixel_y)) == 255:
                        next_goal = [float(point['x']), float(point['y']), 0]
                        print(f"Robot {robot_id}: Accessible goal found:", next_goal)
                        return next_goal
        
        # Fallback 3: Any unmapped point
        if not available_unmapped.empty:
            closest_unmapped = self.get_closest_grid_point(available_unmapped, current_state)
            if closest_unmapped:
                print(f"Robot {robot_id}: Last resort goal:", closest_unmapped)
                return closest_unmapped
        
        print(f"Robot {robot_id}: No goals found")
        return None

    def run(self, grid_df, robots_df, exploration_strategy="frontier_based"):
        """Run ir-sim simulation and yield frames"""
        if not self.env:
            yield {'status': 'error', 'message': 'Environment not initialized'}
            return
        
        current_step = 0
        max_steps = 5000
        velocities = []
        goal_threshold = 0.3  # 30 cm threshold for reaching goals
        path_threshold = 0.2  # 20 cm threshold for reaching path waypoints
        action_id_array = []
        next_goal_array = [None] * len(self.env.robot_list)
        
        # Initialize robots
        for i, robot in enumerate(self.env.robot_list):
            self.rotation_count.append(0)
            self.path_indices.append(0)
            self.pid_controllers.append(PIDController())
            velocities.append([0.0, 0.0])
            self.ref_path_list.append(None)
            self.robot_info.append(robot.info)
            
        astar = AStarPlanner(self.env.get_map(), 0.1)
        
        print("=== STARTING SIMULATION ===")
        while current_step < max_steps and not self.stopped:
            if self.paused:
                time.sleep(0.1)
                continue
            
            try:
                action_id_array = []

                # Process each robot
                for i, robot in enumerate(self.env.robot_list):
                    action_id_array.append(i)
                    current_state = self.env.robot_list[i].state

                    # Map FOV points
                    if current_step > 1:
                        points_mapped = self.mark_all_fov_points_as_mapped(grid_df, i)
                        if points_mapped > 0:
                            print(f"Step {current_step}: Robot {i} mapped {points_mapped} FOV points")

                    # Initialize goal for first step
                    if current_step <= 1 and next_goal_array[i] is None:
                        next_goal_array[i] = self.identify_next_goal(grid_df, i, next_goal_array, exploration_strategy, current_step)
                        if next_goal_array[i]:
                            robot.set_goal(next_goal_array[i])
                            print(f"Robot {i}: Initial goal set:", next_goal_array[i])
                            
                            # Create A* path
                            start_point = np.array([current_state[0][0], current_state[1][0]])
                            goal_point = np.array([next_goal_array[i][0], next_goal_array[i][1]])
                            a_path = astar.planning(start_point, goal_point, show_animation=False)
                            
                            # Convert A* path to waypoint list (reverse order)
                            c_path = []
                            for j in range(len(a_path[0])-1, -1, -1):
                                c_path.append(np.array([[a_path[0][j]], [a_path[1][j]], [0]]))
                            
                            self.ref_path_list[i] = c_path
                            self.path_indices[i] = 0
                            self.pid_controllers[i].reset()
                            
                            # Draw path
                            # path_array = [[pt[0] for pt in c_path], [pt[1] for pt in c_path], [pt[2] for pt in c_path]]
                            self.env.draw_trajectory(self.ref_path_list[i], traj_type='-k')

                    # Check if robot has reached its final goal
                    if next_goal_array[i] is not None:
                        goal_distance = math.hypot(
                            current_state[0][0] - next_goal_array[i][0], 
                            current_state[1][0] - next_goal_array[i][1]
                        )
                        
                        if goal_distance <= goal_threshold and current_step > 1:
                            print(f"Robot {i}: Final goal reached! Distance: {goal_distance:.3f}")
                            
                            # Find next goal
                            new_goal = self.identify_next_goal(grid_df, i, next_goal_array, exploration_strategy, current_step)
                            next_goal_array[i] = new_goal
                            
                            if new_goal is None:
                                print(f"Robot {i}: No more goals found, rotating to search")
                                velocities[i] = [0, 2.0]
                                self.rotation_count[i] += 1
                            else:
                                print(f"Robot {i}: New goal assigned:", new_goal)
                                robot.set_goal(new_goal)
                                self.rotation_count[i] = 0
                                
                                # Create new A* path
                                start_point = np.array([current_state[0][0], current_state[1][0]])
                                goal_point = np.array([new_goal[0], new_goal[1]])
                                a_path = astar.planning(start_point, goal_point, show_animation=False)
                                
                                # Convert A* path to waypoint list (reverse order)
                                c_path = []
                                for j in range(len(a_path[0])-1, -1, -1):
                                    c_path.append(np.array([[a_path[0][j]], [a_path[1][j]], [0]]))
                                
                                self.ref_path_list[i] = c_path
                                self.path_indices[i] = 0
                                self.pid_controllers[i].reset()
                                
                                # Draw path
                                # path_array = [[pt[0] for pt in c_path], [pt[1] for pt in c_path], [pt[2] for pt in c_path]]
                                self.env.draw_trajectory(self.ref_path_list[i], traj_type='-k')

                    # Control robot
                    if next_goal_array[i] is None:
                        # No goal - rotate to search
                        velocities[i] = [0, 2.0]
                        self.rotation_count[i] += 1
                        print(f"Robot {i}: Rotating to search (count: {self.rotation_count[i]})")
                    else:
                        # Has goal - follow A* path using PID
                        if (self.ref_path_list[i] is not None and 
                            self.path_indices[i] < len(self.ref_path_list[i])):
                            
                            # Get current target waypoint
                            current_target = self.ref_path_list[i][self.path_indices[i]]
                            
                            # Check if reached current waypoint
                            waypoint_distance = math.hypot(
                                current_state[0][0] - current_target[0],
                                current_state[1][0] - current_target[1]
                            )
                            
                            # Move to next waypoint if close enough
                            if waypoint_distance <= path_threshold:
                                self.path_indices[i] += 5
                                if self.path_indices[i] >= len(self.ref_path_list[i]):
                                    self.path_indices[i] = len(self.ref_path_list[i]) - 1
                                if self.path_indices[i] < len(self.ref_path_list[i]):
                                    current_target = self.ref_path_list[i][self.path_indices[i]]
                                    print(f"Robot {i}: Waypoint {self.path_indices[i]}/{len(self.ref_path_list[i])}")
                            
                            # Use PID to move toward current waypoint
                            if self.path_indices[i] < len(self.ref_path_list[i]):
                                velocities[i] = self.pid_controllers[i].control(current_state, current_target)
                            else:
                                # Reached end of path - move directly to final goal
                                velocities[i] = self.pid_controllers[i].control(current_state, next_goal_array[i])
                        else:
                            # No path - move directly to goal
                            velocities[i] = self.pid_controllers[i].control(current_state, next_goal_array[i])

                self.env.step(velocities, action_id=action_id_array)
                self.env.render(show_traj=True, show_trail=True)
                self.draw_grid_points(grid_df)

                # Read frame
                frame_path = os.path.join(self.frame_dir, f'simulation_config_{current_step+1:03d}.png')
                time.sleep(0.02)
                
                if os.path.exists(frame_path):
                    with open(frame_path, 'rb') as f:
                        frame_bytes = f.read()
                    yield {'frame': frame_bytes, 'status': 'running', 'step': current_step}
                else:
                    print(f"Warning: Frame not found at {frame_path}")
                
                # Check completion
                unmapped_count = len(self.get_unmapped_grid_points(grid_df))
                print(f"Step {current_step}: {unmapped_count} unmapped points remaining")
                
                if unmapped_count == 0 or self.finished:
                    print("=== EXPLORATION COMPLETED ===")
                    yield {'status': 'completed', 'reason': 'all_points_mapped'}
                    break
                
                # Check if stuck
                active_robots = sum(1 for goal in next_goal_array if goal is not None)
                if active_robots == 0 and unmapped_count > 0:
                    max_rotations = max(self.rotation_count) if self.rotation_count else 0
                    if max_rotations > 50:
                        print(f"=== EXPLORATION ENDED: {unmapped_count} points unreachable ===")
                        yield {'status': 'completed', 'reason': 'unreachable_points_remain'}
                        break

                current_step += 1
                time.sleep(0.05)
                
            except Exception as e:
                print(f"Error during simulation step: {e}")
                import traceback
                traceback.print_exc()
                yield {'status': 'error', 'message': str(e)}
                break
        
        if current_step >= max_steps:
            print("=== SIMULATION ENDED: Maximum steps reached ===")
            yield {'status': 'completed', 'reason': 'max_steps_reached'}
    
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
        pass

    def cleanup_frames(self):
        print("Cleaning up frames...")
        if os.path.exists(self.frame_dir):
            for file in os.listdir(self.frame_dir):
                if file.endswith('.png'):
                    try:
                        os.remove(os.path.join(self.frame_dir, file))
                    except:
                        pass
        print("Frame cleanup done")