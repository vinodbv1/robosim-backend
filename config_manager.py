import yaml
import os
import pandas as pd
import numpy as np

class ConfigManager:
    """Manages YAML configuration for robot simulation"""  

    def __init__(self, config_path):
        self.config_path = config_path
        self.ensure_config_exists()
    
    def ensure_config_exists(self):
        """Create default config if it doesn't exist"""
        if not os.path.exists(self.config_path):
            os.makedirs(os.path.dirname(self.config_path), exist_ok=True)
            default_config = self._create_default_config()
            self.save_config(default_config)
            print(f"Created default config at {self.config_path}")
    
    def _create_default_config(self):
        """Create default configuration structure for ir-sim"""
        return {
            'world': {
                'height': 10,  # 1000 pixels = 10 meters
                'width': 10,   # 1000 pixels = 10 meters
                'step_time': 0.1,  # 10Hz calculate each step
                'sample_time': 0.1,  # 10Hz for render and data extraction
                'offset': [0, 0],  # offset of the world on x and y
                'collision_mode': 'unobstructed'  # 'stop', 'unobstructed', 'unobstructed_obstacles'
            },
            'robot': [],
            'obstacle': []
        }
    
    def create_grid_dataframe(self, canvas_height, canvas_width, px_to_m):
        """
        Create a DataFrame representing a grid-based map for a robot rescue simulation.
        Now only tracks 'mapped_by_robot' - removes 'visited_by_robot' concept.
        
        Parameters:
        -----------
        canvas_height : int
            Height of the canvas in pixels.
        canvas_width : int
            Width of the canvas in pixels.
        px_to_m : float
            Conversion factor from pixels to meters.
        
        Returns:
        --------
        pd.DataFrame
            A DataFrame containing grid points with tracking columns:
            - 'x', 'y': coordinates of the grid point
            - 'has_survivor': whether there is a survivor at this point (default False)
            - 'mapped_by_robot': which robot mapped this point (default None)
            - 'points_in_fov': whether the point is in LiDAR FOV (default True)
        """
        # convert canvas size in pixels to meters in int for grid creation
        map_height_m = int(canvas_height / px_to_m)
        map_width_m = int(canvas_width / px_to_m)
        grid_resolution = 0.5  # meters
        
        # Generate evenly spaced coordinates
        x_coords = np.arange(grid_resolution, map_width_m, grid_resolution)
        y_coords = np.arange(grid_resolution, map_height_m, grid_resolution)
        
        # Create all possible grid points
        grid_points = [(x, y) for x in x_coords for y in y_coords]
        
        # Create the DataFrame
        df = pd.DataFrame(grid_points, columns=['x', 'y'])
        
        # Add tracking columns - REMOVED visited_by_robot and visiting_order
        df['survivor_coordinates'] = None
        df['has_survivor'] = False
        df['mapped_by_robot'] = None  # Only track mapping, not visiting
        df['points_in_fov'] = True  # whether the point is in LiDAR FOV
        
        print(f"Created grid dataframe with {len(df)} points (removed visited_by_robot concept)")
        return df
    
    def load_config(self):
        """Load configuration from YAML file"""
        with open(self.config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def save_config(self, yaml_config):
        """Save configuration to YAML file"""
        with open(self.config_path, 'w') as f:
            yaml.dump(yaml_config, f, default_flow_style=False, sort_keys=False)

    def generate_survivor_states(self, canvas_height, px_to_m, survivors_coordinates):
        """
        Generate survivor states from pixel positions.
        
        Args:
            survivor_positions: List of dicts with x, y coordinates in pixels
            px_to_m: Conversion factor from pixels to meters
        """
        survivor_states = []
        for pos in survivors_coordinates:
            x_m = float(pos['x']) / px_to_m
            y_m = (canvas_height - float(pos['y'])) / px_to_m  # Invert Y axis
            state = [x_m, y_m, 0]  # Assuming orientation is 0
            survivor_states.append(state)
        return survivor_states
    
    def generate_robot_states(self, canvas_height, px_to_m, robot_count, robot_coordinate):
        """
        Generate robot states from pixel positions.
        
        Args:
            robot_positions: List of dicts with x, y coordinates in pixels
            px_to_m: Conversion factor from pixels to meters
        """
        robot_states = []
        for i in range(robot_count):
            start_x = float(robot_coordinate['x']) / px_to_m + i*0.2  # Slight offset for multiple robots
            start_y = (canvas_height - float(robot_coordinate['y'])) / px_to_m + i*0.2 # Invert Y axis and offset
            state = [start_x, start_y, 0]  # Assuming orientation is 0
            robot_states.append(state)
        return robot_states
    
    def create_robots_dataframe(self, no_of_robots, robot_states):
        """Create a DataFrame representing the robots in the simulation."""
        # Create robots dataframe with its ID and states
        robot_ids = [f'robot_{i}' for i in range(no_of_robots)]
        df = pd.DataFrame({'robot_id': robot_ids, 'initial_state': robot_states})

        # Add additional columns for robot attributes
        df['current_state'] = None
        df['next_goal'] = None
        df['goals_reached'] = None
        df['survivors_rescued'] = 0
        
        return df
    
    def initialize_yaml_config(self, map_name, robot_count, robot_states, 
                          survivor_states, map_height, map_width):
        """
        Update configuration with simulation parameters in ir-sim format
        
        Args:
            map_name: Name of the map file
            robot_count: Number of robots
            robot_position: Dict with x, y coordinates for robot start (in pixels)
            survivor_positions: List of dicts with x, y coordinates for survivors (in pixels)
        """
        yaml_config = self.load_config()
        
        # Update world settings with save_ani to save frames
        yaml_config['world'] = {
            'height': map_height,  # 1000 pixels = 10 meters
            'width': map_width,   # 1000 pixels = 10 meters
            'step_time': 0.2,
            'sample_time': 0.5,
            'offset': [0, 0],
            'collision_mode': 'unobstructed',  # Changed from 'unobstructed' to 'stop'
            'obstacle_map': map_name,
            'zorder': 0,
            'mdownsample': 2,
            'save_ani': True  # Enable animation frame saving
        }
        
        # Create robot configurations in ir-sim format
        robots = []
        for i in range(robot_count):          
            robot = {
                'id': f'robot_{i+1}',
                'kinematics': {'name': 'diff'},  # differential drive
                'shape': {'name': 'circle', 'radius': 0.10},  # 10 pixels = 0.10 meters
                'state': robot_states[i],  # [x, y, theta]
                'vel_max': [5.0, 15.0],
                'arrive_mode': 'position',
                'goal_threshold': 0.15,  # 15 pixels = 0.15 meters
                'color': self._get_robot_color(i),
                'plot': {'show_goal': True, 'show_trajectory': True, 
                         'show_arrow': True, 'arrow_length': 0.4},
                'sensors': []
            }
            robots.append(robot)

            sensors = [{'name': 'lidar2d', 'range_min': 0.1, 'range_max': 5.0,
                            'angle_range': 2.28, 'number': 180, 'noise': False, 'alpha': 0.2},
                            {'name': 'camera_rgb', 'range_min': 0.1, 'range_max': 3.0, 'angle_range': 1.28},
                            {'name': 'camera_thermal', 'range_min': 0.1, 'range_max': 2.0, 'angle_range': 6.28}]
            robot['sensors'].extend(sensors)
        
        yaml_config['robot'] = robots
        
        # Add survivors as obstacles in ir-sim format
        obstacles = []
        for i, survivor_state in enumerate(survivor_states):
            obstacle = {
                'shape': {'name': 'human', 'random_shape': True,  'avg_radius_range': [0.2, 0.2], 'irregularity_range': [0, 0.4], 'spikeyness_range': [0, 0.4], 'num_vertices_range': [3, 6]}, 
                'state': [float(survivor_state[0]), survivor_state[1], 0],  # Invert Y axis
                'color': '#ff00ff',  # magenta for survivor
            }
            obstacles.append(obstacle)
        
        yaml_config['obstacle'] = obstacles
        
        # Save updated config
        self.save_config(yaml_config)
        
        print(f"Configuration initialized: {robot_count} robots, {len(survivor_states)} survivors")
        
        return yaml_config
    
    def _get_robot_color(self, index):
        """Get color for robot based on index"""
        colors = [
            '#00d9ff',  # cyan
            '#00ff88',  # green
            '#ff6b00',  # orange
            '#ff00ff',  # magenta
            '#ffff00',  # yellow
            '#00ffff',  # cyan
            '#ff0088',  # pink
            '#88ff00',  # lime
            '#0088ff',  # blue
            '#ff8800'   # orange
        ]
        return colors[index % len(colors)]
    
    def add_robot_attribute(self, robot_index, attribute_name, attribute_value):
        """
        Add or update a custom attribute for a specific robot
        
        Args:
            robot_index: Index of the robot
            attribute_name: Name of the attribute
            attribute_value: Value of the attribute
        """
        config = self.load_config()
        
        if robot_index < len(config['robot']):
            config['robot'][robot_index][attribute_name] = attribute_value
            self.save_config(config)
    
    def add_obstacle_attribute(self, obstacle_index, attribute_name, attribute_value):
        """
        Add or update a custom attribute for a specific obstacle
        
        Args:
            obstacle_index: Index of the obstacle
            attribute_name: Name of the attribute
            attribute_value: Value of the attribute
        """
        config = self.load_config()
        
        if obstacle_index < len(config['obstacle']):
            config['obstacle'][obstacle_index][attribute_name] = attribute_value
            self.save_config(config)