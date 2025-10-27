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
                'collision_mode': 'stop'  # 'stop', 'unobstructed', 'unobstructed_obstacles'
            },
            'robot': [],
            'obstacle': []
        }
    
    # Function to take map size as input and 
    # create a dataframe of grid points on the map for every 0.5 meters
    # dataframe should also have columns to track if the grid point is 
    # visited, rescued, has survivor, mapped by which robot etc.

    def create_grid_dataframe(self, canvas_height, canvas_width, px_to_m):
        # """
        # Create a DataFrame representing a grid-based map for a robot rescue simulation.
        
        # Parameters:
        # -----------
        # map_width_m : float
        #     Width of the map in meters.
        # map_height_m : float
        #     Height of the map in meters.
        # grid_resolution : float, optional (default=0.5)
        #     Spacing between grid points in meters.
        
        # Returns:
        # --------
        # pd.DataFrame
        #     A DataFrame containing grid points with additional tracking columns:
        #     - 'x', 'y': coordinates of the grid point
        #     - 'visited': whether the grid point has been visited (default False)
        #     - 'rescued': whether a survivor has been rescued at this point (default False)
        #     - 'has_survivor': whether there is a survivor at this point (default False)
        #     - 'mapped_by': which robot mapped this point (default None)
        # """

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
        
        # Add tracking columns
        df['visited_by_robot'] = None
        df['survivor_coordinates'] = None
        df['has_survivor'] = False
        df['mapped_by_robot'] = None  # could later store robot ID or name
        print(f"Created grid dataframe {(df)} with {len(df)} points")
        return df
    
    def load_config(self):
        """Load configuration from YAML file"""
        with open(self.config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def save_config(self, config):
        """Save configuration to YAML file"""
        with open(self.config_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)
    
    def initialize_config(self, map_name, robot_count, robot_position, 
                          survivor_positions, canvas_height, canvas_width, px_to_m):
        """
        Update configuration with simulation parameters in ir-sim format
        
        Args:
            map_name: Name of the map file
            robot_count: Number of robots
            robot_position: Dict with x, y coordinates for robot start (in pixels)
            survivor_positions: List of dicts with x, y coordinates for survivors (in pixels)
        """

        map_height = canvas_height / px_to_m
        map_width = canvas_width / px_to_m

        config = self.load_config()
        
        # Update world settings with save_ani to save frames
        config['world'] = {
            'height': map_height,  # 1000 pixels = 10 meters
            'width': map_width,   # 1000 pixels = 10 meters
            'step_time': 0.2,
            'sample_time': 0.5,
            'offset': [0, 0],
            'collision_mode': 'unobstructed', #'stop',
            'obstacle_map': map_name,
            'mdownsample': 2,
            'save_ani': True  # Enable animation frame saving
        }
        
        # Create robot configurations in ir-sim format
        robots = []
        for i in range(robot_count):
            # Convert pixel coordinates to meters (invert Y since canvas Y is top-down)
            start_x = float(robot_position['x']) / px_to_m
            start_y = (canvas_height - float(robot_position['y'])) / px_to_m  # Invert Y axis
            
            # For multiple survivors, use first as goal (ir-sim supports single goal per robot)
            # To visit all survivors, we'd need path planning or behavior modification
            goal_x = float(survivor_positions[0]['x']) / px_to_m if survivor_positions else start_x
            goal_y = (canvas_height - float(survivor_positions[0]['y'])) / px_to_m if survivor_positions else start_y  # Invert Y axis
            
            robot = {
                'id': f'robot_{i+1}',
                'kinematics': {'name': 'diff'},  # differential drive
                'shape': {'name': 'circle', 'radius': 0.15},  # 15 pixels = 0.15 meters
                'state': [start_x+i*0.1, start_y+i*0.1, 0],  # [x, y, theta]
                # 'goal': [goal_x, goal_y, 0],  #[start_x+i*0.1, start_y+i*0.1, 0], # [goal_x, goal_y, 0],  # [x, y, theta]
                # 'behavior': {'name': 'rvo', 'vxmax': 2.0, 'vymax': 2.0, 'acce': 2.0, 'factor': 1.5},
                # 'vel_min': [-3, -3.0],
                # 'vel_max': [3, 3.0],
                'behavior': {'name': 'dash'}, # move toward to the goal directly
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
        
        config['robot'] = robots
        
        # Add survivors as obstacles in ir-sim format
        obstacles = []
        for i, pos in enumerate(survivor_positions):
            obstacle = {
                'shape': {'name': 'circle', 'radius': 0.1},  # 10 pixels = 0.1 meters
                'state': [float(pos['x']) / px_to_m, (canvas_height - float(pos['y'])) / px_to_m, 0]  # Invert Y axis
            }
            obstacles.append(obstacle)
        
        config['obstacle'] = obstacles
        
        # Save updated config
        self.save_config(config)
        
        print(f"Configuration initialized: {robot_count} robots, {len(survivor_positions)} survivors")
        
        return config
    
    def update_robot_config(self, robot_index, updates):
        """
        Update configuration for a specific robot
        
        Args:
            robot_index: Index of the robot to update
            updates: Dict of updates to apply
        """
        config = self.load_config()
        
        if robot_index < len(config['robot']):
            
            # apply updates [{ 'goal': [next_goal[0], next_goal[1], 0]}] to robot
            for update in updates:
                print(f"Updating robot {robot_index} with {update}")
                config['robot'][robot_index].update(update)


            # config['robot'][robot_index].update(updates)
            self.save_config(config)
    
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
