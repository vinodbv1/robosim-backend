#!/usr/bin/env python3
"""
Advanced IR-SIM Mouse Navigation with Multiple Features

This example demonstrates advanced usage of IR-SIM's built-in capabilities:
1. Multiple robots with different behaviors
2. Dynamic obstacle manipulation
3. Real-time environment information display
4. Advanced mouse controls and waypoint system
5. LiDAR visualization and collision detection

Features:
- Left click: Set navigation target for selected robot
- Right click: Add/remove dynamic obstacles
- Keyboard 'r': Reset all robots
- Keyboard 'n': Switch between robots
- Keyboard 'q': Quit simulation
"""

import irsim
import numpy as np
import time
from collections import deque

class AdvancedMouseNavigation:
    def __init__(self, config_file='advanced_nav_config.yaml'):
        """Initialize the advanced navigation system"""
        self.env = irsim.make(config_file)
        self.running = True
        
        # Mouse control state
        self.last_left_click = None
        self.last_right_click = None
        self.last_click_time = 0
        self.click_threshold = 0.3
        
        # Robot selection
        self.selected_robot_id = 0
        self.max_robot_id = len(self.env.robot_list) - 1
        
        # Waypoint system
        self.waypoints = {i: deque() for i in range(len(self.env.robot_list))}
        
        # Dynamic obstacles
        self.dynamic_obstacles = []
        
        # Status tracking
        self.start_time = time.time()
        self.step_count = 0
        
        print("=== Advanced IR-SIM Mouse Navigation ===")
        self.print_instructions()
        
    def print_instructions(self):
        """Print usage instructions"""
        instructions = [
            "Advanced Controls:",
            "• Left Click: Set navigation target for selected robot",
            "• Right Click: Add/remove dynamic obstacles",
            "• 'r' key: Reset all robots to start positions",
            "• 'n' key: Switch between robots (if multiple)",
            "• 'q' key: Quit simulation",
            "• 'i' key: Print environment information",
            "• 's' key: Print robot sensor data",
            "",
            f"Environment: {len(self.env.robot_list)} robots, {self.env.obstacle_number} obstacles",
            f"Selected robot: {self.selected_robot_id} (highlighted in green)",
        ]
        for instruction in instructions:
            print(instruction)
    
    def handle_mouse_input(self):
        """Handle mouse input for navigation and obstacle manipulation"""
        current_time = time.time()
        
        # Handle left mouse click - set robot target
        if self.env.mouse_left_pos is not None:
            pos = self.env.mouse_left_pos
            
            if (self.last_left_click is None or 
                np.linalg.norm(np.array(pos) - np.array(self.last_left_click)) > 0.2 or
                current_time - self.last_click_time > self.click_threshold):
                
                self.set_robot_target(pos[0], pos[1])
                self.last_left_click = pos
                self.last_click_time = current_time
        
        # Handle right mouse click - manage dynamic obstacles
        if self.env.mouse_right_pos is not None:
            pos = self.env.mouse_right_pos
            
            if (self.last_right_click is None or 
                np.linalg.norm(np.array(pos) - np.array(self.last_right_click)) > 0.5 or
                current_time - self.last_click_time > self.click_threshold):
                
                self.toggle_dynamic_obstacle(pos[0], pos[1])
                self.last_right_click = pos
                self.last_click_time = current_time
    
    def set_robot_target(self, x, y):

        # print("hello", self.closest_robot_to_target([x, y]))

        # self.selected_robot_id = self.closest_robot_to_target([x, y])
        """Set target for the selected robot"""
        if (0 <= x <= self.env._world.width and 0 <= y <= self.env._world.height):
            if self.selected_robot_id < len(self.env.robot_list):
                robot = self.closest_robot_to_target([x, y]) #self.env.robot_list[self.selected_robot_id]
                new_goal = np.array([[x], [y], [0]])
                robot.set_goal(new_goal)
                
                print(f"Robot {self.selected_robot_id} target set: ({x:.2f}, {y:.2f})")
                
                # Add to waypoint system
                self.waypoints[self.selected_robot_id].append([x, y, 0])
                if len(self.waypoints[self.selected_robot_id]) > 5:  # Keep last 5 waypoints
                    self.waypoints[self.selected_robot_id].popleft()
    
    def toggle_dynamic_obstacle(self, x, y):
        """Add or remove dynamic obstacles"""
        if not (0 <= x <= self.env._world.width and 0 <= y <= self.env._world.height):
            return
            
        # Check if there's already an obstacle nearby
        nearby_obs = None
        for obs_id in self.dynamic_obstacles:
            try:
                obs = next(obj for obj in self.env.obstacle_list if obj.id == obs_id)
                obs_pos = obs.state.flatten()[:2]
                if np.linalg.norm([x, y] - obs_pos) < 1.0:
                    nearby_obs = obs_id
                    break
            except:
                continue
        
        if nearby_obs is not None:
            # Remove nearby obstacle
            self.env.delete_object(nearby_obs)
            self.dynamic_obstacles.remove(nearby_obs)
            print(f"Removed dynamic obstacle at ({x:.2f}, {y:.2f})")
        else:
            # Add new obstacle
            try:
                new_obs = self.env.create_obstacle(
                    shape={'name': 'circle', 'radius': 0.5},
                    state=[x, y, 0],
                    color='purple'
                )
                self.env.add_object(new_obs)
                self.dynamic_obstacles.append(new_obs.id)
                print(f"Added dynamic obstacle at ({x:.2f}, {y:.2f})")
            except Exception as e:
                print(f"Failed to create obstacle: {e}")
    
    def handle_keyboard_input(self):
        """Simulate keyboard input handling (would need actual keyboard integration)"""
        # This is a placeholder - in a real implementation, you'd integrate with
        # IR-SIM's keyboard control system or use external keyboard handling
        pass
    
    def switch_robot(self):
        """Switch to the next robot"""
        if len(self.env.robot_list) > 1:
            self.selected_robot_id = (self.selected_robot_id + 1) % len(self.env.robot_list)
            print(f"Switched to robot {self.selected_robot_id}")
    
    def reset_all_robots(self):
        """Reset all robots to their starting positions"""
        for i, robot in enumerate(self.env.robot_list):
            # Reset to initial state (you might need to store initial states)
            initial_state = np.array([[2 + i * 2], [2], [0]])  # Spread robots apart
            robot.set_state(initial_state, init=True)
            robot.set_goal(initial_state)
            self.waypoints[i].clear()
        print("All robots reset to starting positions")
    
    def print_environment_info(self):
        """Print comprehensive environment information"""
        print("\n=== Environment Information ===")
        print(f"Simulation time: {self.env.time:.2f}s")
        print(f"Step count: {self.step_count}")
        print(f"Environment status: {self.env.status}")
        print(f"World dimensions: {self.env._world.width} x {self.env._world.height}")
        
        # Robot information
        for i, robot in enumerate(self.env.robot_list):
            pos = robot.state.flatten()
            goal = robot.goal.flatten()
            dist_to_goal = np.linalg.norm(pos[:2] - goal[:2])
            status = "SELECTED" if i == self.selected_robot_id else "active"
            print(f"Robot {i} ({status}): Pos=({pos[0]:.2f},{pos[1]:.2f}), "
                  f"Goal=({goal[0]:.2f},{goal[1]:.2f}), Dist={dist_to_goal:.2f}")
        
        print(f"Static obstacles: {self.env.obstacle_number - len(self.dynamic_obstacles)}")
        print(f"Dynamic obstacles: {len(self.dynamic_obstacles)}")
        print()
    
    def print_sensor_data(self):
        """Print sensor data for the selected robot"""
        if self.selected_robot_id < len(self.env.robot_list):
            robot = self.env.robot_list[self.selected_robot_id]
            
            try:
                # Get LiDAR data if available
                lidar_data = self.env.get_lidar_scan(self.selected_robot_id)
                if lidar_data:
                    ranges = lidar_data.get('ranges', [])
                    if ranges:
                        min_range = min(ranges)
                        max_range = max(ranges)
                        avg_range = sum(ranges) / len(ranges)
                        print(f"\nRobot {self.selected_robot_id} LiDAR: "
                              f"Min={min_range:.2f}, Max={max_range:.2f}, Avg={avg_range:.2f}")
                        
                        # Count nearby obstacles
                        close_readings = sum(1 for r in ranges if r < 1.0)
                        print(f"Close obstacle readings (<1m): {close_readings}/{len(ranges)}")
            except Exception as e:
                print(f"Could not get sensor data: {e}")

    #function to identify the robot closest to target
    def closest_robot_to_target(self, target):
        """Find the robot closest to a given target position"""
        closest_robot = None
        min_distance = float('inf')
        
        for robot in self.env.robot_list:
            pos = robot.state.flatten()[:2]
            distance = np.linalg.norm(np.array(pos) - np.array(target))
            if distance < min_distance:
                min_distance = distance
                closest_robot = robot
        
        return closest_robot

    
    def run_simulation(self):
        """Main simulation loop"""
        max_steps = 20000
        info_interval = 500  # Print info every 500 steps
        
        try:
            while self.running and self.step_count < max_steps:
                # Handle input
                self.handle_mouse_input()
                
                # Update simulation
                self.env.step()
                
                # Render periodically
                if self.step_count % 3 == 0:
                    self.env.render(interval=0.01)
                
                # Print periodic information
                if self.step_count % info_interval == 0 and self.step_count > 0:
                    self.print_environment_info()
                
                # # Check completion
                # if self.env.done(mode="all"):
                #     print("All robots completed their navigation!")
                #     break
                
                self.step_count += 1
                
        except KeyboardInterrupt:
            print("\nSimulation stopped by user")
        finally:
            total_time = time.time() - self.start_time
            print(f"\nSimulation Summary:")
            print(f"Total steps: {self.step_count}")
            print(f"Total time: {total_time:.2f}s")
            print(f"Steps per second: {self.step_count/total_time:.1f}")
            self.env.end()


def main():
    """Main function"""
    print("Creating Advanced Multi-Robot Mouse Navigation Demo...")

    
    # Run simulation
    demo = AdvancedMouseNavigation('advanced_nav_config.yaml')
    demo.run_simulation()

if __name__ == "__main__":
    main()
