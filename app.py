from flask import Flask, request, jsonify, send_file, Response
from flask_cors import CORS
import os
import json
import time
import base64
import traceback
from io import BytesIO
from config_manager import ConfigManager
from simulation_runner import SimulationRunner
# from enhanced_simulation_runner import EnhancedSimulationRunner

app = Flask(__name__)
CORS(app)

MAPS_DIR = os.path.join(os.path.dirname(__file__), 'maps')
CONFIG_FILE = os.path.join(os.path.dirname(__file__), 'config', 'simulation_config.yaml')
print("Config file path:", CONFIG_FILE)
print("Maps directory path:", MAPS_DIR)

config_manager = ConfigManager(CONFIG_FILE)
simulation_runner = None

@app.route('/')
def hello_world():
    return 'Hello, World!'

@app.route('/api/get-map', methods=['GET'])
def get_map():
    """Retrieve a map image by name"""
    map_name = request.args.get('map_name')
    if not map_name:
        return jsonify({'error': 'Map name required'}), 400
    
    map_path = os.path.join(MAPS_DIR, map_name)
    if not os.path.exists(map_path):
        return jsonify({'error': f'Map not found: {map_name}'}), 404
    
    return send_file(map_path, mimetype='image/png')

@app.route('/api/start-simulation', methods=['POST'])
def start_simulation():
    """Start robot simulation with provided parameters"""
    global simulation_runner
    
    data = request.json
    map_name = data.get('map_name')
    robot_count = data.get('robot_count')
    robot_coordinate = data.get('robot_position')
    survivors_coordinates = data.get('survivors', [])

    # Convert pixel coordinates to meters (assuming 1000x1000 pixel map = 10x10 meters)
    px_to_m = 100  # 1000 pixels = 1 meter
    canvas_height = 1000
    canvas_width = 1000
    
    print(f"Starting simulation: {map_name}, {robot_count} robots, {len(survivors_coordinates)} survivors")
    
    map_height = canvas_height / px_to_m
    map_width = canvas_width / px_to_m

    survivor_states = config_manager.generate_survivor_states(canvas_height, px_to_m, survivors_coordinates)
    robot_states = config_manager.generate_robot_states(canvas_height, px_to_m, robot_count, robot_coordinate)

    robots_df = config_manager.create_robots_dataframe(robot_count, robot_states)

    # Initialize configuration
    config_manager.initialize_yaml_config(
        map_name=map_name,
        robot_count=robot_count,
        robot_states=robot_states,
        survivor_states=survivor_states,
        map_height=map_height,
        map_width=map_width
    )

    # Initialize grid_df
    grid_df = config_manager.create_grid_dataframe(canvas_height, canvas_width, px_to_m)
    
    # Initialize simulation runner
    map_path = os.path.join(MAPS_DIR, map_name)

    print("Initializing Simulation Runner...", map_path)
    simulation_runner = SimulationRunner(CONFIG_FILE, map_path)
    simulation_runner.cleanup_frames()
    
    def generate_frames():
        """Generator for Server-Sent Events stream"""
        try:
            for frame_data in simulation_runner.run(grid_df, robots_df, exploration_strategy="farthest_in_fov"):
                print("Frame status........", frame_data['status'])
                
                if frame_data['status'] == 'completed':
                    # Create a completion frame if there's frame data, otherwise send status only
                    if 'frame' in frame_data and frame_data['frame']:
                        image_base64 = base64.b64encode(frame_data['frame']).decode()
                        yield f"data: {json.dumps({'frame': image_base64, 'status': 'completed'})}\n\n"
                    else:
                        yield f"data: {json.dumps({'status': 'completed', 'message': 'Simulation completed successfully'})}\n\n"
                    break
                    
                elif frame_data['status'] == 'error':
                    error_message = frame_data.get('message', 'Unknown simulation error')
                    print(f"Simulation error: {error_message}")
                    yield f"data: {json.dumps({'error': error_message, 'status': 'error'})}\n\n"
                    break
                    
                elif frame_data['status'] == 'running':
                    # Normal frame data
                    if 'frame' in frame_data and frame_data['frame']:
                        try:
                            image_base64 = base64.b64encode(frame_data['frame']).decode()
                            response_data = {'frame': image_base64, 'status': 'running'}
                            
                            # Include step information if available
                            if 'step' in frame_data:
                                response_data['step'] = frame_data['step']
                                
                            yield f"data: {json.dumps(response_data)}\n\n"
                            
                        except Exception as frame_error:
                            print(f"Error processing frame: {frame_error}")
                            yield f"data: {json.dumps({'error': f'Frame processing error: {str(frame_error)}'})}\n\n"
                            break
                    else:
                        print("Warning: No frame data in running status")
                        
                time.sleep(0.05)  # Control frame rate (~20 FPS)
                
        except Exception as e:
            print(f"Error in simulation: {e}")
            print("Full traceback:")
            traceback.print_exc()
            yield f"data: {json.dumps({'error': f'Simulation error: {str(e)}'})}\n\n"
        
        finally:
            print("Simulation stream ended")
            # Optional: cleanup can be done here if needed
            # if simulation_runner:
            #     simulation_runner.cleanup()
    
    return Response(generate_frames(), 
                   mimetype='text/event-stream',
                   headers={
                       'Cache-Control': 'no-cache',
                       'Connection': 'keep-alive',
                       'Access-Control-Allow-Origin': '*'
                   })

@app.route('/api/pause-simulation', methods=['POST'])
def pause_simulation():
    """Pause or resume the current simulation"""
    global simulation_runner
    data = request.json
    paused = data.get('paused', True)
    
    if simulation_runner:
        simulation_runner.set_paused(paused)
        return jsonify({'status': 'paused' if paused else 'resumed'})
    
    return jsonify({'error': 'No active simulation'}), 400

@app.route('/api/stop-simulation', methods=['POST'])
def stop_simulation():
    """Stop the current simulation"""
    global simulation_runner
    
    if simulation_runner:
        simulation_runner.stop()
        simulation_runner.cleanup()
        # simulation_runner.cleanup_frames()
        simulation_runner = None
        return jsonify({'status': 'stopped'})
    
    return jsonify({'error': 'No active simulation'}), 400

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({'status': 'healthy', 'service': 'robot-simulation-backend'})

if __name__ == '__main__':
    # Ensure directories exist
    os.makedirs(MAPS_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(CONFIG_FILE), exist_ok=True)
    
    print("=" * 50)
    print("Robot Simulation Backend Starting...")
    print(f"Maps directory: {MAPS_DIR}")
    print(f"Config file: {CONFIG_FILE}")
    print("Server running on http://localhost:5000")
    print("=" * 50)
    
    # app.run(debug=True, port=5000, threaded=True)
    app.run(debug=True, threaded=True)