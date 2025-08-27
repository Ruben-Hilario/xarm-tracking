#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from moveit_msgs.msg import DisplayTrajectory
from moveit_msgs.srv import GetPositionIK
from geometry_msgs.msg import PoseStamped, Pose
from moveit_msgs.msg import MotionPlanRequest
from moveit_msgs.msg import JointConstraint, Constraints
from moveit_msgs.action import MoveGroup
from rclpy.action import ActionClient
from tf2_ros import TransformListener, Buffer
from geometry_msgs.msg import Point, Quaternion
from std_msgs.msg import String, Float32
import math
import sys

class XArmMover(Node):
    def __init__(self):
        super().__init__('xarm_move_demo')
        
        # Create subscribers for object tracking
        self.object_position_sub = self.create_subscription(
            String,
            '/object_position',
            self.object_position_callback,
            10
        )
        
        self.min_depth_sub = self.create_subscription(
            Float32,
            '/metrics/min_depth',
            self.min_depth_callback,
            10
        )
        
        # Create action client for MoveGroup
        self.move_group_client = ActionClient(self, MoveGroup, 'move_action')
        
        self.get_logger().info("Waiting for MoveGroup server...")
        self.move_group_client.wait_for_server()
        self.get_logger().info("Connected to MoveGroup server!")
        
        # Initialize tracking variables
        self.current_position = None
        self.current_depth = None
        self.target_position = (3, 3)  # Target grid position
        self.target_depth = 0.25  # Target depth in meters (20 cm)
        self.position_tolerance = 0.5  # Tolerance for position adjustment
        self.depth_tolerance = 0.02  # Tolerance for depth adjustment (2 cm)
        
    def object_position_callback(self, msg):
        """Callback for object position updates."""
        if msg.data == "No objects":
            self.get_logger().warn("No objects detected")
            return
        
        # Parse position string (format: "(x,y)")
        try:
            pos_str = msg.data.split(';')[0]  # Take first object if multiple
            pos_str = pos_str.strip('()')
            x, y = map(float, pos_str.split(','))
            self.current_position = (x, y)
            self.adjust_position()
        except Exception as e:
            self.get_logger().error(f"Error parsing position: {e}")
    
    def min_depth_callback(self, msg):
        """Callback for minimum depth updates."""
        self.current_depth = msg.data
        self.adjust_depth()
    
    def adjust_position(self):
        """Adjust robot position based on object position."""
        if self.current_position is None:
            return
            
        # Calculate position error
        pos_error_x = self.target_position[0] - self.current_position[0]
        pos_error_y = self.target_position[1] - self.current_position[1]
        
        # Only move if error is significant
        if abs(pos_error_x) > self.position_tolerance or abs(pos_error_y) > self.position_tolerance:
            # Get current joint angles
            current_joints = self.get_current_joint_angles()
            
            # Adjust joint angles based on position error
            # These adjustments will need to be tuned based on your robot's kinematics
            if abs(pos_error_x) > self.position_tolerance:
                current_joints[0] += pos_error_x * 0.1  # Adjust base rotation
            if abs(pos_error_y) > self.position_tolerance:
                current_joints[1] += pos_error_y * 0.1  # Adjust shoulder joint
                
            self.move_to_joint_angles(current_joints)
    
    def adjust_depth(self):
        """Adjust robot height based on depth."""
        if self.current_depth is None:
            return
            
        # Calculate depth error
        depth_error = self.target_depth - self.current_depth
        
        # Only move if error is significant
        if abs(depth_error) > self.depth_tolerance:
            # Get current joint angles
            current_joints = self.get_current_joint_angles()
            
            # Adjust height (joint 2) based on depth error
            current_joints[2] += depth_error * 0.1  # Adjust elbow joint
            
            self.move_to_joint_angles(current_joints)
    
    def get_current_joint_angles(self):
        """Get current joint angles from the robot."""
        # This is a placeholder - you'll need to implement this based on your robot's state
        # For now, return a default position
        return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    
    def move_to_joint_angles(self, joint_angles):
        """Mueve el brazo a una posición articular específica."""
        goal_msg = MoveGroup.Goal()
        goal_msg.request.start_state.joint_state.name = [
            'joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6'
        ]
        goal_msg.request.start_state.joint_state.position = [0.0] * 6  # Posición inicial (puede ser ignorada)
        
        # Definir la posición objetivo
        goal_msg.request.goal_constraints.append(
            self.create_joint_constraints(joint_angles)
        )
        
        goal_msg.request.group_name = "xarm6"
        goal_msg.request.num_planning_attempts = 5
        goal_msg.request.allowed_planning_time = 5.0
        
        # Configurar velocidad máxima para cada articulación (en rad/s)
        max_velocities = [0.5, 0.5, 0.5, 0.5, 0.5, 0.5]  # Velocidad máxima reducida
        goal_msg.request.max_velocity_scaling_factor = 0.3  # Factor de escala de velocidad global (30% de la velocidad máxima)
        goal_msg.request.max_acceleration_scaling_factor = 0.2  # Factor de escala de aceleración (20% de la aceleración máxima)
        
        # Añadir restricciones de velocidad para cada articulación
        for i, max_vel in enumerate(max_velocities):
            joint_constraint = JointConstraint()
            joint_constraint.joint_name = f"joint{i+1}"
            joint_constraint.max_velocity = max_vel
            goal_msg.request.path_constraints.joint_constraints.append(joint_constraint)
        
        self.get_logger().info("Enviando objetivo de movimiento...")
        future = self.move_group_client.send_goal_async(goal_msg)
        future.add_done_callback(self.goal_response_callback)
    
    def create_joint_constraints(self, joint_angles):
        """Crea una restricción articular para MoveIt."""
        constraints = Constraints()
        for i, angle in enumerate(joint_angles, 1):
            joint_constraint = JointConstraint()
            joint_constraint.joint_name = f"joint{i}"
            joint_constraint.position = angle
            joint_constraint.tolerance_above = 0.01
            joint_constraint.tolerance_below = 0.01
            joint_constraint.weight = 1.0
            constraints.joint_constraints.append(joint_constraint)
        return constraints
    
    def goal_response_callback(self, future):
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().info("Objetivo rechazado")
            return
        
        self.get_logger().info("Objetivo aceptado, ejecutando...")
        result_future = goal_handle.get_result_async()
        result_future.add_done_callback(self.result_callback)
    
    def result_callback(self, future):
        result = future.result().result
        if result.error_code.val == result.error_code.SUCCESS:
            self.get_logger().info("¡Movimiento completado con éxito!")
        else:
            self.get_logger().error(f"Error en el movimiento: {result.error_code.val}")

def main(args=None):
    rclpy.init(args=args)
    
    mover = XArmMover()
    
    # Ejemplo: Mover a una posición articular (en radianes)
    #joint_target = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]  # Posición HOME
    #mover.move_to_joint_angles(joint_target)
    
    rclpy.spin(mover)
    
    mover.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()