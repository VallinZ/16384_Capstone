from xarm7_lib import Robot
from libcapstone import LightsaberDetector
import time
import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.spatial.transform import Rotation, Slerp
import matplotlib.pyplot as plt

np.set_printoptions(precision=2, suppress=True)

link_length = [0, 0, 0, 52.5, 77.5, 0, 76]
link_twist = [0, -np.pi/2, np.pi/2, np.pi/2, np.pi/2, np.pi/2, -np.pi/2]
link_offset = [267, 0, 293, 0, 342.5, 0, 269]
lower_limits = np.array([-2*np.pi, -2.059, -2*np.pi, -0.1919, -2*np.pi, -1.6929, -2*np.pi])
upper_limits = np.array([2*np.pi,  2.0944,  2*np.pi,  3.9270,  2*np.pi,  3.1415,  2*np.pi])
COLOR = "red"

BOTTOM_RIGHT_MM = None
JOINT7_SWEEP_DURATION_S = 10.0
JOINT7_SWEEP_CYCLES = 1
JOINT7_SWEEP_RATE_HZ = 15
JOINT7_YAW_LIMIT_DEG = 30.0

def transX(x):
    return np.array([[1, 0, 0, x],
                     [0, 1, 0, 0],
                     [0, 0, 1, 0],
                     [0, 0, 0, 1]])

def transZ(z):
    return np.array([[1, 0, 0, 0],
                     [0, 1, 0, 0],
                     [0, 0, 1, z],
                     [0, 0, 0, 1]])

def rotX(theta):
    return np.array([[1, 0, 0, 0],
                     [0, np.cos(theta), -np.sin(theta), 0],
                     [0, np.sin(theta), np.cos(theta), 0],
                     [0, 0, 0, 1]])

def rotZ(theta):
    return np.array([[np.cos(theta), -np.sin(theta), 0, 0],
                     [np.sin(theta), np.cos(theta), 0, 0],
                     [0, 0, 1, 0],
                     [0, 0, 0, 1]])

def forward_kinematics(joint_angles):
    # in mm
    dof = 7
    frames = np.zeros((4, 4, dof + 1))
    current_transform = np.eye(4)
    frames[:, :, 0] = current_transform
    for i in range(7):
        Hi = rotX(link_twist[i]) @ transX(link_length[i]) @ rotZ(joint_angles[i]) @ transZ(link_offset[i])
        current_transform =  current_transform @ Hi
        frames[:, :, i + 1] = current_transform
    return frames

def current_pose(thetas):
    EE_transform = forward_kinematics(thetas)[:, :, -1]
    current_pos = EE_transform[:3, 3]
    R = EE_transform[:3, :3]
    current_rotvec = Rotation.from_matrix(R).as_rotvec()
    current_pose = np.concatenate([current_pos, current_rotvec])
    return current_pose

def ee(thetas):
    EE_transform = forward_kinematics(thetas)[:, :, -1]
    return EE_transform

def jacobians(thetas):
    """
    Compute the Jacobians for each frame.

    Parameters:
    thetas (np.ndarray): Joint angles, shape (dof,)

    Returns:
    np.ndarray: Jacobians, shape (4, dof, dof+1)
    """
    dof = 7
    thetas = np.asarray(thetas)
    if thetas.shape != (dof,):
        raise ValueError(f'Invalid thetas: Expected shape ({dof},), got {thetas.shape}.')

    jacobians = np.zeros((6, dof, dof + 1))
    epsilon = 0.001
    frames = forward_kinematics(thetas)

    for j in range(dof):
        thetas_q = thetas.copy()
        thetas_q[j] += epsilon
        frames_q = forward_kinematics(thetas_q)
        for i in range(dof + 1):
            dx = (frames_q[0, 3, i] - frames[0, 3, i]) / epsilon
            dy = (frames_q[1, 3, i] - frames[1, 3, i]) / epsilon
            dz = (frames_q[2, 3, i] - frames[2, 3, i]) / epsilon
            jacobians[0, j, i] = dx
            jacobians[1, j, i] = dy
            jacobians[2, j, i] = dz
            R = frames[:3, :3, i]
            Rq = frames_q[:3, :3, i]
            
            R_rel = Rq @ R.T
            
            rotvec = Rotation.from_matrix(R_rel).as_rotvec()
            omega = rotvec / epsilon
            
            jacobians[3, j, i] = omega[0]
            jacobians[4, j, i] = omega[1]
            jacobians[5, j, i] = omega[2]
    return jacobians

def inverse_kinematics(initial_thetas, goal_position_or_pose):
    """
    Returns the joint angles which achieve either a 3D position goal [x, y, z]
    or a 6D pose goal [x, y, z, wx, wy, wz] using a spatial Jacobian.

    Parameters:
    initial_thetas (np.ndarray): Initial joint angles, shape (dof,)
    goal_position_or_pose (np.ndarray): Goal vector, shape (3,) or shape (6,)

    Returns:
    np.ndarray: Joint angles that achieve the goal.
    """
    dof = 7 
    initial_thetas = np.asarray(initial_thetas)
    goal = np.asarray(goal_position_or_pose)
    
    if initial_thetas.shape != (dof,):
        raise ValueError(f'Invalid initial_thetas: Expected shape ({dof},), got {initial_thetas.shape}.')

    if goal.shape[0] not in [3, 6]:
        raise ValueError(f'Invalid goal shape: Expected length 3 or 6, got {goal.shape}.')

    thetas = initial_thetas.copy()
    step_size = 0.1       
    stopping_condition = 1e-4 
    max_iter = 5000
    
    for num_iter in range(max_iter):
        EE_transform = ee(thetas)
        current_pos = EE_transform[:3, 3]
        J = jacobians(thetas)[:, :, -1]  
        current_pos = EE_transform[:3, 3]
        R_curr = EE_transform[:3, :3]
        pos_error = current_pos - goal[:3]
        R_goal = Rotation.from_rotvec(goal[3:]).as_matrix()
        orientation_error = -Rotation.from_matrix(R_goal @ R_curr.T).as_rotvec()
        d = np.concatenate([pos_error, orientation_error])
        if np.linalg.norm(d) < stopping_condition:
            print("end early")
            return thetas
        J_plus = np.linalg.pinv(J)
        cost_gradient = J_plus @ d
        thetas = thetas - step_size * cost_gradient
        thetas = np.clip(thetas, lower_limits, upper_limits)

    return thetas

def print_xyz_rotation(thetas, label=""):
    R = ee(thetas)[:3, :3]
    rx, ry, rz = Rotation.from_matrix(R).as_euler('xyz', degrees=False)
    print(f"{label} rotation about x, y, z (rad): [{rx:.3f}, {ry:.3f}, {rz:.3f}]")
    # print(f"{label} rotation about x, y, z (deg): [{np.degrees(rx):.1f}, {np.degrees(ry):.1f}, {np.degrees(rz):.1f}]")

def get_position(T):
    return T[:3, -1]

def output_robot_curr_status(robot):
    print("Joint Values:")
    print(robot.joint_values)
    EE_transform = ee(robot.joint_values)
    print("End Effector FK:")
    print(EE_transform)
    print("Robot current pose:")
    curr_pose = current_pose(robot.joint_values)
    print(curr_pose)
    print_xyz_rotation(robot.joint_values)
    print()

def new_pose(robot, i, offset):
    # i :
    #   0 = translation along x axis
    #   1 = translation along y axis
    #   2 = translation along z axis
    #   3 = rotate about x axis
    #   4 = rotate about y axis
    #   5 = rotate about z axis
    # offset = distance to translation or theta to rotate
    #   provide distance in mm
    curr = current_pose(robot.joint_values)
    if i > 2:
        R_curr = ee(robot.joint_values)[:3, :3]
        axis = np.zeros(3)
        axis[i - 3] = 1
        R_goal = Rotation.from_rotvec(axis * offset) * Rotation.from_matrix(R_curr)
        return np.concatenate([curr[:3], R_goal.as_rotvec()])
    curr[i] += offset
    return curr

# given position and rotation matrix
def new_pose_v2(pos, rot):
    # 1000 mm = 1 m
    rotvec = Rotation.from_matrix(rot).as_rotvec()
    return np.concatenate([pos, rotvec])

def closer_end(robot, ends):
    robot_pos = ee(robot.joint_values)[:3, -1]
    distance0 = np.linalg.norm(robot_pos - ends[0])
    distance1 = np.linalg.norm(robot_pos - ends[1])
    if distance0 < distance1:
        return ends[0]
    else:
        return ends[1]

def new_tip_pos(pos, i, offset):
    # i :
    #   0 = translation along x axis
    #   1 = translation along y axis
    #   2 = translation along z axis
    # offset = distance to translation or theta to rotate
    #   provide distance in mm
    new_pos = pos.copy()
    new_pos[i] += offset
    return new_pos

def ordered_ends(robot, ends):
    # return [handle end, tip end]
    robot_pos = ee(robot.joint_values)[:3, -1]
    distance0 = np.linalg.norm(robot_pos - ends[0])
    distance1 = np.linalg.norm(robot_pos - ends[1])
    if distance0 < distance1:
        return [ends[0], ends[1]]
    else:
        return [ends[1], ends[0]]

def tip_T(robot):
    ee_T = ee(robot.joint_values)
    y_ee = ee_T[:3, 1]
    T_list = []
    for _ in range(10):
        ends = det.query("red") # Change to whatever color lightstick
        if ends is None or np.shape(ends) != (2, 3):
            continue
        ends = np.asarray(ends) * 1000
        ends = ordered_ends(robot, ends)
        tip_end = ends[1]
        handle_end = ends[0]
        z = tip_end - handle_end
        z /= np.linalg.norm(z)
        y = y_ee - np.dot(y_ee, z) * z
        y /= np.linalg.norm(y)
        x = np.cross(y,z)
        tipT = np.eye(4)
        tipT[:3, :3] = np.column_stack((x, y, z))
        tipT[:3, 3] = tip_end
        T = np.linalg.inv(ee_T) @ tipT
        T_list.append(T)
    T_stack = np.asarray(T_list)
    avg_T = np.eye(4)
    avg_T[:3, :3] = Rotation.from_matrix(T_stack[:, :3, :3]).mean().as_matrix()
    avg_T[:3, 3] = T_stack[:, :3, 3].mean(axis=0)
    return avg_T

# Convert to a gripper pose: T_base→ee = T_base→tip_desired · inverse(T_ee→tip).
def tip_to_ee(desired_tip_T, ee_tip_T):
    base_ee_T = desired_tip_T @ np.linalg.inv(ee_tip_T)
    return base_ee_T

# T_base→tip_current = T_base→ee(current joints) · T_ee→tip
def curr_tip_T(robot, ee_tip_T):
    ee_T = ee(robot.joint_values)
    current_tip_T = ee_T @ ee_tip_T
    return current_tip_T

def curr_tip_pos(robot, ee_tip_T):
    current_tip_T = curr_tip_T(robot, ee_tip_T)
    current_tip_pos = get_position(current_tip_T)
    return current_tip_pos

def fit_plane(points):
    P = np.asarray(points)                 # (N, 3)
    c = P.mean(axis=0)                     # centroid
    P_centered = P - c
    _, S, Vt = np.linalg.svd(P_centered, full_matrices=False)
    n = Vt[-1]                             # direction of least variance (unit length)
    d = np.dot(n, c)                       # plane: n . x = d
    return n, d, c, S

def geometric_jacobian_to_frame(thetas, frame_index):
    thetas = np.asarray(thetas, dtype=float)
    if thetas.shape != (7,):
        raise ValueError(f"Expected 7 joint angles, got shape {thetas.shape}.")
    if not 0 <= frame_index <= 7:
        raise ValueError(f"Invalid frame index: {frame_index}.")

    joint_origins = np.zeros((frame_index, 3))
    joint_axes = np.zeros((frame_index, 3))
    transform = np.eye(4)
    for joint in range(frame_index):
        before_joint_rotation = transform @ rotX(link_twist[joint]) @ transX(link_length[joint])
        joint_origins[joint] = before_joint_rotation[:3, 3]
        joint_axes[joint] = before_joint_rotation[:3, 2]
        transform = (
            before_joint_rotation
            @ rotZ(thetas[joint])
            @ transZ(link_offset[joint])
        )

    target_position = forward_kinematics(thetas)[:3, 3, frame_index]
    J = np.zeros((6, 7))
    for joint in range(frame_index):
        J[:3, joint] = np.cross(
            joint_axes[joint], target_position - joint_origins[joint]
        )
        J[3:, joint] = joint_axes[joint]
    return J

def rotation_with_z_axis(z_axis):
    z = np.asarray(z_axis, dtype=float).copy()
    z_norm = np.linalg.norm(z)
    if z_norm < 1e-9:
        raise ValueError("Saber direction must be non-zero.")
    z /= z_norm

    reference = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(reference, z)) > 0.95:
        reference = np.array([0.0, 1.0, 0.0])
    y = reference - np.dot(reference, z) * z
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    return np.column_stack((x, y, z))

def detected_saber_ends_mm(robot, color):
    ends = det.query(color)
    if ends is None or np.shape(ends) != (2, 3):
        raise RuntimeError(f"No valid {color} saber detection; motion cancelled.")
    handle, tip = ordered_ends(robot, np.asarray(ends, dtype=float) * 1000)
    length = np.linalg.norm(tip - handle)
    if length < 1e-6:
        raise RuntimeError("Detected saber endpoints are coincident; motion cancelled.")
    return np.asarray(handle), np.asarray(tip), length

def move_tip_to_pose(robot, ee_tip_T, desired_tip_T, label):
    base_ee_T = tip_to_ee(desired_tip_T, ee_tip_T)
    goal_pose = new_pose_v2(base_ee_T[:3, 3], base_ee_T[:3, :3])
    joint_targets = inverse_kinematics(robot.joint_values, goal_pose)
    predicted_T = ee(joint_targets)
    position_error = np.linalg.norm(predicted_T[:3, 3] - base_ee_T[:3, 3])
    orientation_error = np.linalg.norm(
        Rotation.from_matrix(base_ee_T[:3, :3] @ predicted_T[:3, :3].T).as_rotvec()
    )
    if position_error > 10 or orientation_error > np.deg2rad(5):
        raise RuntimeError(
            f"{label} target did not converge (position error {position_error:.1f} mm, "
            f"orientation error {np.rad2deg(orientation_error):.1f} deg); no motion commanded."
        )

    print(f"{label} tip target (base frame, mm): {desired_tip_T[:3, 3]}")
    print(f"{label} proposed joints (rad): {joint_targets}")
    if input(f"Type MOVE to execute {label}, or anything else to stop: ") != "MOVE":
        raise RuntimeError(f"Stopped before executing {label}.")
    robot.set_joint_targets(joint_targets)
    output_robot_curr_status(robot)

def inverse_kinematics_to_frame(initial_thetas, goal_T, frame_index):
    thetas = np.asarray(initial_thetas, dtype=float).copy()
    goal_T = np.asarray(goal_T, dtype=float)
    if goal_T.shape != (4, 4):
        raise ValueError(f"Invalid frame target shape: expected (4, 4), got {goal_T.shape}.")
    if not 0 <= frame_index <= 7:
        raise ValueError(f"Invalid frame index: {frame_index}.")

    for _ in range(5000):
        current_T = forward_kinematics(thetas)[:, :, frame_index]
        position_error = goal_T[:3, 3] - current_T[:3, 3]
        orientation_error = Rotation.from_matrix(
            goal_T[:3, :3] @ current_T[:3, :3].T
        ).as_rotvec()
        if np.linalg.norm(position_error) < 0.1 and np.linalg.norm(orientation_error) < 1e-3:
            return thetas
        error = np.concatenate((position_error, orientation_error))
        J = geometric_jacobian_to_frame(thetas, frame_index)
        thetas += 0.1 * (np.linalg.pinv(J) @ error)
        thetas = np.clip(thetas, lower_limits, upper_limits)

    current_T = forward_kinematics(thetas)[:, :, frame_index]
    position_error = np.linalg.norm(goal_T[:3, 3] - current_T[:3, 3])
    orientation_error = np.linalg.norm(
        Rotation.from_matrix(goal_T[:3, :3] @ current_T[:3, :3].T).as_rotvec()
    )
    if position_error > 3 or orientation_error > np.deg2rad(1):
        raise RuntimeError(
            f"Joint-7 mount target is unreachable (position error {position_error:.1f} mm, "
            f"orientation error {np.rad2deg(orientation_error):.1f} deg)."
        )
    return thetas

def run_joint7_yaw_sweep(robot, duration_s, cycles, rate_hz):
    if duration_s <= 0 or cycles <= 0 or rate_hz <= 0:
        raise ValueError("Joint-7 sweep duration, cycles, and rate must be positive.")

    current_joints = np.asarray(robot.joint_values, dtype=float)
    mount_T = forward_kinematics(current_joints)[:, :, 6]
    align_to_z, _ = Rotation.align_vectors(
        [[0.0, 0.0, 1.0]], [mount_T[:3, 2]]
    )
    zero_yaw_R = (align_to_z * Rotation.from_matrix(mount_T[:3, :3])).as_matrix()
    zero_yaw_T = mount_T.copy()
    zero_yaw_T[:3, :3] = zero_yaw_R

    print("Joint-7 mount position held during sweep (base frame, mm):", mount_T[:3, 3])
    print(
        f"Joint 7 will sweep between configured limits "
        f"{lower_limits[6]:.3f} and {upper_limits[6]:.3f} rad; "
        f"its axis will yaw +/-{JOINT7_YAW_LIMIT_DEG:.1f} deg in the base XZ plane."
    )
    if input("Type SWEEP to align the joint-7 axis and start the timed sweep: ") != "SWEEP":
        raise RuntimeError("Stopped before the joint-7 sweep.")

    aligned_joints = inverse_kinematics_to_frame(robot.joint_values, zero_yaw_T, 6)
    robot.set_joint_targets(aligned_joints)

    low, high = lower_limits[6], upper_limits[6]
    current_fraction = np.clip((aligned_joints[6] - low) / (high - low), 0.0, 1.0)
    phase = current_fraction if current_fraction <= 0.5 else 2.0 - current_fraction
    step_count = max(2, int(np.ceil(duration_s * rate_hz)) + 1)
    interval = duration_s / (step_count - 1)
    start_time = time.perf_counter()

    for step in range(step_count):
        elapsed = step * interval
        cycle_phase = (phase + 2.0 * cycles * elapsed / duration_s) % 2.0
        fraction = cycle_phase if cycle_phase <= 1.0 else 2.0 - cycle_phase
        q7 = low + fraction * (high - low)
        yaw_deg = JOINT7_YAW_LIMIT_DEG * np.sin(2 * np.pi * cycles * elapsed / duration_s)
        yaw_R = Rotation.from_euler("y", yaw_deg, degrees=True).as_matrix() @ zero_yaw_R
        target_mount_T = zero_yaw_T.copy()
        target_mount_T[:3, :3] = yaw_R

        joint_targets = inverse_kinematics_to_frame(robot.joint_values, target_mount_T, 6)
        joint_targets[6] = q7
        robot.set_joint_targets(joint_targets)
        remaining = start_time + (step + 1) * interval - time.perf_counter()
        if remaining > 0:
            time.sleep(remaining)

    output_robot_curr_status(robot)

def run_saber_motion_sequence():
    if BOTTOM_RIGHT_MM is None:
        raise RuntimeError(
            "Set BOTTOM_RIGHT_MM to the bottom-right square corner [x, y, z] in base-frame mm first."
        )
    bottom_right = np.asarray(BOTTOM_RIGHT_MM, dtype=float)
    if bottom_right.shape != (3,) or not np.all(np.isfinite(bottom_right)):
        raise ValueError("BOTTOM_RIGHT_MM must contain three finite base-frame millimetre values.")

    initial_grab()
    handle, top_right, saber_length = detected_saber_ends_mm(robot, COLOR)
    side_vector = top_right - bottom_right
    geometry_tolerance = max(10.0, 0.05 * saber_length)
    if (
        side_vector[1] <= 0
        or abs(side_vector[0]) > geometry_tolerance
        or abs(side_vector[2]) > geometry_tolerance
        or abs(np.linalg.norm(side_vector) - saber_length) > geometry_tolerance
    ):
        raise RuntimeError(
            "The detected top-right point and BOTTOM_RIGHT_MM must form the +Y edge "
            "of length equal to the held saber, within the configured tolerance."
        )

    side = side_vector[1]
    print("Detected saber handle (mm):", handle)
    print("Runtime top-right corner / saber tip (mm):", top_right)
    print("Configured bottom-right corner (mm):", bottom_right)
    print("Inferred square side length (mm):", side)

    ee_tip_T = tip_T(robot, COLOR)
    desired_tip_T = np.eye(4)
    desired_tip_T[:3, 3] = top_right

    desired_tip_T[:3, :3] = rotation_with_z_axis([0.0, 1.0, 0.0])
    move_tip_to_pose(robot, ee_tip_T, desired_tip_T, "vertical (+Y)")

    desired_tip_T[:3, :3] = rotation_with_z_axis([1.0, 0.0, 0.0])
    move_tip_to_pose(robot, ee_tip_T, desired_tip_T, "horizontal (+X)")

    desired_tip_T[:3, :3] = rotation_with_z_axis(side_vector)
    move_tip_to_pose(robot, ee_tip_T, desired_tip_T, "base at bottom-right corner")

    run_joint7_yaw_sweep(
        robot,
        JOINT7_SWEEP_DURATION_S,
        JOINT7_SWEEP_CYCLES,
        JOINT7_SWEEP_RATE_HZ,
    )

def initial_grab():
    input("Press enter to get started")
    grab_type = input("Enter 1 for manual or 2 for auto: ")
    if grab_type == "1":
        input("Press enter to get started")
        current_pos = robot.joint_values
        valid = False
        while not valid:
            input("Press enter to move robot close to lightstick (gripper right above handle)")
            robot.free_drive()
            input('Enter to stop\n')
            robot.end_free_drive()
            output_robot_curr_status(robot)
            z_offset = input("Enter distance to lightsaber (mm): ")
            goal_pose = new_pose(robot, 2, -1*int(z_offset))
            print("Goal: ", goal_pose)
            joint_updates = inverse_kinematics(robot.joint_values, goal_pose)
            print("New theta",joint_updates)
            robot.set_joint_targets(joint_updates)
            output_robot_curr_status(robot)
            temp_check = input("Enter 1 to confirm gripper location or enter 2 to restart: ")
            if int(temp_check) == 1:
                valid = True
            else:
                print("Returning robot to starting location")
                robot.set_joint_targets(current_pos)
                output_robot_curr_status(robot)
    if grab_type == "2":
        input("Press enter to move robot close to lightstick")
        robot.free_drive()
        input('Enter to stop\n')
        robot.end_free_drive()
        output_robot_curr_status(robot)        
        samples = []
        for _ in range(10):
            ends = det.query(COLOR) # Change to whatever color lightstick
            if ends is None or np.shape(ends) != (2, 3):
                continue
            tip_end = closer_end(robot, np.asarray(ends) * 1000)
            samples.append(tip_end)
        if not samples:
            raise RuntimeError("No valid saber detections while approaching the held saber.")
        avg_tip_end = np.mean(samples, axis=0)
        print(avg_tip_end)
        rot = np.array([[1, 0, 0],
                        [0, -1, 0],
                        [0, 0, -1]])
        goal_pose = new_pose_v2(avg_tip_end, rot)
        print("Goal: ", goal_pose)
        joint_updates = inverse_kinematics(robot.joint_values, goal_pose)
        print("New theta", joint_updates)
        input("Press enter to move to lightsaber")
        robot.set_joint_targets(joint_updates)
        output_robot_curr_status(robot)
    input("Press enter for gripper to close")
    robot.grip(0)
    z_up = input("Enter the amount in mm to go up")
    goal_pose = new_pose(robot, 2, int(z_up))
    print("Goal: ", goal_pose)
    joint_updates = inverse_kinematics(robot.joint_values, goal_pose)
    print("New theta",joint_updates)
    robot.set_joint_targets(joint_updates)
    output_robot_curr_status(robot)
    ee_tip_T = tip_T(robot)
    current_tip_pos = curr_tip_pos(robot, ee_tip_T)
    y_offset = -1*int(input("Enter the amount to go right horizontally (mm): "))
    new_tip_position = new_tip_pos(current_tip_pos, 1, y_offset)
    desired_tip_T = curr_tip_T(robot, ee_tip_T).copy()
    desired_tip_T[:3, 3] = new_tip_position
    base_ee_T = tip_to_ee(desired_tip_T, ee_tip_T)
    new_ee_pose = new_pose_v2(base_ee_T[:3, 3], base_ee_T[:3, :3])
    print("Goal: ", new_ee_pose)
    joint_updates = inverse_kinematics(robot.joint_values, new_ee_pose)
    print("New theta",joint_updates)
    robot.set_joint_targets(joint_updates)
    output_robot_curr_status(robot)


det = LightsaberDetector()

# Uncomment the line below for real robot
# with Robot() as robot:
with Robot(visualize=True, open_browser=None) as robot:
    grip = int(input("Enter 1 to open grip or 0 to close grip: "))
    robot.grip(grip)
    # input("Press enter to start free drive")
    # robot.free_drive()
    # input('Enter to stop\n')
    # robot.end_free_drive()
    output_robot_curr_status(robot)
    robot.register_visualizer(det)

    ms = int(input("Enter the Milestone: "))
    if ms == 2:
        part = int(input("Enter what part you want to do: "))
        if part == 1:
            input("Press enter to get started")
            print("Pos1")
            # 10 cm = 100 mm

            pos1 = np.array([500, 0, 0])
            rot1 = np.array([[1, 0, 0],
                            [0, -1, 0],
                            [0, 0, -1]])
            goal_pose = new_pose_v2(pos1, rot1)
            print("Goal: ", goal_pose)
            joint_updates = inverse_kinematics(robot.joint_values, goal_pose)
            print("New theta", joint_updates)
            robot.set_joint_targets(joint_updates)
            output_robot_curr_status(robot)
            input("Press enter for the next pose")

            print("Pos2")
            pos2 = np.array([600, 0, 300])
            rot2 = np.array([[0, 0, 1],
                                [0, -1, 0],
                                [1, 0, 0]])
            goal_pose = new_pose_v2(pos2, rot2)
            print("Goal: ",goal_pose)
            joint_updates = inverse_kinematics(robot.joint_values, goal_pose)
            print("New theta", joint_updates)
            robot.set_joint_targets(joint_updates)
            output_robot_curr_status(robot)
            input("Press enter for the next pose")

            print("Pos3")
            pos3 = np.array([400, 200, 250])
            rot3 = np.array([[0, 1, 0],
                                [0, 0, 1],
                                [1, 0, 0]])
            goal_pose = new_pose_v2(pos3, rot3)
            print("Goal: ", goal_pose)
            joint_updates = inverse_kinematics(robot.joint_values, goal_pose)
            print("New theta",joint_updates)
            robot.set_joint_targets(joint_updates)
            output_robot_curr_status(robot)

        if part == 2:
            input("Press enter to get started")
            grab_type = input("Enter 1 for manual or 2 for auto: ")
            if grab_type == "1":
                input("Press enter to get started")
                current_pos = robot.joint_values
                valid = False
                while not valid:
                    input("Press enter to move robot close to lightstick (gripper right above handle)")
                    robot.free_drive()
                    input('Enter to stop\n')
                    robot.end_free_drive()
                    output_robot_curr_status(robot)
                    z_offset = input("Enter distance to lightsaber (mm): ")
                    goal_pose = new_pose(robot, 2, -1*int(z_offset))
                    print("Goal: ", goal_pose)
                    joint_updates = inverse_kinematics(robot.joint_values, goal_pose)
                    print("New theta",joint_updates)
                    robot.set_joint_targets(joint_updates)
                    output_robot_curr_status(robot)
                    temp_check = input("Enter 1 to confirm gripper location or enter 2 to restart: ")
                    if int(temp_check) == 1:
                        valid = True
                    else:
                        print("Returning robot to starting location")
                        robot.set_joint_targets(current_pos)
                        output_robot_curr_status(robot)
            if grab_type == "2":
                input("Press enter to move robot close to lightstick")
                robot.free_drive()
                input('Enter to stop\n')
                robot.end_free_drive()
                output_robot_curr_status(robot)        
                samples = []
                for _ in range(10):
                    ends = det.query(COLOR) # Change to whatever color lightstick
                    tip_end = closer_end(robot, ends)
                    samples.append(tip_end)
                avg_tip_end = np.mean(samples, axis=0)*1000
                print(avg_tip_end)
                rot = np.array([[1, 0, 0],
                                [0, -1, 0],
                                [0, 0, -1]])
                goal_pose = new_pose_v2(avg_tip_end, rot)
                print("Goal: ", goal_pose)
                joint_updates = inverse_kinematics(robot.joint_values, goal_pose)
                print("New theta", joint_updates)
                input("Press enter to move to lightsaber")
                robot.set_joint_targets(joint_updates)
                output_robot_curr_status(robot)
            input("Press enter for gripper to close")
            robot.grip(0)
            z_up = input("Enter the amount in mm to go up")
            goal_pose = new_pose(robot, 2, int(z_up))
            print("Goal: ", goal_pose)
            joint_updates = inverse_kinematics(robot.joint_values, goal_pose)
            print("New theta",joint_updates)
            robot.set_joint_targets(joint_updates)
            output_robot_curr_status(robot)
            ee_tip_T = tip_T(robot)
            current_tip_pos = curr_tip_pos(robot, ee_tip_T)
            y_offset = -1*int(input("Enter the amount to go right horizontally (mm): "))
            new_tip_position = new_tip_pos(current_tip_pos, 1, y_offset)
            desired_tip_T = curr_tip_T(robot, ee_tip_T).copy()
            desired_tip_T[:3, 3] = new_tip_position
            base_ee_T = tip_to_ee(desired_tip_T, ee_tip_T)
            new_ee_pose = current_pose(base_ee_T)
            print("Goal: ", new_ee_pose)
            joint_updates = inverse_kinematics(robot.joint_values, new_ee_pose)
            print("New theta",joint_updates)
            robot.set_joint_targets(joint_updates)
            output_robot_curr_status(robot)
            # Holding up straight
            input("Press enter to continue to holding the lightsaber upstraight")
            tip_T_curr = curr_tip_T(robot, ee_tip_T)
            z_now = tip_T_curr[:3, 2]
            z_now /= np.linalg.norm(z_now)
            R_align,_ = Rotation.align_vectors([[0,0,1]], [z_now])
            R_current = tip_T_curr[:3, :3]
            desired_rot = R_align.as_matrix() @ R_current
            desired_tip_T = tip_T_curr.copy()
            desired_tip_T[:3, :3] = desired_rot
            base_ee_T = tip_to_ee(desired_tip_T, ee_tip_T)
            new_ee_pose = current_pose(base_ee_T)
            print("Goal: ", new_ee_pose)
            joint_updates = inverse_kinematics(robot.joint_values, new_ee_pose)
            print("New theta",joint_updates)
            robot.set_joint_targets(joint_updates)
            output_robot_curr_status(robot)
        if part == 3:
            input("Press enter to get started")
            input("Hold lightsaber in initial position")
            # tip, then hilt
            ends=det.query(COLOR)
            print(ends)
            input("Sweep lightsaber in one direction to confirm end indices")
            ends=det.query(COLOR)
            print(ends)
            ind_confirm = int(input("Enter 0 if tip is at index 0 and handle at index 1, else enter 1: "))
            tip_index = 0
            if ind_confirm == 1:
                tip_index = 1
            duration = 2.5  # Choose any duration in the 2-3 second range, e.g., 2.0 to 3.0
            start_time = time.perf_counter()
            tip_points = []
            while (time.perf_counter() - start_time) < duration:
                ends=det.query(COLOR)
                if ends is None or np.shape(ends) != (2, 3):
                    continue
                tip_points.append(ends[tip_index])
            n, d, c, S = fit_plane(tip_points)         # tip_points is (N, 3)
            print("normal:", n, "d:", d)
            print("singular values:", S)
            plane = (n[0], n[1], n[2], -d)
            det.draw_plane(plane, center=c)

    if ms == 3:
        part = int(input("Enter what part you want to do: "))
        mode = int(input("Enter which plane you wanna use: "))
        # sweep a plane
        if mode == 1:
            input("Press enter to get started")
            input("Hold lightsaber in initial position")
            # tip, then hilt
            ends=det.query(COLOR)
            print(ends)
            input("Sweep lightsaber in one direction to confirm end indices")
            ends=det.query(COLOR)
            print(ends)
            ind_confirm = int(input("Enter 0 if tip is at index 0 and handle at index 1, else enter 1: "))
            tip_index = 0
            if ind_confirm == 1:
                tip_index = 1
            duration = 2.5  # Choose any duration in the 2-3 second range, e.g., 2.0 to 3.0
            start_time = time.perf_counter()
            tip_points = []
            while (time.perf_counter() - start_time) < duration:
                ends=det.query(COLOR)
                if ends is None or np.shape(ends) != (2, 3):
                    continue 
                tip_points.append(ends[tip_index])
            n, d, c, S, u = fit_plane(tip_points)         # tip_points is (N, 3)
            det.draw_plane((n[0], n[1], n[2], -d), center=c)
    
        #plane from milestone 2
        if mode == 2:
            c = np.array([0.71, -0.16, 0.2])
            n = np.array([-0.74, 0.67, 0.05])
            u = np.array([0.672, 0.738, 0.055])
            n = n / np.linalg.norm(n)
            u = u - np.dot(n, u) * n
            u = u / u.linalg.norm(u)
    
        part = int(input("Enter what part you want to do: "))
        if part == 1:
            
            #Generate points
            p1, p2 = generate_two_points(c, u)
            print("The generated points are")
            print(p1)
            print(p2) 
            #orientation as the normal
            orientation = np.column_stack((u, np.cross(n, u), n))
            #Interpolation
            ramp = CubicHermiteSpline([0, 1], [p1, p2], [[0,0,0], [0,0,0]])
            interpolated_points = ramp(np.linspace(0, 1, 101))
    
            ee_tip_T = tip_T(robot)
            cur_joint_angle = robot.joint_values
            joint_angles = []
            ee_position = []
            for i in range(len(interpolated_points)):
                base_to_tip = np.eye(4)
                base_to_tip[:3, :3] = orientation
                base_to_tip[:3, 3] = interpolated_points[i]
                base_to_ee_T = tip_to_ee(base_to_tip, ee_tip_T)
                ee_position.append(base_to_ee_T[:3, 3])
                ee_pose = new_pose_v2(base_to_ee_T[:3, 3], base_to_ee_T[:3, :3])
                joint_angle = inverse_kinematics(cur_joint_angle, ee_pose)
                joint_angles.append(joint_angle)
                cur_joint_angle = joint_angle
            print("IK solved\n")
            print("Going to the start pose\n")
            robot.set_joint_targets(joint_angles[0], wait = True)
    
            #plot
            dt = 0.01
            backpath = list(ee_position)
            backpath.reverse()
            path = np.concatenate([ee_position, backpath[1:]])
            velo = np.gradient(path, dt, axis = 0)
            command_time = np.arange(len(path)) * dt
    
            fig, axes = plt.subplots(2, 1, sharex=True)
            axes[0].plot(command_time, path)
            axes[0].set_ylabel("Position(mm)")
            axes[1].plot(command_time, velo)
            axes[1].set_ylabel("Velocity(mm/s)")
            axes[1].set_xlabel("Time(s)")
            plt.show(block=False)
            plt.pause(0.1)
    
    
            print("Motion starts\n")
            #forward
            for i in range(1, len(joint_angles)):
                robot.servo_joints(joint_angles[i])
                time.sleep(0.01)
            #backward
            for i in range(len((joint_angles))-2, -1, -1):
                robot.servo_joints(joint_angles[i])
                time.sleep(0.01)
    
            
            
    
        if part == 2:
            #Generate points
            p1, _ = generate_two_points(c, u)
            print("The point is ")
            print(p1)
    
            polar_start = np.deg2rad(25)
            polar_end = np.deg2rad(75)
            azimuth_start = np.deg2rad(25)
            azimuth_end = np.deg2rad(75)
            v = np.cross(n, u)
            #start config
            proj_start = np.cos(azimuth_start) * u + np.sin(azimuth_start) * v
            z_start = np.cos(polar_start) * n + np.sin(polar_start) * proj_start
            y_start = np.cross(n, proj_start)
            x_start = np.cross(y_start, z_start)
            #end config
            proj_end = np.cos(azimuth_end) * u + np.sin(azimuth_end) * v
            z_end = np.cos(polar_end) * n + np.sin(polar_end) * proj_end
            y_end = np.cross(n, proj_end)
            x_end = np.cross(y_end, z_end)
            #orientation as the normal
            orientation_start = np.column_stack((x_start, y_start, z_start))
            orientation_end = np.column_stack((x_end, y_end, z_end))
            rots = Rotation.from_matrix([orientation_start, orientation_end])
            #Interpolation
            slerp = Slerp([0,1], rots)
            ramp = CubicHermiteSpline([0, 1], [0, 1], [0, 0])
            interpolated_orientations = slerp(ramp(np.linspace(0, 1, 101))).as_matrix()
    
            ee_tip_T = tip_T(robot)
            cur_joint_angle = robot.joint_values
            joint_angles = []
            ee_position = []
            for i in range(len(interpolated_orientations)):
                base_to_tip = np.eye(4)
                base_to_tip[:3, :3] = interpolated_orientations[i]
                base_to_tip[:3, 3] = p1
                base_to_ee_T = tip_to_ee(base_to_tip, ee_tip_T)
                ee_position.append(base_to_ee_T[:3, 3])
                ee_pose = new_pose_v2(base_to_ee_T[:3, 3], base_to_ee_T[:3, :3])
                joint_angle = inverse_kinematics(cur_joint_angle, ee_pose)
                joint_angles.append(joint_angle)
                
                cur_joint_angle = joint_angle
            print("IK solved\n")
            print("Going to the start pose\n")
            robot.set_joint_targets(joint_angles[0], wait = True)
    
            #plot
            dt = 0.01
            path = np.array(ee_position)
            velo = np.gradient(path, dt, axis = 0)
            command_time = np.arange(len(path)) * dt
    
            fig, axes = plt.subplots(2, 1, sharex=True)
            axes[0].plot(command_time, path)
            axes[0].set_ylabel("Position(mm)")
            axes[1].plot(command_time, velo)
            axes[1].set_ylabel("Velocity(mm/s)")
            axes[1].set_xlabel("Time(s)")
            plt.show(block=False)
            plt.pause(0.1)
    
            #forward
            for i in range(1, len(joint_angles)):
                robot.servo_joints(joint_angles[i])
                time.sleep(0.01)
    
    
        if part == 3:
            ee_tip_T = tip_T(robot)
            init_tip_T = curr_tip_T(robot, ee_tip_T)
            init_tip_pos = init_tip_T[:3, 3]
            end_tip_pos = init_tip_T @ np.array([0, 0, 300, 1]) #stab for 0.3m
            end_tip_pos = end_tip_pos[:-1]
            tip_orientation = init_tip_T[:3, :3]
            
            #Interpolation
            ramp = CubicHermiteSpline([0, 1], [init_tip_pos, end_tip_pos], [[0,0,0], [0,0,0]])
            interpolated_points = ramp(np.linspace(0, 1, 101))
    
            cur_joint_angle = robot.joint_values
            joint_angles = []
            for i in range(len(interpolated_points)):
                base_to_tip = np.eye(4)
                base_to_tip[:3, :3] = tip_orientation
                base_to_tip[:3, 3] = interpolated_points[i]
                base_to_ee_T = tip_to_ee(base_to_tip, ee_tip_T)
                ee_pose = new_pose_v2(base_to_ee_T[:3, 3], base_to_ee_T[:3, :3])
                joint_angle = inverse_kinematics(cur_joint_angle, ee_pose)
                joint_angles.append(joint_angle)
                cur_joint_angle = joint_angle
            print("IK solved\n")
            print("Going to the start pose\n")
            robot.set_joint_targets(joint_angles[0], wait = True)
            print("Motion starts\n")
            #forward
            for i in range(1, len(joint_angles)):
                robot.servo_joints(joint_angles[i])
                time.sleep(0.01)
            #backward
            for i in range(len((joint_angles))-2, -1, -1):
                robot.servo_joints(joint_angles[i])
                time.sleep(0.01)






        if part == 4:
            initial_grab()
            if COLOR == "red":
                TAcolor = "green"
            else:
                TAcolor = "red"
            TAsaber = det.query(TAcolor)
            if TAsaber is None or np.shape(TAsaber) != (2, 3):
                print("No TA saber detected")
            print("TA saber detected at: ", TAsaber)
            ta_tip = TAsaber[0]*1000
            ta_handle = TAsaber[1]*1000
            saber_vector = ta_tip - ta_handle
            saber_vector /= np.linalg.norm(saber_vector)
            ee_saber = tip_T(robot)
            saber_T = curr_tip_T(robot, ee_saber)
            curr_rot = Rotation.from_matrix(saber_T[:3, :3])

            align,_ = Rotation.aling_vectors(saber_vector[None, :], saber_T[:3, :2][None, :])

            down = np.array([0, -1, 0])
            normal = np.cross(saber_vector, down)
            normal /= np.linalg.norm(normal)
            if normal < 1e-6:
                normal = np.cross(saber_vector, np.array([1, 0, 0]))
                normal /= np.linalg.norm(normal)
            turn = Rotation.from_rotvec(np.pi/2 * saber_vector).as_matrix()
            target = turn*align*curr_rot
            desired_tip_T = np.eye(4)
            desired_tip_T[:3,:3] = target.as_matrix()
            desired_tip_T[:3,3] = ta_tip

            base_ee_T = tip_to_ee(desired_tip_T)
            goal = new_pose_v2(base_ee_T[:3, 3], base_ee_T[:3, :3])
            joint_updates = inverse_kinematics(robot.joint_values, goal)
        if part == 5:
            run_saber_motion_sequence()
            


    
# Convert to a gripper pose: T_base→ee = T_base→tip_desired · inverse(T_ee→tip).
# Convert that pose to the 6D form your IK expects (and mm if you’re in mm).