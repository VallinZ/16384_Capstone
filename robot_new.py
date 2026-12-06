from xarm7_lib import Robot
from libcapstone import LightsaberDetector
import time
import numpy as np
from scipy.optimize import least_squares
from scipy.interpolate import CubicHermiteSpline
from scipy.spatial.transform import Rotation, Slerp
import matplotlib.pyplot as plt

POS_SCALE = 100.0 
REG = 1e-3 

np.set_printoptions(precision=2, suppress=True)

link_length = [0, 0, 0, 52.5, 77.5, 0, 76]
link_twist = [0, -np.pi/2, np.pi/2, np.pi/2, np.pi/2, np.pi/2, -np.pi/2]
link_offset = [267, 0, 293, 0, 342.5, 0, 269]
lower_limits = np.array([-2*np.pi, -2.0419, -2*np.pi, -0.1046, -2*np.pi, -1.6929, -2*np.pi])
upper_limits = np.array([2*np.pi,  2.0245,  2*np.pi,  3.9269,  2*np.pi,  3.1415,  2*np.pi])
COLOR = "red"
EE_TIP_T = np.eye(4)

BOTTOM_RIGHT_MM = np.array([0.67, 0.1, 0.44])
JOINT7_SWEEP_DURATION = 10.0
JOINT7_SWEEP_CYCLES = 1
JOINT7_SWEEP_RATE = 15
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

def inverse_kinematics_ls(initial_thetas, goal_position_or_pose, n_restarts=0, tol_mm=0.5, tol_rad=1e-3):
    dof = 7
    q0 = np.asarray(initial_thetas, dtype=float)
    goal = np.asarray(goal_position_or_pose, dtype=float)
    if q0.shape != (dof,):
        raise ValueError(f"Invalid initial_thetas: Expected shape ({dof},), got {q0.shape}.")
    if goal.shape[0] not in (3, 6):
        raise ValueError(f"Invalid goal shape: Expected length 3 or 6, got {goal.shape}.")

    goal_pos = goal[:3]
    R_goal = Rotation.from_rotvec(goal[3:]).as_matrix() if goal.shape[0] == 6 else None
    eps = 1e-6
    lo, hi = lower_limits + eps, upper_limits - eps
    q0 = np.clip(q0, lo, hi)

    def residual(q):
        T = ee(q)
        r = [(T[:3, 3] - goal_pos) / POS_SCALE]
        if R_goal is not None:
            r.append(Rotation.from_matrix(R_goal @ T[:3, :3].T).as_rotvec())
        r.append(REG * (q - q0))
        return np.concatenate(r)

    def solve(start):
        return least_squares(residual, start, bounds=(lo, hi), method="trf",
                             xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=200)

    def errors(q):
        T = ee(q)
        pe = np.linalg.norm(T[:3, 3] - goal_pos)
        oe = 0.0 if R_goal is None else np.linalg.norm(Rotation.from_matrix(R_goal @ T[:3, :3].T).as_rotvec())
        return pe, oe

    best = solve(q0).x
    best_pe, best_oe = errors(best)
    rng = np.random.default_rng(0)
    for _ in range(n_restarts):
        if best_pe < tol_mm and best_oe < tol_rad:
            break
        cand = solve(np.clip(q0 + rng.normal(0, 0.5, dof), lo, hi)).x
        pe, oe = errors(cand)
        if pe / POS_SCALE + oe < best_pe / POS_SCALE + best_oe:
            best, best_pe, best_oe = cand, pe, oe
    return best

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

def matrix_to_pose(T):
    T = np.asarray(T, dtype=float)
    return new_pose_v2(T[:3, 3], T[:3, :3])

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

def tip_T(robot, color="red", axis_offset_mm=0.0):
    ee_T = ee(robot.joint_values)
    y_ee = ee_T[:3, 1]
    T_list = []
    for _ in range(20):
        ends = det.query(color)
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
    print("Average tip transformation matrix:\n", avg_T)
    return avg_T @ transZ(axis_offset_mm)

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
    return n, d, c, S, Vt[0]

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
        J = jacobians(thetas)[:, :, frame_index]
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

def parry():
    robot.free_drive()
    input('Enter to stop\n')
    robot.end_free_drive()
    output_robot_curr_status(robot)
    input("Press enter to parry")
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
    ee_saber = tip_T(robot, COLOR, -170)
    print("EE saber transformation matrix:\n", ee_saber)
    saber_T = curr_tip_T(robot, ee_saber)
    print("Current tip transformation matrix:\n", saber_T)
    curr_rot = Rotation.from_matrix(saber_T[:3, :3])
    # align,_ = Rotation.align_vectors(saber_vector, saber_T[:3, 2])
    down = np.array([0, -1, 0])
    normal = np.cross(saber_vector, down)
    normal /= np.linalg.norm(normal)
    if np.linalg.norm(normal) < 1e-6:
        normal = np.cross(saber_vector, np.array([1, 0, 0]))
        normal /= np.linalg.norm(normal)
    turn = Rotation.from_rotvec(np.pi/2 * normal).as_matrix()
    # target = turn @ align.as_matrix() @ curr_rot.as_matrix()
    z_cur = saber_T[:3, 2]
    z_goal = turn @ saber_vector       
    if np.dot(z_goal, z_cur) < 0:
        z_goal = -z_goal
    axis = np.cross(z_cur, z_goal)
    s = np.linalg.norm(axis)
    if s < 1e-9:
        R_swing = Rotation.identity()
    else:
        R_swing = Rotation.from_rotvec(axis / s * np.arctan2(s, np.dot(z_cur, z_goal)))
    target = R_swing.as_matrix() @ curr_rot.as_matrix()
    desired_tip_T = np.eye(4)
    desired_tip_T[:3,:3] = target
    desired_tip_T[:3,3] = (ta_tip+ta_handle)/2
    print("desired_tip_T:", desired_tip_T)

    base_ee_T = tip_to_ee(desired_tip_T, ee_saber)
    goal = new_pose_v2(base_ee_T[:3, 3], base_ee_T[:3, :3])
    print("starting IK with goal:", goal)
    joint_updates = inverse_kinematics_ls(robot.joint_values, goal)
    print("joint updates:", joint_updates)
    robot.set_joint_targets(joint_updates)

def generate_two_points(c, u):
    p1 = c*1000 + 150*u
    p2 = c*1000 - 150*u
    return p1, p2

def draw_plane():
    input("Press enter to free drive robot to desire position")
    robot.free_drive()
    input('Enter to stop\n')
    robot.end_free_drive()
    duration = 5
    tip_points = []
    input("Press enter to sweep")
    tip_index = 0
    start_time = time.perf_counter()
    while (time.perf_counter() - start_time) < duration:
        ends=det.query("green")
        if ends is None or np.shape(ends) != (2, 3):
            continue 
        tip_points.append(ends[tip_index])
        time.sleep(0.005)
    n, d, c, S, u = fit_plane(tip_points)
    print("normal:", n, "d:", d)
    print("singular values:", S)
    plane = (n[0], n[1], n[2], -d)
    det.draw_plane(plane, center=c)
    return plane, c, n, u

def line(trial, c, u):
    input("Press enter to free drive robot to desire position")
    robot.free_drive()
    input('Enter to stop\n')
    robot.end_free_drive()
    input("3: Press enter to draw line on plane")
    #Generate points
    p1, p2 = generate_two_points(c, u)
    print("The generated points are")
    print(p1)
    print(p2) 

    ee_tip_T = tip_T(robot)
    #orientation as the normal
    #orientation = np.column_stack((u, np.cross(n, u), n))
    orientation = curr_tip_T(robot, ee_tip_T)[:3, :3]
    #Interpolation
    ramp = CubicHermiteSpline([0, 1], [p1, p2], [[0,0,0], [0,0,0]])
    interpolated_points = ramp(np.linspace(0, 1, 301))

    cur_joint_angle = robot.joint_values
    joint_angles = []
    ee_position = []
    print("IK start")
    for i in range(len(interpolated_points)):
        base_to_tip = np.eye(4)
        base_to_tip[:3, :3] = orientation
        base_to_tip[:3, 3] = interpolated_points[i]
        base_to_ee_T = tip_to_ee(base_to_tip, ee_tip_T)
        ee_position.append(base_to_ee_T[:3, 3])
        ee_pose = new_pose_v2(base_to_ee_T[:3, 3], base_to_ee_T[:3, :3])
        joint_angle = inverse_kinematics_ls(cur_joint_angle, ee_pose)
        joint_angles.append(joint_angle)
        cur_joint_angle = joint_angle
        print(i)
    print("IK solved\n")
    print("Going to the start pose\n")
    robot.set_joint_targets(joint_angles[0], wait = True)
    print("Start Pose reached")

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
    plot_name = "line"+trial+".png"
    plt.savefig(plot_name, dpi=300, bbox_inches="tight")

def stab():
    input("Press enter to free drive robot to desire position")
    robot.free_drive()
    input('Enter to stop\n')
    robot.end_free_drive()
    ee_tip_T = tip_T(robot)
    init_tip_T = curr_tip_T(robot, ee_tip_T)
    init_tip_pos = init_tip_T[:3, 3]
    end_tip_pos = init_tip_T @ np.array([0, 0, 300, 1]) #stab for 0.3m
    end_tip_pos = end_tip_pos[:-1]
    tip_orientation = init_tip_T[:3, :3]
    
    #Interpolation
    ramp = CubicHermiteSpline([0, 1], [init_tip_pos, end_tip_pos], [[0,0,0], [0,0,0]])
    interpolated_points = ramp(np.linspace(0, 1, 301))

    cur_joint_angle = robot.joint_values
    joint_angles = []
    for i in range(len(interpolated_points)):
        base_to_tip = np.eye(4)
        base_to_tip[:3, :3] = tip_orientation
        base_to_tip[:3, 3] = interpolated_points[i]
        base_to_ee_T = tip_to_ee(base_to_tip, ee_tip_T)
        ee_pose = new_pose_v2(base_to_ee_T[:3, 3], base_to_ee_T[:3, :3])
        joint_angle = inverse_kinematics_ls(cur_joint_angle, ee_pose)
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

def slerp_about_tip(ee_tip_T, tip_pos, R_start, R_end, plot_name):
    rots = Rotation.from_matrix([R_start, R_end])
    slerp = Slerp([0, 1], rots)
    ramp = CubicHermiteSpline([0, 1], [0, 1], [0, 0])
    Rs = slerp(ramp(np.linspace(0, 1, 301))).as_matrix()

    cur = robot.joint_values
    joint_angles, ee_position = [], []
    for R in Rs:
        base_to_tip = np.eye(4)
        base_to_tip[:3, :3] = R
        base_to_tip[:3, 3] = tip_pos
        base_to_ee_T = tip_to_ee(base_to_tip, ee_tip_T)
        ee_position.append(base_to_ee_T[:3, 3])
        q = inverse_kinematics_ls(cur, new_pose_v2(base_to_ee_T[:3, 3], base_to_ee_T[:3, :3]))
        joint_angles.append(q)
        cur = q
    print("IK solved")
    robot.set_joint_targets(joint_angles[0], wait=True)

    path = np.array(ee_position)
    velo = np.gradient(path, 0.01, axis=0)
    t = np.arange(len(path)) * 0.01
    fig, axes = plt.subplots(2, 1, sharex=True)
    axes[0].plot(t, path);  axes[0].set_ylabel("Position(mm)")
    axes[1].plot(t, velo);  axes[1].set_ylabel("Velocity(mm/s)")
    axes[1].set_xlabel("Time(s)")
    plt.show(block=False); plt.pause(0.1)

    for q in joint_angles[1:]:
        robot.servo_joints(q)
        time.sleep(0.01)
    plt.savefig(plot_name, dpi=300, bbox_inches="tight")

def rot_local(R, rotvec):
    # rotate about the gripper's own axes
    return R @ Rotation.from_rotvec(rotvec).as_matrix()

point1 = [657.48, -244.29, 343.43]
point2 = [673.1, 167.09, 319.07]
point3 = [633.95, -172.41, 36.93]
point4 = [614.35, -18.27, 609.92]
point5 = [689.83, 142.54, 54.82]
point6 = [575.33, -47.23, 238.01]

det = LightsaberDetector()

# Uncomment the line below for real robot
# with Robot() as robot:
with Robot(visualize=True, open_browser=None) as robot:
    # fk = ee(robot.joint_values)
    # print(fk)
    # robot.free_drive()
    # while True:
    #     p = int(input("press 1 to print"))
    #     if p == 1:
    #         fk = ee(robot.joint_values)
    #         print(fk)
    input("1.1: Enter to go to home")
    robot.set_joint_targets([0,0,0,0,0,0,0])
    robot.grip(1)
    output_robot_curr_status(robot)
    robot.register_visualizer(det)
    input("1.2: Press enter to free drive to a pre-grasp location")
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
    input("Press enter for gripper to close")
    robot.grip(0)
    input("Press enter to free drive to a desired position")
    robot.free_drive()
    input('Enter to stop\n')
    robot.end_free_drive()
    output_robot_curr_status(robot)
    ee_tip_T = tip_T(robot)
    part = input("Enter which part you want to do:\n - 2: Draw a plane\n- 3: Line on the plane\n- 4: Slerp1\n- 4.5: Slerp2\n- 5: Stab\n- 6: Parry\n- 7: Flourish\nParts: ")
    if part == "2":
        plane, c, n, u = draw_plane()
        input("Press enter to exit")
    if part == "3":
        plane, c, n, u = draw_plane()
        line("1", c, u)
    if part == "4":
        plane, c, n, u = draw_plane()
        input("4: Press enter to slerp")
        #Generate points
        p1 = c * 1000

        ee_tip_T = tip_T(robot)
        cur_z = curr_tip_T(robot, ee_tip_T)[:3, 2]
        if np.dot(cur_z, n) < 0:
            n = -n
        
        v = np.cross(n, u)
        polar_start = np.arccos(np.clip(np.dot(cur_z, n), -1.0, 1.0))
        azimuth_start = np.arctan2(np.dot(cur_z, v), np.dot(cur_z, u))
        polar_end = polar_start + np.deg2rad(50)
        azimuth_end = azimuth_start + np.deg2rad(50)
        proj_end = np.cos(azimuth_end) * u + np.sin(azimuth_end) * v
        z_end = np.cos(polar_end) * n + np.sin(polar_end) * proj_end

        # y_end = np.cross(n, proj_end)
        # x_end = np.cross(y_end, z_end)
        # #orientation as the normal
        # orientation_start = curr_tip_T(robot, ee_tip_T)[:3, :3]
        # orientation_end = np.column_stack((x_end, y_end, z_end))
        # rots = Rotation.from_matrix([orientation_start, orientation_end])

        orientation_start = curr_tip_T(robot, ee_tip_T)[:3, :3]
        z_start = orientation_start[:, 2]

        axis = np.cross(z_start, z_end)
        axis /= np.linalg.norm(axis)
        angle = np.arccos(np.clip(np.dot(z_start, z_end), -1, 1))
        orientation_swing = Rotation.from_rotvec(axis * angle)

        orientation_end = orientation_swing.as_matrix() @ orientation_start      # same roll as start, only the blade moves
        rots = Rotation.from_matrix([orientation_start, orientation_end])

        #Interpolation
        slerp = Slerp([0,1], rots)
        ramp = CubicHermiteSpline([0, 1], [0, 1], [0, 0])
        interpolated_orientations = slerp(ramp(np.linspace(0, 1, 301))).as_matrix()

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
            joint_angle = inverse_kinematics_ls(cur_joint_angle, ee_pose)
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
        input("Press enter to start slerp")
        #forward
        for i in range(1, len(joint_angles)):
            robot.servo_joints(joint_angles[i])
            time.sleep(0.01)
        plt.savefig("slerp.png", dpi=300, bbox_inches="tight")
    if part == "4.5":
        input("Press enter to free drive robot to desire position")
        robot.free_drive()
        input('Enter to stop\n')
        robot.end_free_drive()
        input("4b: Press enter to roll about saber axis")
        tip_now = curr_tip_T(robot, ee_tip_T)
        R_start2 = tip_now[:3, :3]
        tip_pos2 = tip_now[:3, 3]
        roll = np.deg2rad(90)
        R_end2 = R_start2 @ Rotation.from_rotvec([0, 0, roll]).as_matrix()
        slerp_about_tip(ee_tip_T, tip_pos2, R_start2, R_end2, "slerp_roll.png")
    if part == "5":
        input("5: Press enter to free drive to desire position and stab")
        stab()
    if part == "6":
        input("6.: Press enter to free drive to a position for a parry")
        parry()
    if part == "7":
        input("7: Press enter to run flourish")
        ee_tip_T = tip_T(robot)
        #orientation = np.column_stack((u, np.cross(n, u), n))
        orientation = ee(robot.joint_values)[:3, :3]
        #Interpolation
        interpolated_points_segments = []
        points = [point1, point2, point3, point4, point5]
        for i in range(len(points) - 1):
            ramp = CubicHermiteSpline([0, 1], [points[i], points[i+1]], [[0,0,0], [0,0,0]])
            interpolated_points = ramp(np.linspace(0,1,301))
            interpolated_points_segments.append(interpolated_points)
        ramp_final = CubicHermiteSpline([0, 1], [points[4], points[0]], [[0,0,0], [0,0,0]])
        interpolated_points_final = ramp_final(np.linspace(0,1,301))
        interpolated_points_segments.append(interpolated_points_final)

        cur_joint_angle = robot.joint_values
        joint_angles = []
        ee_position = []
        print("IK start")
        for j in range(len(interpolated_points_segments)):
            for i in range(len(interpolated_points)):
                base_to_ee_T = np.eye(4)
                base_to_ee_T[:3, :3] = orientation
                base_to_ee_T[:3, 3] = interpolated_points_segments[j][i]
                ee_position.append(base_to_ee_T[:3, 3])
                ee_pose = new_pose_v2(base_to_ee_T[:3, 3], base_to_ee_T[:3, :3])
                joint_angle = inverse_kinematics_ls(cur_joint_angle, ee_pose)
                joint_angles.append(joint_angle)
                cur_joint_angle = joint_angle
                print(i)
        R0 = orientation
        R1 = R0 @ Rotation.from_rotvec([np.deg2rad(-50), 0, np.deg2rad(60)]).as_matrix()

        s_vals = np.linspace(0, 1, 301)
        P = CubicHermiteSpline([0, 1], [point1, point2], [[0, 0, 0], [0, 0, 0]])(s_vals)
        slerp = Slerp([0, 1], Rotation.from_matrix([R0, R1]))
        Rs = slerp(s_vals).as_matrix()

        for i in range(len(s_vals)):
            T = np.eye(4)
            T[:3, :3] = Rs[i]
            T[:3, 3] = P[i]
            ee_position.append(P[i])
            q = inverse_kinematics_ls(cur_joint_angle, new_pose_v2(T[:3, 3], T[:3, :3]))
            joint_angles.append(q)
            cur_joint_angle = q
        print("IK solved\n")
        print("Going to the start pose\n")
        robot.set_joint_targets(joint_angles[0], wait = True)
        print("Start Pose reached")

        print("Motion starts\n")
        #forward
        for i in range(1, len(joint_angles)):
            robot.servo_joints(joint_angles[i])
            time.sleep(0.01)
