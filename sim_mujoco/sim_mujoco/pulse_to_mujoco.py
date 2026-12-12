import math


RADIANS_PER_ENCODER_TICK = math.radians(240.0) / 1000.0
JOINT_INIT = {
    1: 500,
    2: 500,
    3: 500,
    4: 500,
    5: 500,
    10: 700,
}
JOINT1_WINDOWS_Z_OFFSET = 1.5708


def arm_pulses_to_rad(pulses):
    values = [(float(pulses[i]) - JOINT_INIT[i]) * RADIANS_PER_ENCODER_TICK for i in range(1, 6)]
    values[0] += JOINT1_WINDOWS_Z_OFFSET
    return values


def gripper_pulse_to_rad(pulse):
    return (float(pulse) - JOINT_INIT[10]) * RADIANS_PER_ENCODER_TICK


def command_to_qpos(command):
    pulses = {
        1: command.get(1, 500),
        2: command.get(2, 500),
        3: command.get(3, 500),
        4: command.get(4, 500),
        5: command.get(5, 500),
    }
    arm = arm_pulses_to_rad(pulses)
    gripper = gripper_pulse_to_rad(command.get(10, 500))
    return [
        arm[0],
        arm[1],
        arm[2],
        arm[3],
        arm[4],
        gripper,
        -gripper,
        -gripper,
        gripper,
        -gripper,
        gripper,
    ]


def qpos_to_ctrl(qpos):
    return qpos[:6]
