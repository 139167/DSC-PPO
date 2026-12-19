import time
from ros_robot_controller.ros_robot_controller_sdk import Board
b=Board(); b.enable_reception(True); time.sleep(1)
for sid in [1,2,3,4,5,10]:
    try:
        print('id',sid,'angle_limit',b.bus_servo_read_angle_limit(sid),'temp_limit',b.bus_servo_read_temp_limit(sid),'vin_limit',b.bus_servo_read_vin_limit(sid),flush=True)
    except Exception as e:
        print('id',sid,'err',e,flush=True)
