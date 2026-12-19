import time
from ros_robot_controller.ros_robot_controller_sdk import Board
b=Board(); b.enable_reception(True); time.sleep(1)
print('battery',b.get_battery(),flush=True)
