import time,struct,queue
from ros_robot_controller.ros_robot_controller_sdk import Board,PacketFunction
PF=PacketFunction.PACKET_FUNC_BUS_SERVO
b=Board(); b.enable_reception(True); time.sleep(1.0)
print('board attrs', {k:v for k,v in b.__dict__.items() if k in ['serial','port','is_recv','bus_servo_queue'] and k!='bus_servo_queue'}, flush=True)
for sid in [1,2,3,4,5,10]:
    while not b.bus_servo_queue.empty():
        try: b.bus_servo_queue.get_nowait()
        except Exception: pass
    with b.servo_read_lock:
        b.buf_write(PF,[0x05,sid])
        try: d=b.bus_servo_queue.get(timeout=1.0)
        except queue.Empty:
            print('sid',sid,'TIMEOUT',flush=True); continue
    print('sid',sid,'raw',d.hex(),flush=True)
    try:
        print(' unpack',struct.unpack('<BBbh',d),flush=True)
    except Exception as e: print(' unpack_err',e,flush=True)
# temp id1
while not b.bus_servo_queue.empty():
    try: b.bus_servo_queue.get_nowait()
    except Exception: pass
with b.servo_read_lock:
    b.buf_write(PF,[0x09,1])
    try: d=b.bus_servo_queue.get(timeout=1.0); print('temp raw',d.hex(), struct.unpack('<BBbB',d))
    except Exception as e: print('temp err',e)
