#!/usr/bin/env python3
"""Fast move feasibility and 30-degree one-step command for base ID1.

Hardware scale: 1000 tick = 240 deg, so 1 tick = 0.24 deg.
The 0.05 deg absolute requirement is below the 1-tick command/readback
resolution and is rejected by the planner before any motion.
"""
import argparse
import math
import sys

TICK_DEG = 240.0 / 1000.0
HALF_TICK = TICK_DEG / 2.0
# Validated from 0/from-below, 39-61 deg C: target tick 125 (30 deg) -> command 130 (31.2 deg).
BASE_TABLE = {125: 130}


def plan(target_deg: float, tol_deg: float):
    tick_float = target_deg / TICK_DEG
    nearest = int(round(tick_float))
    grid_angle = nearest * TICK_DEG
    target_quant_error = abs(grid_angle - target_deg)
    # Conservative worst-case: target not on a tick + readback half-tick.
    worst_case = target_quant_error + HALF_TICK
    reasons = []
    if tol_deg < HALF_TICK:
        reasons.append("tol %.3f < half-tick %.3f" % (tol_deg, HALF_TICK))
    if tol_deg < target_quant_error:
        reasons.append("target off-grid by %.3f" % target_quant_error)
    feasible = (not reasons) and tol_deg >= worst_case
    return {
        "target": target_deg,
        "tol": tol_deg,
        "tick_float": tick_float,
        "nearest_tick": nearest,
        "grid_angle": grid_angle,
        "target_quant_error": target_quant_error,
        "half_tick": HALF_TICK,
        "worst_case": worst_case,
        "feasible": feasible,
        "reasons": reasons,
    }


def print_plan(p):
    print("target %.3f deg -> tick_float %.3f -> nearest tick %d -> %.3f deg"
          % (p["target"], p["tick_float"], p["nearest_tick"], p["grid_angle"]))
    print("target quantization error = %.3f deg" % p["target_quant_error"])
    print("readback half-tick uncertainty = %.3f deg" % p["half_tick"])
    print("conservative worst-case error = %.3f deg" % p["worst_case"])
    print("requested tolerance = %.3f deg" % p["tol"])
    if p["feasible"]:
        print("PLAN: FEASIBLE (still limited by deadband/hysteresis/temperature)")
    else:
        print("PLAN: INFEASIBLE")
        for r in p["reasons"]:
            print("  - " + r)
        print("  - The current 1000-tick/240-deg interface cannot guarantee 0.05 deg.")


def _sdk():
    import time, statistics, struct, queue
    from ros_robot_controller.ros_robot_controller_sdk import Board, PacketFunction
    b = Board()
    b.enable_reception(True)
    time.sleep(0.5)
    PF = PacketFunction.PACKET_FUNC_BUS_SERVO

    def read_cmd(cmd, fmt, timeout=0.8, retries=2):
        for _ in range(retries):
            while not b.bus_servo_queue.empty():
                try:
                    b.bus_servo_queue.get_nowait()
                except Exception:
                    pass
            with b.servo_read_lock:
                b.buf_write(PF, [cmd, 1])
                try:
                    data = b.bus_servo_queue.get(timeout=timeout)
                except queue.Empty:
                    continue
            sid_, c, success, *info = struct.unpack(fmt, data)
            if success != 0:  # success == 0 means OK
                continue
            return info
        return None

    def read_tick():
        r = read_cmd(0x05, "<BBbh")
        return r[0] if r else None

    def read_temp():
        r = read_cmd(0x09, "<BBbB")
        return r[0] if r else None

    def median_tick(n=5):
        vals = []
        for _ in range(n):
            v = read_tick()
            if v is not None:
                vals.append(v)
            time.sleep(0.04)
        return statistics.median(vals) if vals else None

    def send(cmd, duration=2.0):
        b.bus_servo_set_position(duration, [(1, cmd)])

    return send, median_tick, read_temp, read_tick


def run_target(target_deg: float, tol_deg: float):
    p = plan(target_deg, tol_deg)
    print_plan(p)
    if not p["feasible"]:
        print("Refusing to move: the requested tolerance cannot be verified/warranted.")
        return 2
    target_tick = p["nearest_tick"]
    if target_tick not in BASE_TABLE:
        print("No calibrated fast command for tick %d; calibrate this target first." % target_tick)
        return 3
    send, median_tick, read_temp, read_tick = _sdk()
    print("before: tick", median_tick(), "temp", read_temp())
    send(BASE_TABLE[target_tick], 2.0)
    import time
    time.sleep(2.5)
    got = median_tick()
    print("sent command", BASE_TABLE[target_tick],
          "-> reported tick", got,
          "-> reported angle %.3f deg" % (got * TICK_DEG if got is not None else float("nan")))
    if got is None:
        print("read failed")
        return 4
    err = got * TICK_DEG - target_deg
    print("reported error %.3f deg (target %.3f)" % (err, target_deg))
    print("NOTE: 0.05 deg absolute is NOT guaranteed; reported 0 tick still has +/-0.12 deg half-tick uncertainty.")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=float, required=True, help="target angle in degrees")
    ap.add_argument("--tol", type=float, required=True, help="absolute tolerance in degrees")
    ap.add_argument("--run", action="store_true", help="execute the 30 deg table command (base ID1)")
    args = ap.parse_args()
    if args.run:
        sys.exit(run_target(args.target, args.tol))
    p = plan(args.target, args.tol)
    print_plan(p)
    sys.exit(0 if p["feasible"] else 1)


if __name__ == "__main__":
    main()
