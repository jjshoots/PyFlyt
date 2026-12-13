import json, subprocess
import numpy as np
D = "/private/tmp/claude-501/s/325235656535/scratchpad/screen/"
commit = subprocess.check_output(["git", "-C", ".", "rev-parse", "HEAD"]).decode().strip()
p1 = json.load(open(D + "part1.json"))
rows = json.load(open(D + "rows_a.json")) + json.load(open(D + "rows_b.json"))
notes = {
 "R1": "stock cascade mode 7, setpoint = start (x=0,y=0,yaw=0,z=1)",
 "R2": "mode 0 constant [0,0,0,hover_T=0.5718]; crashes at ~1.05 s in EVERY seed before the fault: reset settle steps leave it falling at ~0.9 m/s and open-loop hover thrust never arrests it",
 "R3": "mode -1, fault flags, min-norm pinv of reduced B for [Fz,tx,ty], pwm<=0.8, PD tilt loop + PID position loop, spin/gyro compensation (torque rotated to mid-step, +w x Iw)",
 "R3yaw": "R3 variant: reduced B with a 4th row tau_z = 0.002 N m on the reachable side (slower spin)",
 "R4": "R3 controller with observe_faults=False: keeps full 6-rotor allocation and yaw control",
 "R5": "mode 0 fault-aware: wanted [Fz,tx,ty] -> least-squares u through blind mixer+saturation+dead rotor, u bounded to what |setpoint|<=pi can give at measured rates; setpoint = omega + u/kp",
 "R5unb": "R5 with rate setpoints allowed to |50| rad/s (outside the env action space, which the env does not clip)",
 "R6a_hex": "R3 controller, no fault, HEX_X", "R6a_y6": "R3 controller with HEX_X B hard-wired, no fault, flown on Y6",
 "R6b_hex": "mode-0 position hold (tilt error -> rate setpoints, T=hover_T*sqrt(Fz/W)), no fault, HEX_X", "R6b_y6": "same on Y6",
}
out = {"commit": commit, "env_id": "PyFlyt/Multirotor-Rotor-Fault-v0", "package": "PyFlyt 2.0.0a4",
       "common_settings": "agent_hz 40, max_duration 10 s (400 steps), start_pos (0,0,1), flight_dome 3 m, angle_representation euler, seeds 0..19; fault rows: RotorFaultSampler() default = 1 rotor, uniform index, onset U(1,3) s, effectiveness 0",
       "metric": "success = 400 steps, no collision/OOB, mean |pos-start| over last 80 steps (2 s) < 0.5 m; no_failure = first two only",
       "analysis": p1, "rows": []}
for r in rows:
    dt = [e["time_s"] - e["fault"][0][1] for e in r["episodes"] if not e["no_failure"] and e["fault"]]
    r["mean_crash_time_after_onset_s"] = float(np.mean(dt)) if dt else None
    r["description"] = notes[r["row"]]
    out["rows"].append(r)
    print(f'{r["row"]:8s} {r["success"]}/20 {r["no_failure"]}/20 final {r["mean_final2s_dist"]} crash-onset {r["mean_crash_time_after_onset_s"]} |r| {r["mean_abs_yawrate_last2s"]:.2f}')
json.dump(out, open(D + "screen_results.json", "w"), indent=1, default=float)
