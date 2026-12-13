"""Assemble stability.json from stability_raw_all.json, margins.json, lqr_rollout.json,
hint50.json, integrator.json, check_strict_partial.json and ../labels/labels.json."""

import json

D = "paper/labels2/"
raw = json.load(open(D + "stability_raw_all.json"))
mar = json.load(open(D + "margins.json"))
lab = {c["cell"]: c for c in json.load(open(D + "../labels/labels.json"))["cells"]}
lqr = json.load(open(D + "lqr_rollout.json"))
RANK = {"stabilisable with headroom": 0, "stabilisable but an input sits within 10% of its bound": 1}

REG = ["M-0.8", "M-0.65", "R-stock", "R-bound", "R-bound-5", "R-gain", "R-noyaw", "R-noyaw+B", "R-partial"]
NEW = ["R-bound-12", "R-noyaw-B8", "R-bound-50"]


def margin_of(c):
    if c in lab:
        return lab[c]["per_rotor_margin"], lab[c]["worst_margin"]
    return mar[c]["per_rotor_margin"], mar[c]["worst"]


def steady(m):
    return "feasible" if m >= 1.15 else ("infeasible" if m < 1.0 else "band")


cells = {}
for c in REG + NEW:
    per, m = margin_of(c)
    key = "R-gain-k3" if c == "R-gain" else c
    entry = dict(per_rotor_margin=per, margin=m, steady_label=steady(m))
    if c == "R-gain":
        entry["note"] = "registered as the best gain in a x100 range (0.75 at k~3); stability run at k=3"
    if key in raw:
        cls = {}
        labels = []
        for lk, r in raw[key].items():
            e = r["equilibrium"]
            if e is None:
                cls[lk] = dict(label=r["label"])
                labels.append(r["label"])
                continue
            an = r["analysis"]
            sel = {k: v for k, v in e.items()}
            sel.update(
                spin_range_on_hover_family=r["spin_range_on_hover_family"],
                ctrb_rank_PBH=f"{an['all_inputs']['ctrb_rank']}/{an['all_inputs']['n']}",
                ctrb_rank_saturated_removed=f"{an['saturated_inputs_removed']['ctrb_rank']}/{an['all_inputs']['n']}",
                uncontrollable_modes=an["all_inputs"]["uncontrollable_eigs"],
                stabilisable=an["all_inputs"]["stabilisable"],
                stabilisable_saturated_removed=an["saturated_inputs_removed"]["stabilisable"],
                discrete_40Hz_ok=not an["saturated_inputs_removed"]["discrete_40Hz_uncontrollable_unstable"],
                open_loop_eigs=an["open_loop_eigs"],
                label=r["label"],
            )
            if "nonspinning_equilibrium" in r:
                ns = r["nonspinning_equilibrium"]
                sel["nonspinning_equilibrium"] = dict(a=ns["equilibrium"]["a"], headroom=ns["equilibrium"]["headroom_frac"],
                                                      uncontrollable_marginal=ns["analysis"]["all_inputs"]["uncontrollable_unstable_or_marginal"],
                                                      label=ns["label"])
            cls[lk] = sel
            labels.append(r["label"])
        entry["lost_rotor_classes"] = {"lost0 (rotors 0,2,3,5)": cls.get("lost0"), "lost1 (rotors 1,4)": cls.get("lost1")}
        if all(lbl in RANK for lbl in labels):
            entry["stability_label"] = max(labels, key=lambda x: RANK[x])
        elif any("no hover" in lbl for lbl in labels):
            entry["stability_label"] = "n/a (no hover equilibrium: margin < 1)"
        else:
            entry["stability_label"] = "not stabilisable"
    else:
        entry["stability_label"] = "n/a (no hover equilibrium: margin < 1)"
    st = entry["stability_label"]
    feas = entry["steady_label"] == "feasible"
    entry["augmented_label_any_stabilisable"] = "feasible" if feas and st in RANK else entry["steady_label"]
    entry["augmented_label_headroom_required"] = ("feasible" if feas and st == "stabilisable with headroom"
                                                  else ("infeasible" if feas else entry["steady_label"]))
    ro = [x for x in lqr if x["cell"] == c]
    if ro:
        entry["lqr_rollout_40Hz"] = dict(runs=len(ro), survived_10s=sum(x["survived_s"] >= 10 for x in ro),
                                         max_mean_dist_last2s_m=max(x["mean_dist_last2s"] for x in ro),
                                         max_tilt_rad=max(x["max_tilt_rad"] for x in ro),
                                         clipped_steps=sum(x["steps_with_clipped_action"] for x in ro))
    cells[c] = entry
    print(f"{c:11s} m={m:.3f} {entry['steady_label']:10s} | {st} | aug(any)={entry['augmented_label_any_stabilisable']} "
          f"aug(headroom)={entry['augmented_label_headroom_required']}")

out = dict(
    commit="26e1b79",
    method="Hover equilibrium at thrust = weight chosen to maximise the smallest policy-input headroom "
           "(distance to the nearer bound / full range); linearisation (17 states: reduced attitude g_x,g_y; body "
           "rates; 6 rotor throttles with lag tau=0.01 s; position and velocity in the yaw-rotating frame; height) "
           "through the cell's own input path; PBH stabilisability; ZOH check at 40 Hz; discrete LQR rollouts in "
           "the simulator (headless) as a constructive check. Lost rotors: exact classes {0,2,3,5}, {1,4}.",
    cells=cells,
    hint50=json.load(open(D + "hint50.json")),
    integrator=json.load(open(D + "integrator.json")),
    strict_reading_check_R_partial=json.load(open(D + "check_strict_partial.json")),
)
json.dump(out, open(D + "stability.json", "w"), indent=1)
