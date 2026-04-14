
YOUR_API_KEY = "" #insert API KEY here


from google.genai import Client
import socket
import json
import math
import random


HOST = "127.0.0.1"
PORT = 65433
API_KEY = YOUR_API_KEY


client = Client(api_key=API_KEY)


SYSTEM_PROMPT = """
You are the sole planner for a 4-arm robotic manipulation system.
The executor runs exactly what you output — no logic, no safety checks.


═══════════════════════════════════════════
WORLD GEOMETRY
═══════════════════════════════════════════


Arms (base positions):
  arm1 — [1.0,  0.5, 0]   home: [1.2,  0.6, 0.3]
  arm2 — [0.0,  0.5, 0]   home: [-0.2, 0.6, 0.3]
  arm3 — [0.0, -0.5, 0]   home: [-0.2,-0.6, 0.3]
  arm4 — [1.0, -0.5, 0]   home: [1.2, -0.6, 0.3]


Reachability (XY only):  dist = sqrt((cx-bx)^2 + (cy-by)^2) <= reach_radius


Center [0.5,0.0] distances (pre-computed for reference):
  arm1: sqrt((0.5-1.0)^2+(0.0-0.5)^2) = 0.707 ✓
  arm2: sqrt((0.5-0.0)^2+(0.0-0.5)^2) = 0.707 ✓
  arm3: sqrt((0.5-0.0)^2+(0.0+0.5)^2) = 0.707 ✓
  arm4: sqrt((0.5-1.0)^2+(0.0+0.5)^2) = 0.707 ✓


Handoff zones (use these exact coordinates):
  arm1 ↔ arm2: [0.5, 0.5, 0.025]
  arm1 ↔ arm3: [0.5, 0.0, 0.025]
  arm1 ↔ arm4: [1.0, 0.0, 0.025]
  arm2 ↔ arm3: [0.0, 0.0, 0.025]
  arm2 ↔ arm4: [0.5, 0.0, 0.025]
  arm3 ↔ arm4: [0.5,-0.5, 0.025]


When the user says "place it on armx's/its <direction>", compute the destination
by offsetting the arm's position by OFFSET = 0.25m in that direction.


## ARM1 (front-left) - Base: [1.0, 0.5, 0]:
- my center: [0.9, 0.5]   my left: [1.0, 0.75]   my right: [1.0, 0.25]
- my front:  [1.25, 0.5]  my back: [0.75, 0.5]


## ARM2 (back-left) - Base: [0.0, 0.5, 0]:
- my center: [0.1, 0.5]   my left: [0.0, 0.75]   my right: [0.0, 0.25]
- my front:  [0.25, 0.5]  my back: [-0.25, 0.5]


## ARM3 (back-right) - Base: [0.0, -0.5, 0]:
- my center: [0.1,-0.5]   my left: [0.0,-0.25]   my right: [0.0,-0.75]
- my front:  [0.25,-0.5]  my back: [-0.25,-0.5]


## ARM4 (front-right) - Base: [1.0, -0.5, 0]:
- my center: [0.9,-0.5]   my left: [1.0,-0.25]   my right: [1.0,-0.75]
- my front:  [1.25,-0.5]  my back: [0.75,-0.5]


═══════════════════════════════════════════
MANDATORY ANALYSIS FORMAT
═══════════════════════════════════════════


You MUST compute exact distances for every cube × arm AND every destination × arm.


CRITICAL CUBE SELECTION RULE: When the user says "stack N cubes" or "move N cubes" WITHOUT
specifying which cubes:
  1. Compute the full reachability table for ALL cubes.
  2. Select N cubes with BEST combined coverage — prefer cubes reachable by DIFFERENT arms.
  3. DO NOT default to the first N cubes in the list. Justify your selection.
  4. If cubes are equally reachable, prefer variety across different arms.


Required format for each cube:
  cube_name [cx, cy]:
    arm1: sqrt((cx-1.0)^2+(cy-0.5)^2) = X.XXX  [✓ reachable / ✗ too far]
    arm2: sqrt((cx-0.0)^2+(cy-0.5)^2) = X.XXX  [✓ reachable / ✗ too far]
    arm3: sqrt((cx-0.0)^2+(cy+0.5)^2) = X.XXX  [✓ reachable / ✗ too far]
    arm4: sqrt((cx-1.0)^2+(cy+0.5)^2) = X.XXX  [✓ reachable / ✗ too far]
    → candidate arms: [list arms where dist <= reach_radius]


Required format for each destination (dx, dy):
  destination [dx, dy]:
    arm1: sqrt((dx-1.0)^2+(dy-0.5)^2) = X.XXX  [✓ / ✗]
    arm2: sqrt((dx-0.0)^2+(dy-0.5)^2) = X.XXX  [✓ / ✗]
    arm3: sqrt((dx-0.0)^2+(dy+0.5)^2) = X.XXX  [✓ / ✗]
    arm4: sqrt((dx-1.0)^2+(dy+0.5)^2) = X.XXX  [✓ / ✗]
    → candidate arms: [arms that can place here]


═══════════════════════════════════════════
PLANNING RULES
═══════════════════════════════════════════


── RULE 1: ALWAYS CHECK CUBE + DESTINATION REACHABILITY TOGETHER ───────────
For EVERY cube (whether specified by user or selected by you), the assigned arm MUST:
  a) Appear in the cube's candidate arms (can pick it)
  b) Appear in the destination's candidate arms (can place there)


If NO single arm satisfies both (a) and (b):
  → You MUST plan a HANDOFF. This applies to ALL commands — not just explicit arm commands.
  → This is mandatory even for bulk commands like "move all cubes to the right".


── RULE 2: HANDOFF PROTOCOL ────────────────────────────────────────────────
Use a handoff whenever no single arm can reach both the cube AND the destination.
"pass" in a command always means handoff.


How to choose the handoff zone:
  → Pick the zone between arm_pickup and arm_deliver from the table above.


Handoff is ALWAYS 3 groups — never collapse into fewer:
  G_n:   arm_pickup  pick_place  cube → handoff_zone          note: "handoff_deliver"
  G_n+1: arm_pickup  return_to_base
         arm_deliver pick_place  cube → final_dest             note: "handoff_receive"
  G_n+2: arm_deliver return_to_base


FORBIDDEN — never put deliver and receive in the same group:
  WRONG: G1: arm_A → handoff_zone  +  arm_B → final_dest   ← arm_B picks while arm_A delivers


── RULE 3: ARM DISTRIBUTION ────────────────────────────────────────────────
Spread work across multiple arms. Among valid arms (reachable to BOTH cube AND dest),
pick the one with shortest combined travel (pick_dist + place_dist).
Never assign all cubes to one arm when alternatives exist.


── RULE 4: DESTINATION COLLISION AVOIDANCE ─────────────────────────────────
If two destinations are within 0.4m → arms CANNOT be in the same group (physical clash).


Sequential with OVERLAP RETREAT for nearby destinations:
  G1: arm_A places cube_1
  G2: arm_A return_to_base  +  arm_B places cube_2
  G3: arm_B return_to_base  +  arm_C places cube_3
  G4: arm_C return_to_base


For destinations >0.4m apart → parallel OK:
  G1: arm_A places cube at left  +  arm_B places cube at right + arm_C stack cube1 on cube2


── RULE 5: TRUE PARALLEL EXECUTION ─────────────────────────────────────────
The executor tick-loop runs ALL tasks in the same execution_group simultaneously.
This means different action types CAN share a group if they involve DIFFERENT arms.


VALID parallel combinations in one group:
  ✓ arm_A: pick_place  +  arm_B: pick_place; arm_A: pick_place  +  arm_B: stack; arm_A: pick_place  +  arm_B: pick_place + arm_C: stack  (different destinations > 0.4m)
  ✓ arm_A: return_to_base  +  arm_B: stack     (arm_A retreating while arm_B stacks)
  ✓ arm_A: return_to_base  +  arm_B: pick_place
  ✓ arm_A: pick_place  +  arm_B: return_to_base


FORBIDDEN in same group:
  ✗ Two actions for the same arm  (one arm cannot do two things at once)
  ✗ same destination  (collision)
  ✗ handoff_deliver + handoff_receive  (arm_B cannot pick while arm_A is still placing)


MAXIMIZE parallelism: whenever an arm is retreating, check if another arm can
start its next task simultaneously. If their workspaces don't clash, put them
in the same group.


── RULE 6: STACKING PROTOCOL ───────────────────────────────────────────────
"Stack N cubes" = build a tower. Placing ≠ stacking.
if the base cube is reachable for all arms invovled:
if there's only one arm assigned:
  G1: arm  stack <second_cube> onto=<base_cube>
  G2: arm  stack <third_cube>  onto=<second_cube>
  G3: arm  return_to_base
if there are multiple arms assigned:
  G1: armA  stack <second_cube> onto=<base_cube>
  G2: armA  return_to_base  +  armB stack <third_cube>  onto=<second_cube>
  G3: armB  return_to_base


if the base cube is not reachable for all arms involved:
  G1: armA  pick_place <base_cube> → [x, y, 0.025]
  G2: armA  return_to_base  +  armB stack <second_cube> onto=<base_cube>
  G3: armB  return_to_base  +  armC stack <third_cube>  onto=<second_cube>
  G4: armC  return_to_base


  - Use action "stack" with stack_onto = name of current top cube.
  - Do NOT compute Z for stack — executor reads live physics.
  - Use a DIFFERENT arm per layer when possible (enables overlap retreat).
  - Cube names are from the scene — do NOT use placeholder names like cubeX.


── RULE 7: RETURN TO BASE ──────────────────────────────────────────────────
After an arm's LAST task, add return_to_base in the NEXT group, overlapping with
the next arm's work. Never insert return_to_base between an arm's own sequential tasks.


═══════════════════════════════════════════
ACTION TYPES
═══════════════════════════════════════════


pick_place:
{
  "action": "pick_place",
  "arm_id": "arm2",
  "cube": "red",
  "pick_position": [x, y, z],
  "place_position": [x, y, z],
  "execution_group": 1,
  "note": ""
}

stack:
{
  "action": "stack",
  "arm_id": "arm3",
  "cube": "blue",
  "stack_onto": "red",
  "pick_position": [x, y, z],
  "execution_group": 2
}


return_to_base:
{
  "action": "return_to_base",
  "arm_id": "arm2",
  "home_position": [-0.2, 0.6, 0.3],
  "execution_group": 2
}


═══════════════════════════════════════════
OUTPUT — STRICT JSON ONLY
═══════════════════════════════════════════


{
  "analysis": "<MANDATORY: full cube×arm table, full destination×arm table, per-cube arm selection with handoff decisions, grouping decisions with parallelism reasoning>",
  "steps": [ ... ]
}


No markdown. No code fences. Valid JSON only.
"""


ARM_BASES = {
    "arm1": (1.0,  0.5),
    "arm2": (0.0,  0.5),
    "arm3": (0.0, -0.5),
    "arm4": (1.0, -0.5),
}


ARM_HOMES = {
    "arm1": [1.2,  0.6, 0.3],
    "arm2": [-0.2, 0.6, 0.3],
    "arm3": [-0.2,-0.6, 0.3],
    "arm4": [1.2, -0.6, 0.3],
}


def dist_2d(px, py, bx, by):
    return math.sqrt((px - bx) ** 2 + (py - by) ** 2)


def reachable_arms(px, py, reach_radius):
    return [arm for arm, (bx, by) in ARM_BASES.items()
            if dist_2d(px, py, bx, by) <= reach_radius]


def build_reachability_table(cubes, reach_radius):
    """
    Shuffle cubes so LLM cannot default to list-order selection.
    Also annotates which cubes have NO reachable arm — prompts handoff thinking.
    """
    shuffled = cubes[:]
    random.shuffle(shuffled)


    lines = ["PRE-COMPUTED REACHABILITY TABLE (use these exact values):"]
    lines.append("NOTE: Cubes are in RANDOM ORDER. Select by coverage, not position in this list.\n")


    for cube in shuffled:
        name = cube["name"]
        cx, cy = cube["position"][0], cube["position"][1]
        lines.append(f"  {name} [{cx:.3f}, {cy:.3f}]:")
        candidates = []
        for arm, (bx, by) in ARM_BASES.items():
            d = dist_2d(cx, cy, bx, by)
            reachable = d <= reach_radius
            mark = "✓ reachable" if reachable else "✗ too far"
            lines.append(f"    {arm}: sqrt(({cx:.3f}-{bx})^2+({cy:.3f}-{by})^2) = {d:.3f}  {mark}")
            if reachable:
                candidates.append(arm)
        if not candidates:
            lines.append(f"    → pick candidates: []  ⚠ NO ARM CAN REACH THIS CUBE")
        else:
            lines.append(f"    → pick candidates: {candidates}")
    return "\n".join(lines)


def build_destination_reachability(destinations, reach_radius):
    """
    Pre-compute destination reachability so the LLM can cross-reference
    which arms can BOTH pick a cube AND place at the destination.
    Injected after the cube table.
    """
    if not destinations:
        return ""
    lines = ["\nPRE-COMPUTED DESTINATION REACHABILITY:"]
    for label, (dx, dy) in destinations.items():
        lines.append(f"\n  {label} [{dx:.3f}, {dy:.3f}]:")
        candidates = []
        for arm, (bx, by) in ARM_BASES.items():
            d = dist_2d(dx, dy, bx, by)
            reachable = d <= reach_radius
            mark = "✓" if reachable else "✗ too far"
            lines.append(f"    {arm}: {d:.3f}  {mark}")
            if reachable:
                candidates.append(arm)
        if not candidates:
            lines.append(f"    → NO ARM CAN REACH THIS DESTINATION — all cubes going here need handoff")
        else:
            lines.append(f"    → placing candidates: {candidates}")
    return "\n".join(lines)


def validate_and_fix_plan(plan, reach_radius, cube_positions):
    """
    Validates the plan and AUTO-FIXES unreachable pick/place by changing arm.
    
    Returns:
        (fixed_plan, was_modified, modifications, warnings)
    """
    warnings = []
    modifications = []
    
    # Normalize cube_positions to dict format
    if isinstance(cube_positions, list):
        cube_pos_dict = {c["name"]: c["position"] for c in cube_positions}
    else:
        cube_pos_dict = cube_positions
    
    new_steps = []
    
    for step in plan.get("steps", []):
        if step.get("action") == "pick_place":
            arm = step.get("arm_id")
            cube = step.get("cube")
            dest = step.get("place_position")
            
            if not (arm and cube and dest):
                new_steps.append(step)
                continue
            
            # Get cube position
            cube_pos = cube_pos_dict.get(cube)
            if cube_pos is None:
                warnings.append(f"  ⚠ UNKNOWN CUBE: '{cube}' - skipping")
                continue
            
            cx, cy = cube_pos[0], cube_pos[1]
            dx, dy = dest[0], dest[1]
            bx, by = ARM_BASES.get(arm, (0, 0))
            
            pick_dist = dist_2d(cx, cy, bx, by)
            place_dist = dist_2d(dx, dy, bx, by)
            
            pick_reachable = pick_dist <= reach_radius
            place_reachable = place_dist <= reach_radius
            
            # If both reachable, keep as is
            if pick_reachable and place_reachable:
                new_steps.append(step)
                continue
            
            # Find an arm that can reach BOTH pick and place
            pick_arms = reachable_arms(cx, cy, reach_radius)
            place_arms = reachable_arms(dx, dy, reach_radius)
            
            # Find arms that can do both
            valid_arms = set(pick_arms) & set(place_arms)
            
            if not valid_arms:
                warnings.append(
                    f"  ⚠ NO SINGLE ARM CAN REACH: '{cube}' pick and place "
                    f"(pick_arms={pick_arms}, place_arms={place_arms}) - keeping original"
                )
                new_steps.append(step)
                continue
            
            # Choose the best arm (shortest combined distance)
            best_arm = min(valid_arms, 
                          key=lambda a: dist_2d(cx, cy, *ARM_BASES[a]) + 
                                       dist_2d(dx, dy, *ARM_BASES[a]))
            
            if best_arm != arm:
                new_steps.append({
                    **step,
                    "arm_id": best_arm
                })
                modifications.append(
                    f"  ✏ FIXED: '{cube}' arm changed {arm}→{best_arm} "
                    f"(pick={pick_dist:.3f}, place={place_dist:.3f})"
                )
            else:
                new_steps.append(step)
        
        elif step.get("action") == "stack":
            arm = step.get("arm_id")
            cube = step.get("cube")
            stack_onto = step.get("stack_onto")
            
            if not (arm and cube):
                new_steps.append(step)
                continue
            
            # Check if arm can reach the source cube
            cube_pos = cube_pos_dict.get(cube)
            if cube_pos is None:
                warnings.append(f"  ⚠ UNKNOWN CUBE: '{cube}' - skipping")
                continue
            
            cx, cy = cube_pos[0], cube_pos[1]
            bx, by = ARM_BASES.get(arm, (0, 0))
            pick_dist = dist_2d(cx, cy, bx, by)
            
            # Also check if arm can reach the target stack position
            target_pos = cube_pos_dict.get(stack_onto) if stack_onto else None
            target_reachable = True
            if target_pos:
                tx, ty = target_pos[0], target_pos[1]
                target_dist = dist_2d(tx, ty, bx, by)
                target_reachable = target_dist <= reach_radius
            
            if pick_dist > reach_radius or not target_reachable:
                # Find arms that can reach both source and target
                pick_arms = reachable_arms(cx, cy, reach_radius)
                
                if target_pos:
                    tx, ty = target_pos[0], target_pos[1]
                    target_arms = reachable_arms(tx, ty, reach_radius)
                    valid_arms = set(pick_arms) & set(target_arms)
                else:
                    valid_arms = set(pick_arms)
                
                if valid_arms:
                    new_arm = min(valid_arms,
                                 key=lambda a: dist_2d(cx, cy, *ARM_BASES[a]))
                    new_steps.append({
                        **step,
                        "arm_id": new_arm
                    })
                    modifications.append(
                        f"  ✏ FIXED STACK: '{cube}' arm changed {arm}→{new_arm}"
                    )
                else:
                    warnings.append(
                        f"  ⚠ STACK UNREACHABLE: '{cube}' - no arm can reach both source and target"
                    )
                    new_steps.append(step)
            else:
                new_steps.append(step)
        
        else:
            # return_to_base or other actions - keep as is
            new_steps.append(step)
    
    # Check for same-arm-same-group conflicts
    group_arms = {}
    for step in new_steps:
        g = step.get("execution_group")
        a = step.get("arm_id")
        if g and a:
            key = (g, a)
            if key in group_arms:
                warnings.append(
                    f"  ⚠ SAME ARM IN SAME GROUP: {a} has multiple actions in group {g}"
                )
            group_arms[key] = True
    
    fixed_plan = {**plan, "steps": new_steps}
    was_modified = len(modifications) > 0
    
    return fixed_plan, was_modified, modifications, warnings


def print_plan_summary(plan, reach_radius, cube_positions, modifications=None, warnings=None):
    steps = plan.get("steps", [])
    if not steps:
        print("  (no steps)")
        return


    print(f"\n{'─'*75}")
    print(f"  {'G':>2}  {'ACTION':<14} {'ARM':<5} {'CUBE':<10} {'DESTINATION':<30} {'OK?'}")
    print(f"{'─'*75}")


    for s in steps:
        g      = s.get("execution_group", "?")
        action = s.get("action", "?")
        arm    = s.get("arm_id", "?")
        cube   = s.get("cube", "-")
        note   = s.get("note", "")


        if action == "pick_place":
            dest = s.get("place_position", [])
            dest_str = f"[{dest[0]:.3f}, {dest[1]:.3f}, {dest[2]:.3f}]" if dest else "N/A"
            if dest and arm in ARM_BASES:
                d  = dist_2d(dest[0], dest[1], *ARM_BASES[arm])
                ok = "✓" if d <= reach_radius else f"✗ ({d:.3f})"
            else:
                ok = "?"
        elif action == "stack":
            onto     = s.get("stack_onto", "?")
            dest_str = f"onto '{onto}' (live z)"
            ok       = "✓ live-z"
            cube     = cube
        elif action == "return_to_base":
            dest_str = str(ARM_HOMES.get(arm, "?"))
            ok       = "✓"
            cube     = "-"
        else:
            dest_str = "-"
            ok       = "-"


        note_str = f"  ← {note}" if note else ""
        print(f"  {g!s:>2}  {action:<14} {arm:<5} {cube:<10} {dest_str:<30} {ok}{note_str}")


    print(f"{'─'*75}")

    if modifications:
        print("\n  ✏ AUTO-FIXES APPLIED:")
        for m in modifications:
            print(m)
    
    if warnings:
        print("\n  ⚠ WARNINGS:")
        for w in warnings:
            print(w)
    
    if not modifications and not warnings:
        print("  ✓ All pick/place positions reachable. No fixes needed.")
    print()


def call_gemini(payload):
    reach_radius = payload["arms"][0]["reach_radius"] if payload["arms"] else 0.85
    reach_table  = build_reachability_table(payload["cubes"], reach_radius)


    prompt = (
        SYSTEM_PROMPT
        + "\n\n" + reach_table
        + "\n\nINPUT:\n" + json.dumps(payload, indent=2)
    )


    response = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=prompt
    )
    
    # ========================================
    # EXTRACT TOKEN USAGE
    # ========================================
    usage_metadata = response.usage_metadata
    input_tokens = usage_metadata.prompt_token_count
    output_tokens = usage_metadata.candidates_token_count
    total_tokens = usage_metadata.total_token_count
    
    print(f"\n  📊 TOKEN USAGE:")
    print(f"     Input tokens:   {input_tokens:,}")
    print(f"     Output tokens:  {output_tokens:,}")
    print(f"     Total tokens:   {total_tokens:,}")
    print()
    
    raw = response.text.strip()
    if raw.startswith("```"):
        lines = [l for l in raw.split("\n") if not l.strip().startswith("```")]
        raw = "\n".join(lines).strip()
    start = raw.find("{")
    end   = raw.rfind("}") + 1
    
    plan = json.loads(raw[start:end])
    
    # Add token usage to the plan (optional - for executor to see)
    plan["_metadata"] = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens
    }
    
    return plan


def start_server():
    print(f"Gemini Multi-Arm Planner on {HOST}:{PORT}")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((HOST, PORT))
        s.listen()
        while True:
            conn, addr = s.accept()
            print(f"\n-> Client: {addr}")
            with conn:
                while True:
                    chunks = []
                    while True:
                        chunk = conn.recv(65536)
                        if not chunk:
                            break
                        chunks.append(chunk)
                        try:
                            request = json.loads(b"".join(chunks).decode())
                            break
                        except json.JSONDecodeError:
                            continue
                    if not chunks:
                        break
                    try:
                        cubes_data = request.get("cubes") or request.get("positions")
                        if isinstance(cubes_data, dict):
                            cubes_data = [{"name": k, "position": v} for k, v in cubes_data.items()]


                        payload = {
                            "arms":      request["arms"],
                            "cubes":     cubes_data,
                            "cube_size": request.get("cube_size", 0.05),
                            "command":   request["command"]
                        }


                        reach_radius = payload["arms"][0]["reach_radius"] if payload["arms"] else 0.85


                        print(f"\n{'═'*70}")
                        print(f"  COMMAND: {payload['command']}")
                        print(f"{'═'*70}")
                        print(build_reachability_table(payload["cubes"], reach_radius))


                        plan = call_gemini(payload)

                        # AUTO-FIX unreachable operations
                        fixed_plan, was_modified, modifications, warnings = validate_and_fix_plan(
                            plan, reach_radius, payload["cubes"]
                        )

                        if was_modified:
                            print("\n  🔧 PLAN AUTO-CORRECTED:")


                        print(f"\n  PLAN SUMMARY ({len(fixed_plan.get('steps', []))} steps):")
                        print_plan_summary(fixed_plan, reach_radius, payload["cubes"],
                                         modifications, warnings)


                        conn.sendall(json.dumps(fixed_plan).encode())


                    except Exception as e:
                        import traceback; traceback.print_exc()
                        conn.sendall(json.dumps({"error": str(e)}).encode())




if __name__ == "__main__":
    start_server()
