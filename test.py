"""
test_integration.py
===================
Integration test suite for the Gemini Multi-Arm Planner Server.
25 tests covering every planning rule, all 4 arms, all action types,
handoff geometry, parallelism, stacking order, and edge cases.

Usage:
    python test_integration.py          # run all 25 tests + latency table
    python test_integration.py -v       # also print Gemini ANALYSIS snippets
    python test_integration.py Stack    # run tests whose name contains 'Stack'
"""

import json
import math
import socket
import subprocess
import sys
import time

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
SERVER_SCRIPT   = "planner_server.py"
SERVER_HOST     = "127.0.0.1"
SERVER_PORT     = 65433
CONNECT_TIMEOUT = 10.0
RECV_TIMEOUT    = 90.0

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
REACH_RADIUS = 0.75
CUBE_SIZE    = 0.05

LATENCY_LOG    = []
_trial_counter = [0]
TESTS_PASSED   = []
TESTS_FAILED   = []

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def dist_2d(px, py, bx, by):
    return math.sqrt((px - bx) ** 2 + (py - by) ** 2)

def make_arms():
    return [
        {"id": aid, "base_position": list(pos) + [0.0], "reach_radius": REACH_RADIUS}
        for aid, pos in ARM_BASES.items()
    ]

def make_cube(name, x, y, z=0.025):
    return {"name": name, "position": [x, y, z]}

def send_command(command, cubes):
    payload = {
        "arms": make_arms(), "cubes": cubes,
        "cube_size": CUBE_SIZE, "command": command,
    }
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(RECV_TIMEOUT)
    sock.connect((SERVER_HOST, SERVER_PORT))
    t_start = time.perf_counter()
    sock.sendall(json.dumps(payload).encode())
    chunks = []
    while True:
        chunk = sock.recv(65536)
        if not chunk:
            break
        chunks.append(chunk)
        try:
            plan = json.loads(b"".join(chunks).decode())
            break
        except json.JSONDecodeError:
            continue
    latency = time.perf_counter() - t_start
    sock.close()
    _trial_counter[0] += 1
    LATENCY_LOG.append({
        "trial": _trial_counter[0], "command": command,
        "latency": latency, "steps": len(plan.get("steps", [])),
    })
    return plan

# ─────────────────────────────────────────────────────────────────────────────
# SERVER LIFECYCLE
# ─────────────────────────────────────────────────────────────────────────────

_server_proc = None

def start_server():
    global _server_proc
    _server_proc = subprocess.Popen(
        [sys.executable, SERVER_SCRIPT],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    deadline = time.time() + CONNECT_TIMEOUT
    while time.time() < deadline:
        try:
            s = socket.create_connection((SERVER_HOST, SERVER_PORT), timeout=1)
            s.close()
            return
        except OSError:
            time.sleep(0.3)
    raise RuntimeError(f"Server did not start within {CONNECT_TIMEOUT}s")

def stop_server():
    global _server_proc
    if _server_proc:
        _server_proc.terminate()
        try:
            _server_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            _server_proc.kill()
        _server_proc = None

# ─────────────────────────────────────────────────────────────────────────────
# ASSERTION HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def assert_plan_valid(plan, name):
    assert "steps"    in plan, f"[{name}] missing 'steps'"
    assert "analysis" in plan, f"[{name}] missing 'analysis'"
    assert len(plan["steps"]) > 0, f"[{name}] plan has no steps"
    for i, s in enumerate(plan["steps"]):
        for key in ("action", "arm_id", "execution_group"):
            assert key in s, f"[{name}] step {i} missing '{key}'"

def assert_no_same_arm_same_group(plan, name):
    active, seen = {"pick_place", "stack"}, {}
    for s in plan["steps"]:
        if s.get("action") not in active:
            continue
        key = (s["execution_group"], s["arm_id"])
        assert key not in seen, (
            f"[{name}] {s['arm_id']} has 2+ active actions in group {s['execution_group']}"
        )
        seen[key] = True

def assert_destinations_reachable(plan, name):
    for s in plan["steps"]:
        if s["action"] != "pick_place":
            continue
        arm, dest = s["arm_id"], s["place_position"]
        d = dist_2d(dest[0], dest[1], *ARM_BASES[arm])
        assert d <= REACH_RADIUS + 0.02, (
            f"[{name}] {arm} place_position {dest[:2]} out of reach (dist={d:.3f})"
        )

def assert_picks_reachable(plan, name):
    for s in plan["steps"]:
        if s["action"] not in ("pick_place", "stack"):
            continue
        arm, pick = s["arm_id"], s["pick_position"]
        d = dist_2d(pick[0], pick[1], *ARM_BASES[arm])
        assert d <= REACH_RADIUS + 0.02, (
            f"[{name}] {arm} pick_position {pick[:2]} out of reach (dist={d:.3f})"
        )

def assert_cube_in_steps(plan, cube, name):
    cubes = [s.get("cube") for s in plan["steps"]]
    assert cube in cubes, f"[{name}] cube '{cube}' not in steps: {cubes}"

def assert_action_present(plan, action, name):
    actions = [s["action"] for s in plan["steps"]]
    assert action in actions, f"[{name}] action '{action}' not found: {set(actions)}"

def assert_groups_ordered(plan, name):
    groups = [s["execution_group"] for s in plan["steps"]]
    assert groups == sorted(groups), f"[{name}] groups not ordered: {groups}"

def assert_return_for_all_pickers(plan, name):
    pick_arms   = {s["arm_id"] for s in plan["steps"] if s["action"] in ("pick_place","stack")}
    return_arms = {s["arm_id"] for s in plan["steps"] if s["action"] == "return_to_base"}
    missing     = pick_arms - return_arms
    assert not missing, f"[{name}] arms {missing} picked but never returned to base"

def assert_stack_no_place_position(plan, name):
    for s in plan["steps"]:
        if s["action"] == "stack":
            assert "place_position" not in s, (
                f"[{name}] stack step must not include place_position"
            )

def assert_stack_onto_real_names(plan, name, valid_names):
    for s in plan["steps"]:
        if s["action"] == "stack":
            onto = s.get("stack_onto", "")
            assert onto in valid_names, (
                f"[{name}] stack_onto '{onto}' not a real cube name (valid: {valid_names})"
            )

def assert_handoff_happened(plan, name):
    groups = sorted(set(s["execution_group"] for s in plan["steps"]))
    assert len(groups) >= 3, f"[{name}] expected >=3 groups for handoff, got {len(groups)}"
    pp = [s for s in plan["steps"] if s["action"] == "pick_place"]
    assert len(pp) >= 2, f"[{name}] expected >=2 pick_place steps for handoff, got {len(pp)}"

def assert_both_arms_used(plan, arm_a, arm_b, name):
    arms = {s["arm_id"] for s in plan["steps"]}
    assert arm_a in arms, f"[{name}] {arm_a} not used"
    assert arm_b in arms, f"[{name}] {arm_b} not used"

def assert_min_arms_used(plan, n, name):
    arms = {s["arm_id"] for s in plan["steps"] if s["action"] in ("pick_place","stack")}
    assert len(arms) >= n, f"[{name}] expected >={n} arms, got {len(arms)}: {arms}"

def assert_min_stack_steps(plan, n, name):
    stacks = [s for s in plan["steps"] if s["action"] == "stack"]
    assert len(stacks) >= n, f"[{name}] expected >={n} stack steps, got {len(stacks)}"

def assert_min_unique_destinations(plan, n, valid_cubes, name):
    seen = {}
    for s in plan["steps"]:
        if s["action"] == "pick_place" and s.get("cube") in valid_cubes:
            seen[s["cube"]] = s["place_position"][:2]
    assert len(seen) >= n, f"[{name}] expected >={n} unique destinations, got {len(seen)}"

# ─────────────────────────────────────────────────────────────────────────────
# TEST RUNNER
# ─────────────────────────────────────────────────────────────────────────────

def run_test(name, fn, verbose=False):
    print(f"  {'─'*60}")
    print(f"  TEST: {name}")
    try:
        plan = fn()
        if verbose and isinstance(plan, dict) and "analysis" in plan:
            print(f"  ANALYSIS: {plan['analysis'][:400]}...")
        TESTS_PASSED.append(name)
        print(f"  PASSED")
    except Exception as e:
        TESTS_FAILED.append((name, str(e)))
        print(f"  FAILED: {e}")


# =============================================================================
# GROUP A — REPORT COMMANDS (section 4.1)
# =============================================================================

def test_A1_stack_named_cubes_at_centre():
    name  = "A1_StackNamedCubesAtCentre"
    cubes = [make_cube("red", 0.5, 0.0), make_cube("blue", 0.48, 0.05),
             make_cube("green", 0.52, -0.05)]
    plan  = send_command(
        "Stack the red, blue and green cubes at the centre of the workspace", cubes)
    assert_plan_valid(plan, name)
    assert_no_same_arm_same_group(plan, name)
    assert_picks_reachable(plan, name)
    assert_min_stack_steps(plan, 2, name)
    assert_stack_no_place_position(plan, name)
    assert_stack_onto_real_names(plan, name, {"red", "blue", "green"})
    assert_groups_ordered(plan, name)
    assert_return_for_all_pickers(plan, name)
    return plan

def test_A2_move_arm2_reachable_to_front():
    name  = "A2_MoveArm2ReachableToFront"
    cubes = [make_cube("red",    0.05, 0.48),
             make_cube("blue",   0.08, 0.52),
             make_cube("green",  0.95, 0.5),
             make_cube("yellow", 0.9, -0.45)]
    plan  = send_command("Move all cubes reachable by arm2 to arm2's front", cubes)
    assert_plan_valid(plan, name)
    assert_no_same_arm_same_group(plan, name)
    assert_destinations_reachable(plan, name)
    arm2_pp = [s for s in plan["steps"]
               if s.get("action") == "pick_place" and s["arm_id"] == "arm2"]
    assert len(arm2_pp) >= 1, f"[{name}] arm2 must handle >=1 cube"
    assert_return_for_all_pickers(plan, name)
    return plan

def test_A3_pass_yellow_arm1_to_arm3():
    name  = "A3_PassYellowArm1ToArm3"
    cubes = [make_cube("yellow", 0.9, 0.45)]
    plan  = send_command("Pass the yellow cube from arm1 to arm3", cubes)
    assert_plan_valid(plan, name)
    assert_no_same_arm_same_group(plan, name)
    assert_destinations_reachable(plan, name)
    assert_handoff_happened(plan, name)
    assert_both_arms_used(plan, "arm1", "arm3", name)
    assert_groups_ordered(plan, name)
    return plan

def test_A4_arrange_2x2_grid():
    name  = "A4_Arrange2x2Grid"
    cubes = [make_cube("red",    0.5,  0.0),  make_cube("blue",   0.45, 0.05),
             make_cube("green",  0.55, 0.05), make_cube("yellow", 0.5, -0.05),
             make_cube("orange", 0.8,  0.4)]
    plan  = send_command("Arrange the four closest cubes into a 2x2 grid", cubes)
    assert_plan_valid(plan, name)
    assert_no_same_arm_same_group(plan, name)
    assert_destinations_reachable(plan, name)
    assert_min_unique_destinations(plan, 4, {"red","blue","green","yellow","orange"}, name)
    assert_groups_ordered(plan, name)
    return plan

def test_A5_stack_5_cubes_all_arms():
    name  = "A5_Stack5CubesAllArms"
    cubes = [make_cube("red",    0.5,   0.0),  make_cube("blue",   0.48,  0.05),
             make_cube("green",  0.52, -0.05), make_cube("yellow", 0.46,  0.03),
             make_cube("orange", 0.54,  0.03)]
    plan  = send_command("Stack 5 cubes using all available arms", cubes)
    assert_plan_valid(plan, name)
    assert_no_same_arm_same_group(plan, name)
    assert_picks_reachable(plan, name)
    assert_min_stack_steps(plan, 4, name)
    assert_min_arms_used(plan, 3, name)
    assert_stack_no_place_position(plan, name)
    assert_stack_onto_real_names(plan, name, {"red","blue","green","yellow","orange"})
    assert_groups_ordered(plan, name)
    assert_return_for_all_pickers(plan, name)
    return plan


# =============================================================================
# GROUP B — SINGLE-ARM OPERATIONS
# =============================================================================

def test_B1_single_move_arm1():
    name  = "B1_SingleMoveArm1"
    cubes = [make_cube("red", 0.9, 0.5)]
    plan  = send_command("move red cube to [0.85, 0.45, 0.025]", cubes)
    assert_plan_valid(plan, name)
    assert_no_same_arm_same_group(plan, name)
    assert_destinations_reachable(plan, name)
    assert_cube_in_steps(plan, "red", name)
    pp = [s for s in plan["steps"] if s["action"] == "pick_place"]
    assert any(s["arm_id"] == "arm1" for s in pp), f"[{name}] arm1 should handle this"
    assert_return_for_all_pickers(plan, name)
    return plan

def test_B2_single_move_arm3():
    name  = "B2_SingleMoveArm3"
    cubes = [make_cube("blue", 0.1, -0.5)]
    plan  = send_command("move blue cube to [0.15, -0.45, 0.025]", cubes)
    assert_plan_valid(plan, name)
    assert_no_same_arm_same_group(plan, name)
    assert_destinations_reachable(plan, name)
    assert_cube_in_steps(plan, "blue", name)
    pp = [s for s in plan["steps"] if s["action"] == "pick_place"]
    assert any(s["arm_id"] == "arm3" for s in pp), f"[{name}] arm3 should handle this"
    assert_return_for_all_pickers(plan, name)
    return plan

def test_B3_directional_offset_front():
    """'place on arm2 front' -> destination near [0.25, 0.5]"""
    name  = "B3_DirectionalOffsetFront"
    cubes = [make_cube("red", 0.05, 0.5)]
    plan  = send_command("place red cube on arm2's front", cubes)
    assert_plan_valid(plan, name)
    assert_destinations_reachable(plan, name)
    pp = [s for s in plan["steps"] if s["action"] == "pick_place" and s.get("cube") == "red"]
    assert pp, f"[{name}] no pick_place for red"
    dest = pp[-1]["place_position"]
    d = dist_2d(dest[0], dest[1], 0.25, 0.5)
    assert d < 0.15, f"[{name}] dest {dest[:2]} too far from arm2 front (d={d:.3f})"
    return plan

def test_B4_directional_offset_right():
    """'place on arm1 right' -> destination near [1.0, 0.25]"""
    name  = "B4_DirectionalOffsetRight"
    cubes = [make_cube("red", 0.85, 0.5)]
    plan  = send_command("place red cube on arm1's right", cubes)
    assert_plan_valid(plan, name)
    assert_destinations_reachable(plan, name)
    pp = [s for s in plan["steps"] if s["action"] == "pick_place" and s.get("cube") == "red"]
    assert pp, f"[{name}] no pick_place for red"
    dest = pp[-1]["place_position"]
    d = dist_2d(dest[0], dest[1], 1.0, 0.25)
    assert d < 0.15, f"[{name}] dest {dest[:2]} too far from arm1 right (d={d:.3f})"
    return plan

def test_B5_return_home_positions():
    """Every return_to_base step must use the correct home position."""
    name  = "B5_ReturnHomePositions"
    cubes = [make_cube("red", 0.5, 0.0)]
    plan  = send_command("move red cube to [0.55, 0.05, 0.025]", cubes)
    assert_plan_valid(plan, name)
    for s in plan["steps"]:
        if s["action"] == "return_to_base":
            arm  = s["arm_id"]
            home = s.get("home_position")
            assert home is not None, f"[{name}] {arm} missing home_position"
            for i, (a, e) in enumerate(zip(home, ARM_HOMES[arm])):
                assert abs(a - e) < 0.05, f"[{name}] {arm} home[{i}]={a} != {e}"
    return plan


# =============================================================================
# GROUP C — HANDOFF SCENARIOS
# =============================================================================

def test_C1_handoff_arm2_to_arm4():
    """Cube in arm2 region, destination in arm4 region."""
    name  = "C1_HandoffArm2ToArm4"
    cubes = [make_cube("blue", 0.05, 0.48)]
    plan  = send_command("move blue cube to [0.95, -0.45, 0.025]", cubes)
    assert_plan_valid(plan, name)
    assert_no_same_arm_same_group(plan, name)
    assert_destinations_reachable(plan, name)
    assert_handoff_happened(plan, name)
    assert_groups_ordered(plan, name)
    return plan

def test_C2_handoff_arm1_to_arm2():
    """Cube firmly in arm1 quadrant, destination in arm2 quadrant."""
    name  = "C2_HandoffArm1ToArm2"
    cubes = [make_cube("green", 0.95, 0.48)]
    plan  = send_command("move green cube to [-0.1, 0.5, 0.025]", cubes)
    assert_plan_valid(plan, name)
    assert_no_same_arm_same_group(plan, name)
    assert_destinations_reachable(plan, name)
    assert_groups_ordered(plan, name)
    pp = [s for s in plan["steps"] if s["action"] == "pick_place"]
    assert pp[0]["arm_id"] == "arm1", f"[{name}] arm1 must pick first"
    return plan

def test_C3_handoff_arm3_to_arm1():
    """Maximum-distance handoff: arm3 quadrant to arm1 quadrant."""
    name  = "C3_HandoffArm3ToArm1"
    cubes = [make_cube("cyan", 0.05, -0.48)]
    plan  = send_command("move cyan cube to [0.95, 0.45, 0.025]", cubes)
    assert_plan_valid(plan, name)
    assert_no_same_arm_same_group(plan, name)
    assert_destinations_reachable(plan, name)
    assert_handoff_happened(plan, name)
    assert_groups_ordered(plan, name)
    return plan

def test_C4_handoff_note_present():
    """Handoff pick_place steps must carry a note containing 'handoff'."""
    name  = "C4_HandoffNotePresent"
    cubes = [make_cube("red", 0.05, 0.45)]
    plan  = send_command("move red cube to [0.95, -0.45, 0.025]", cubes)
    assert_plan_valid(plan, name)
    groups = sorted(set(s["execution_group"] for s in plan["steps"]))
    if len(groups) >= 3:
        notes = [s.get("note", "").lower() for s in plan["steps"] if s.get("note")]
        assert any("handoff" in n for n in notes), (
            f"[{name}] expected 'handoff' in a note field, got: {notes}"
        )
    return plan


# =============================================================================
# GROUP D — STACKING
# =============================================================================

def test_D1_stack_two_cubes():
    """Basic two-cube tower: green on red."""
    name  = "D1_StackTwoCubes"
    cubes = [make_cube("red", 0.5, 0.0), make_cube("green", 0.48, 0.03)]
    plan  = send_command("stack green cube on top of red cube", cubes)
    assert_plan_valid(plan, name)
    assert_no_same_arm_same_group(plan, name)
    assert_action_present(plan, "stack", name)
    stacks = [s for s in plan["steps"] if s["action"] == "stack"]
    assert any(s["cube"] == "green" and s["stack_onto"] == "red" for s in stacks), (
        f"[{name}] expected stack green onto red, got: {stacks}"
    )
    assert_stack_no_place_position(plan, name)
    assert_return_for_all_pickers(plan, name)
    return plan

def test_D2_stack_three_ordered():
    """Three-cube tower: order blue->red then yellow->blue must be respected."""
    name  = "D2_StackThreeOrdered"
    cubes = [make_cube("red", 0.5, 0.0), make_cube("blue", 0.48, 0.02),
             make_cube("yellow", 0.52, -0.02)]
    plan  = send_command("put blue on red, then yellow on blue", cubes)
    assert_plan_valid(plan, name)
    assert_no_same_arm_same_group(plan, name)
    assert_min_stack_steps(plan, 2, name)
    assert_stack_no_place_position(plan, name)
    assert_groups_ordered(plan, name)
    g = {(s["cube"], s.get("stack_onto")): s["execution_group"]
         for s in plan["steps"] if s["action"] == "stack"}
    g_blue   = g.get(("blue",   "red"))
    g_yellow = g.get(("yellow", "blue"))
    if g_blue and g_yellow:
        assert g_blue < g_yellow, (
            f"[{name}] blue-on-red (g={g_blue}) must precede yellow-on-blue (g={g_yellow})"
        )
    return plan

def test_D3_stack_uses_multiple_arms():
    """A four-cube tower should spread work across >=2 arms."""
    name  = "D3_StackMultipleArms"
    cubes = [make_cube("red",    0.5,  0.0),  make_cube("blue",   0.49, 0.02),
             make_cube("green",  0.51,-0.02), make_cube("yellow", 0.47, 0.03)]
    plan  = send_command("stack all 4 cubes into a tower", cubes)
    assert_plan_valid(plan, name)
    assert_no_same_arm_same_group(plan, name)
    assert_min_stack_steps(plan, 3, name)
    assert_min_arms_used(plan, 2, name)
    assert_stack_no_place_position(plan, name)
    assert_groups_ordered(plan, name)
    return plan


# =============================================================================
# GROUP E — PARALLELISM
# =============================================================================

def test_E1_parallel_two_cubes_opposite_quadrants():
    """Two cubes in opposite quadrants should use different arms."""
    name  = "E1_ParallelOppositeQuadrants"
    cubes = [make_cube("red", 0.9, 0.45), make_cube("blue", 0.1, -0.45)]
    plan  = send_command(
        "move red cube to [0.85, 0.5, 0.025] and blue cube to [0.1, -0.5, 0.025]", cubes)
    assert_plan_valid(plan, name)
    assert_no_same_arm_same_group(plan, name)
    assert_destinations_reachable(plan, name)
    assert_min_arms_used(plan, 2, name)
    assert_return_for_all_pickers(plan, name)
    return plan

def test_E2_parallel_four_cubes_all_arms():
    """Four cubes, one per quadrant — all arms should participate."""
    name  = "E2_ParallelFourArms"
    cubes = [make_cube("red",    0.9,  0.45),  make_cube("blue",   0.08, 0.48),
             make_cube("green",  0.08,-0.48),  make_cube("yellow", 0.9, -0.45)]
    plan  = send_command(
        "move each cube 0.1m toward the centre of the workspace", cubes)
    assert_plan_valid(plan, name)
    assert_no_same_arm_same_group(plan, name)
    assert_destinations_reachable(plan, name)
    assert_min_arms_used(plan, 3, name)
    assert_groups_ordered(plan, name)
    return plan


# =============================================================================
# GROUP F — PLAN STRUCTURE & ROBUSTNESS
# =============================================================================

def test_F1_response_is_clean_json():
    """Server must return raw JSON with no markdown fences."""
    name  = "F1_CleanJSON"
    cubes = [make_cube("red", 0.5, 0.0)]
    plan  = send_command("move red cube to its right", cubes)
    assert isinstance(plan, dict), f"[{name}] response is not a dict"
    assert "steps"    in plan,     f"[{name}] missing 'steps'"
    assert "analysis" in plan,     f"[{name}] missing 'analysis'"
    return plan

def test_F2_groups_monotonically_ordered():
    """execution_group values must be monotonically non-decreasing."""
    name  = "F2_GroupsOrdered"
    cubes = [make_cube("red", 0.5, 0.0), make_cube("blue", 0.4, 0.1)]
    plan  = send_command(
        "move red to [0.6, 0.1, 0.025] and blue to [0.3, -0.1, 0.025]", cubes)
    assert_plan_valid(plan, name)
    assert_groups_ordered(plan, name)
    assert all(s["execution_group"] >= 1 for s in plan["steps"]), (
        f"[{name}] group numbers must be >=1"
    )
    return plan

def test_F3_return_to_base_always_present():
    """Every arm that picks must also return to base."""
    name  = "F3_ReturnToBasePresent"
    cubes = [make_cube("red", 0.5, 0.0)]
    plan  = send_command("move red cube to [0.6, 0.1, 0.025]", cubes)
    assert_plan_valid(plan, name)
    assert_return_for_all_pickers(plan, name)
    return plan

def test_F4_unreachable_cube_flagged():
    """A cube at [5.0, 5.0] must be noted as unreachable in the analysis."""
    name  = "F4_UnreachableCubeFlagged"
    cubes = [make_cube("red", 0.5, 0.0), make_cube("blue", 5.0, 5.0)]
    plan  = send_command("move all cubes to center [0.5, 0.0, 0.025]", cubes)
    assert isinstance(plan, dict), f"[{name}] response not a dict"
    text    = plan.get("analysis", "") + str(plan.get("error", ""))
    flagged = any(kw in text.upper() for kw in ("NO ARM", "UNREACHABLE", "TOO FAR"))
    assert flagged or "error" in plan, (
        f"[{name}] expected unreachable cube flagged in analysis"
    )
    return plan

def test_F5_empty_cube_list_graceful():
    """Server must not crash on zero cubes."""
    name = "F5_EmptyCubeList"
    plan = send_command("move all cubes to center", [])
    assert isinstance(plan, dict), f"[{name}] expected dict"
    assert "steps" in plan or "error" in plan, f"[{name}] unexpected shape: {plan}"
    return plan

def test_F6_analysis_field_non_empty():
    """The analysis field must contain actual reasoning (>50 chars)."""
    name  = "F6_AnalysisNonEmpty"
    cubes = [make_cube("red", 0.5, 0.0)]
    plan  = send_command("move red cube to arm1's back", cubes)
    assert_plan_valid(plan, name)
    analysis = plan.get("analysis", "").strip()
    assert len(analysis) > 50, (
        f"[{name}] analysis too short ({len(analysis)} chars)"
    )
    return plan

def test_F7_all_arms_used_large_scene():
    """With 10 cubes spread across all quadrants, >=3 arms must participate."""
    name  = "F7_AllArmsUsedLargeScene"
    cubes = [
        make_cube("red",     0.9,  0.45), make_cube("blue",    0.85, 0.40),
        make_cube("green",   0.08, 0.48), make_cube("yellow",  0.10, 0.45),
        make_cube("orange",  0.08,-0.48), make_cube("purple",  0.10,-0.45),
        make_cube("pink",    0.9, -0.45), make_cube("cyan",    0.85,-0.40),
        make_cube("magenta", 0.5,  0.05), make_cube("lime",    0.5, -0.05),
    ]
    plan = send_command("move all cubes 0.05m toward the workspace centre", cubes)
    assert_plan_valid(plan, name)
    assert_no_same_arm_same_group(plan, name)
    assert_destinations_reachable(plan, name)
    assert_min_arms_used(plan, 3, name)
    assert_groups_ordered(plan, name)
    return plan


# =============================================================================
# REGISTRY
# =============================================================================

ALL_TESTS = [
    ("A1_StackNamedCubesAtCentre",   test_A1_stack_named_cubes_at_centre),
    ("A2_MoveArm2ReachableToFront",  test_A2_move_arm2_reachable_to_front),
    ("A3_PassYellowArm1ToArm3",      test_A3_pass_yellow_arm1_to_arm3),
    ("A4_Arrange2x2Grid",            test_A4_arrange_2x2_grid),
    ("A5_Stack5CubesAllArms",        test_A5_stack_5_cubes_all_arms),
    ("B1_SingleMoveArm1",            test_B1_single_move_arm1),
    ("B2_SingleMoveArm3",            test_B2_single_move_arm3),
    ("B3_DirectionalOffsetFront",    test_B3_directional_offset_front),
    ("B4_DirectionalOffsetRight",    test_B4_directional_offset_right),
    ("B5_ReturnHomePositions",       test_B5_return_home_positions),
    ("C1_HandoffArm2ToArm4",         test_C1_handoff_arm2_to_arm4),
    ("C2_HandoffArm1ToArm2",         test_C2_handoff_arm1_to_arm2),
    ("C3_HandoffArm3ToArm1",         test_C3_handoff_arm3_to_arm1),
    ("C4_HandoffNotePresent",        test_C4_handoff_note_present),
    ("D1_StackTwoCubes",             test_D1_stack_two_cubes),
    ("D2_StackThreeOrdered",         test_D2_stack_three_ordered),
    ("D3_StackMultipleArms",         test_D3_stack_uses_multiple_arms),
    ("E1_ParallelOppositeQuadrants", test_E1_parallel_two_cubes_opposite_quadrants),
    ("E2_ParallelFourArms",          test_E2_parallel_four_cubes_all_arms),
    ("F1_CleanJSON",                 test_F1_response_is_clean_json),
    ("F2_GroupsOrdered",             test_F2_groups_monotonically_ordered),
    ("F3_ReturnToBasePresent",       test_F3_return_to_base_always_present),
    ("F4_UnreachableCubeFlagged",    test_F4_unreachable_cube_flagged),
    ("F5_EmptyCubeList",             test_F5_empty_cube_list_graceful),
    ("F6_AnalysisNonEmpty",          test_F6_analysis_field_non_empty),
    ("F7_AllArmsUsedLargeScene",     test_F7_all_arms_used_large_scene),
]

_TEST_NAME_ORDER = [k for k, _ in ALL_TESTS]

GROUP_HEADERS = {
    "A": "GROUP A — REPORT COMMANDS (section 4.1)",
    "B": "GROUP B — SINGLE-ARM OPERATIONS",
    "C": "GROUP C — HANDOFF SCENARIOS",
    "D": "GROUP D — STACKING",
    "E": "GROUP E — PARALLELISM",
    "F": "GROUP F — PLAN STRUCTURE & ROBUSTNESS",
}

# =============================================================================
# LATENCY TABLE
# =============================================================================

# Labels for the 5 report commands — used in the latency table
LATENCY_LABELS = {
    "A1_StackNamedCubesAtCentre":  "Stack red, blue, green at centre",
    "A2_MoveArm2ReachableToFront": "Move arm2-reachable cubes to arm2's front",
    "A3_PassYellowArm1ToArm3":     "Pass yellow cube from arm1 to arm3",
    "A4_Arrange2x2Grid":           "Arrange 4 closest cubes into 2x2 grid",
    "A5_Stack5CubesAllArms":       "Stack 5 cubes using all available arms",
}


def print_latency_table():
    if not LATENCY_LOG:
        return

    pass_set = set(TESTS_PASSED)
    fail_set = {n for n, _ in TESTS_FAILED}

    # ── only group A rows ────────────────────────────────────────────────
    a_rows = [
        r for r in LATENCY_LOG
        if r["trial"] <= len(_TEST_NAME_ORDER)
    ]
    if not a_rows:
        return

    W_num, W_name, W_res, W_step, W_lat = 2, 44, 6, 5, 8
    W = 2 + W_num + 2 + W_name + 2 + W_res + 2 + W_step + 2 + W_lat + 2

    def row(num, name, result, steps, lat):
        inner = (f"  {str(num).rjust(W_num)}  {str(name)[:W_name].ljust(W_name)}  "
                 f"{str(result).ljust(W_res)}  "
                 f"{(str(steps) if steps is not None else '-').rjust(W_step)}  "
                 f"{(f'{lat:.2f}s' if lat is not None else '       -').rjust(W_lat)}  ")
        return f"  |{inner}|"

    sep  = f"  +{'-'*(W-2)}+"
    head = f"  +{'='*(W-2)}+"

    print(f"\n{head}")
    print(f"  | {'PLANNING LATENCY TABLE — all tests':<{W-3}}|")
    print(head)
    print(row("#", "Command", "Result", "Steps", None).replace("       -", " Latency"))
    print(sep)

    latencies, step_counts = [], []
    for rec in a_rows:
        key    = _TEST_NAME_ORDER[rec["trial"] - 1]
        label  = LATENCY_LABELS.get(key, key.split("_", 1)[1].replace("_", " ") if "_" in key else key)
        result = "PASS" if key in pass_set else ("FAIL" if key in fail_set else "-")
        lat, steps = rec["latency"], rec["steps"]
        latencies.append(lat)
        step_counts.append(steps)
        print(row(rec["trial"], label, result, steps, lat))

    print(sep)
    mean_lat   = sum(latencies)   / len(latencies)
    mean_steps = sum(step_counts) / len(step_counts)
    min_lat, max_lat = min(latencies), max(latencies)
    print(row("-", "AVERAGE", "", f"{mean_steps:.1f}", mean_lat))
    print(head)

    n_pass  = len(TESTS_PASSED)
    n_total = n_pass + len(TESTS_FAILED)
    print(f"""
  {n_pass}/{n_total} tests passed. Planning latency averaged {mean_lat:.2f} s
  across all {len(latencies)} trials (range: {min_lat:.2f}-{max_lat:.2f} s),
  with an average of {mean_steps:.1f} steps per plan, dominated by the
  Gemini API round-trip time.
""")

# =============================================================================
# MAIN
# =============================================================================

def main():
    verbose = "-v" in sys.argv
    filter_ = next((a for a in sys.argv[1:] if not a.startswith("-")), None)

    tests_to_run = [
        (name, fn) for name, fn in ALL_TESTS
        if filter_ is None or filter_.lower() in name.lower()
    ]
    if not tests_to_run:
        print(f"No tests matched '{filter_}'.")
        sys.exit(1)

    print(f"\n{'='*62}")
    print(f"  Integration Test Suite -- {len(tests_to_run)} tests")
    print(f"  Server: {SERVER_SCRIPT} | {SERVER_HOST}:{SERVER_PORT}")
    print(f"{'='*62}")

    print("\n  Starting server...")
    start_server()
    print("  Server ready.\n")

    last_group = None
    for name, fn in tests_to_run:
        g = name[0]
        if g != last_group and g in GROUP_HEADERS:
            print(f"\n  -- {GROUP_HEADERS[g]} --")
            last_group = g
        run_test(name, fn, verbose=verbose)

    stop_server()

    print(f"\n{'='*62}")
    print(f"  RESULTS: {len(TESTS_PASSED)}/{len(tests_to_run)} passed, "
          f"{len(TESTS_FAILED)} failed")
    if TESTS_FAILED:
        print("\n  FAILURES:")
        for name, err in TESTS_FAILED:
            print(f"    x {name}")
            print(f"      {err}")
    print(f"{'='*62}")

    print_latency_table()
    sys.exit(0 if not TESTS_FAILED else 1)


if __name__ == "__main__":
    main()