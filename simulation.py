from isaacsim import SimulationApp
simulation_app = SimulationApp({"headless": False})

import numpy as np
import socket
import json
import time

from isaacsim.core.api.world import World
from isaacsim.core.api.objects import DynamicCuboid
from isaacsim.robot.manipulators.examples.franka import Franka
from isaacsim.robot.manipulators.examples.franka.controllers import PickPlaceController

# ═══════════════════════════════════════════
# TCP CLIENT
# ═══════════════════════════════════════════
HOST = "127.0.0.1"
PORT = 65433
sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
sock.connect((HOST, PORT))
print("Connected to Gemini Planner Server")

# ═══════════════════════════════════════════
# WORLD SETUP
# ═══════════════════════════════════════════
world = World(stage_units_in_meters=1.0)
world.scene.add_default_ground_plane()

ARM_CONFIGS = {
    "arm1": {"position": np.array([1.0,  0.5, 0.0]), "prim": "/World/Franka1", "home": [1.2,  0.6, 0.4]},
    "arm2": {"position": np.array([0.0,  0.5, 0.0]), "prim": "/World/Franka2", "home": [-0.2, 0.6, 0.4]},
    "arm3": {"position": np.array([0.0, -0.5, 0.0]), "prim": "/World/Franka3", "home": [-0.2,-0.6, 0.4]},
    "arm4": {"position": np.array([1.0, -0.5, 0.0]), "prim": "/World/Franka4", "home": [1.2, -0.6, 0.4]},
}
REACH_RADIUS = 0.75
CONTROLLER_RELEASE_OFFSET = 0.05

arms = {}
controllers = {}
for arm_id, cfg in ARM_CONFIGS.items():
    robot = world.scene.add(Franka(prim_path=cfg["prim"], name=arm_id, position=cfg["position"]))
    ctrl  = PickPlaceController(name=f"{arm_id}_ctrl", gripper=robot.gripper, robot_articulation=robot)
    arms[arm_id]        = robot
    controllers[arm_id] = ctrl

# ═══════════════════════════════════════════
# CUBES
# ═══════════════════════════════════════════
CUBE_COLORS = {
    "red":     [1.0, 0.0, 0.0], "blue":    [0.0, 0.0, 1.0],
    "green":   [0.0, 1.0, 0.0], "yellow":  [1.0, 1.0, 0.0],
    "orange":  [1.0, 0.5, 0.0], "purple":  [0.5, 0.0, 0.5],
    "pink":    [1.0, 0.4, 0.7], "cyan":    [0.0, 1.0, 1.0],
    "magenta": [1.0, 0.0, 1.0], "lime":    [0.5, 1.0, 0.0],
}
CUBE_SIZE    = 0.05
MIN_SPACING  = 0.15
MIN_DIST_ARM = 0.3

arm_bases_2d = [cfg["position"][:2] for cfg in ARM_CONFIGS.values()]
np.random.seed()
spawn_positions = []

for i in range(len(CUBE_COLORS)):
    placed = False
    for _ in range(500):
        x = np.random.uniform(-0.3, 1.3)
        y = np.random.uniform(-0.7, 0.7)
        p = np.array([x, y])
        if any(np.linalg.norm(p - e[:2]) < MIN_SPACING  for e in spawn_positions): continue
        if any(np.linalg.norm(p - ab)    < MIN_DIST_ARM  for ab in arm_bases_2d):  continue
        spawn_positions.append(np.array([x, y, 0.025]))
        placed = True
        break
    if not placed:
        spawn_positions.append(np.array([0.3 + (i % 4) * 0.2, -0.3 + (i // 4) * 0.2, 0.025]))

for (color, rgb), pos in zip(CUBE_COLORS.items(), spawn_positions):
    world.scene.add(DynamicCuboid(
        prim_path=f"/World/{color}_cube", name=f"{color}_cube",
        position=pos, size=CUBE_SIZE, color=np.array(rgb),
    ))

# ═══════════════════════════════════════════
# INIT
# ═══════════════════════════════════════════
world.reset()
world.play()
for arm in arms.values():
    arm.gripper.open()
for _ in range(40):
    world.step(render=True)
print("World ready")

# ═══════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════
def get_cube_pos(name):
    obj = world.scene.get_object(f"{name}_cube")
    pos, _ = obj.get_world_pose()
    return np.array(pos)

def get_world_state():
    return {
        "arms":  [{"id": k, "base_position": v["position"].tolist(), "reach_radius": REACH_RADIUS}
                  for k, v in ARM_CONFIGS.items()],
        "cubes": [{"name": c, "position": get_cube_pos(c).tolist()} for c in CUBE_COLORS],
        "cube_size": CUBE_SIZE,
    }

def sim_settle(n=25):
    for _ in range(n):
        if simulation_app.is_running():
            world.step(render=True)


# ═══════════════════════════════════════════
# TASK CLASSES
# ═══════════════════════════════════════════

class PickPlaceTask:
    """
    Pick a cube and place it at place_pos.

    Key design:
    - pick_pos snapped from live physics on first tick (after gripper open+settle).
    - pick_pos refreshed each tick for steps 0–49 (live re-targeting during approach).
    - place_pos Z clamped to minimum 0.025.
    - check_success: XY error < 4cm AND ΔZ < 5cm.
    - Retry up to MAX_RETRIES; gripper.open() before each retry.
    """
    def __init__(self, arm_id, cube_name, pick_pos, place_pos, label=""):
        self.arm_id      = arm_id
        self.cube_name   = cube_name
        self._pick_hint  = np.array(pick_pos)
        place            = np.array(place_pos)
        place[2]         = max(0.025, place[2])
        self.place_pos   = place
        self.pick_pos    = None
        self.robot       = arms[arm_id]
        self.ctrl        = controllers[arm_id]
        self._done       = False
        self.retry_count = 0
        self.MAX_RETRIES = 2
        self._reset()
        print(f"  [{arm_id}] PICK '{cube_name}' -> {np.round(place, 3)}"
              + (f" ({label})" if label else ""))

    @property
    def done(self): return self._done

    def _reset(self):
        self.ctrl.reset()
        self.pick_pos = None
        self.steps    = 0
        self.MAX      = 700
        self._done    = False
        self.t0       = time.time()

    def check_success(self):
        actual = get_cube_pos(self.cube_name)
        xy_err = np.linalg.norm(actual[:2] - self.place_pos[:2])
        z_err  = abs(actual[2] - self.place_pos[2])
        return xy_err < 0.04 and z_err < 0.05

    def tick(self):
        if self._done: return True
        if self.steps < 50:
            try:
                self.pick_pos = get_cube_pos(self.cube_name).copy()
            except Exception:
                if self.pick_pos is None:
                    self.pick_pos = self._pick_hint.copy()

        actions = self.ctrl.forward(
            picking_position=self.pick_pos,
            placing_position=self.place_pos,
            current_joint_positions=self.robot.get_joint_positions(),
        )
        if actions is not None:
            self.robot.apply_action(actions)
        self.steps += 1

        if self.ctrl.is_done() or self.steps >= self.MAX:
            if self.check_success():
                print(f"  [{self.arm_id}] SUCCESS '{self.cube_name}' "
                      f"({self.steps} steps, {time.time()-self.t0:.1f}s)")
                self._done = True
            elif self.retry_count < self.MAX_RETRIES:
                self.retry_count += 1
                print(f"  [{self.arm_id}] RETRY {self.retry_count}/{self.MAX_RETRIES}: '{self.cube_name}'")
                self.robot.gripper.open()
                self._reset()
            else:
                print(f"  [{self.arm_id}] GIVE UP '{self.cube_name}' after {self.retry_count} retries.")
                self._done = True
        return self._done


class StackTask:
    """
    Pick a cube and stack it onto stack_onto.

    Key design:
    - pick_pos snapped on first tick (lazy, same as PickPlaceTask).
    - place_pos ALSO computed lazily on first tick — this is the critical fix for
      true parallelism. If StackTask is in the same group as a ReturnTask, the
      ReturnTask's arm may still be moving when StackTask is built. Computing
      place_pos in __init__ would read an unstable top-cube position. Instead,
      we read it on the first tick() call, after the physics has had one step.
    - On retry, place_pos is recomputed fresh (base cube may have shifted).
    - check_success: cube is within 4cm XY of stack_onto AND above it by ≥ half a cube.
    - Retry up to MAX_RETRIES; gripper.open() before each retry.
    """
    def __init__(self, arm_id, cube_name, stack_onto, pick_pos):
        self.arm_id      = arm_id
        self.cube_name   = cube_name
        self.stack_onto  = stack_onto
        self._pick_hint  = np.array(pick_pos)
        self.robot       = arms[arm_id]
        self.ctrl        = controllers[arm_id]
        self._done       = False
        self.retry_count = 0
        self.MAX_RETRIES = 2
        self.place_pos   = None   # computed lazily on first tick
        self.pick_pos    = None   # snapped on first tick
        self._reset()
        print(f"  [{arm_id}] STACK '{cube_name}' onto '{stack_onto}' (place_z: lazy)")

    @property
    def done(self): return self._done

    def _reset(self):
        self.ctrl.reset()
        self.pick_pos = None
        self.steps    = 0
        self.MAX      = 700
        self._done    = False
        self.t0       = time.time()

    def _compute_place_pos(self):
        """Read live top-cube Z and compute target place position."""
        top = get_cube_pos(self.stack_onto)
        target_z = top[2] + CUBE_SIZE - CONTROLLER_RELEASE_OFFSET
        target_z = max(0.025, target_z)
        self.place_pos = np.array([top[0], top[1], target_z])
        print(f"  [{self.arm_id}] stack place_pos computed: {np.round(self.place_pos, 3)} "
              f"(top was z={top[2]:.3f})")

    def check_success(self):
        actual   = get_cube_pos(self.cube_name)
        onto_pos = get_cube_pos(self.stack_onto)
        xy_err   = np.linalg.norm(actual[:2] - onto_pos[:2])
        z_ok     = actual[2] > onto_pos[2] + CUBE_SIZE * 0.5
        return xy_err < 0.04 and z_ok

    def tick(self):
        if self._done: return True

        # Lazy init: compute place_pos and snap pick_pos on first tick
        if self.place_pos is None:
            self._compute_place_pos()

        if self.steps < 50:
            try:
                self.pick_pos = get_cube_pos(self.cube_name).copy()
            except Exception:
                if self.pick_pos is None:
                    self.pick_pos = self._pick_hint.copy()

        actions = self.ctrl.forward(
            picking_position=self.pick_pos,
            placing_position=self.place_pos,
            current_joint_positions=self.robot.get_joint_positions(),
        )
        if actions is not None:
            self.robot.apply_action(actions)
        self.steps += 1

        if self.ctrl.is_done() or self.steps >= self.MAX:
            if self.check_success():
                print(f"  [{self.arm_id}] SUCCESS stack '{self.cube_name}' onto '{self.stack_onto}' "
                      f"({self.steps} steps, {time.time()-self.t0:.1f}s)")
                self._done = True
            elif self.retry_count < self.MAX_RETRIES:
                self.retry_count += 1
                print(f"  [{self.arm_id}] RETRY {self.retry_count}/{self.MAX_RETRIES}: "
                      f"stack '{self.cube_name}'")
                self.robot.gripper.open()
                # Recompute place_pos — base cube may have shifted during failed attempt
                self._compute_place_pos()
                self._reset()
            else:
                print(f"  [{self.arm_id}] GIVE UP stack '{self.cube_name}' "
                      f"after {self.retry_count} retries.")
                self._done = True
        return self._done


class ReturnTask:
    """
    Move arm to its home hover position.
    Passes hover as both pick+place so controller doesn't plunge to the floor.
    No retry needed — if it times out, arm is close enough to home.
    """
    def __init__(self, arm_id, home_pos):
        self.arm_id = arm_id
        home        = np.array(home_pos)
        hover_z     = max(home[2], 0.4)
        self.hover  = np.array([home[0], home[1], hover_z])
        self.robot  = arms[arm_id]
        self.ctrl   = controllers[arm_id]
        self.ctrl.reset()
        self.robot.gripper.open()
        self.steps  = 0
        self.MAX    = 300
        self._done  = False
        self.t0     = time.time()
        print(f"  [{arm_id}] RETREAT -> {np.round(self.hover, 3)}")

    @property
    def done(self): return self._done

    def tick(self):
        if self._done: return True
        actions = self.ctrl.forward(
            picking_position=self.hover,
            placing_position=self.hover,
            current_joint_positions=self.robot.get_joint_positions(),
        )
        if actions is not None:
            self.robot.apply_action(actions)
        self.steps += 1
        if self.ctrl.is_done() or self.steps >= self.MAX:
            print(f"  [{self.arm_id}] HOME ({time.time()-self.t0:.1f}s)")
            self._done = True
        return self._done


# ═══════════════════════════════════════════
# GROUP EXECUTOR
# ═══════════════════════════════════════════

def build_task(step):
    a   = step["action"]
    arm = step["arm_id"]
    if a == "pick_place":
        return PickPlaceTask(arm, step["cube"], step["pick_position"],
                             step["place_position"], step.get("note", ""))
    elif a == "stack":
        return StackTask(arm, step["cube"], step["stack_onto"], step["pick_position"])
    elif a == "return_to_base":
        home = step.get("home_position", ARM_CONFIGS[arm]["home"])
        return ReturnTask(arm, home)
    else:
        print(f"  [WARN] unknown action '{a}'")
        return None


def execute_group(steps):
    """
    Run all steps in this group truly in parallel.

    True parallel execution:
    - Each arm has its own independent controller (PickPlaceController instance).
    - All tasks call tick() once per world.step() call — every arm receives joint
      commands in the same physics tick regardless of action type.
    - Mixed types (pick_place + stack, pick_place + return_to_base, etc.) all work
      as long as they are for DIFFERENT arms (enforced by the planner).

    Gripper handling:
    - Grippers for picking arms are opened BEFORE tasks are built, then 15 settle
      steps are run. This is critical: controllers must start from an open state.
    - ReturnTask opens its own gripper in __init__.
    - StackTask and PickPlaceTask snap pick_pos lazily on first tick() — AFTER
      the gripper settle steps — so they read fresh physics positions.
    """
    picking_arms = {
        s["arm_id"] for s in steps
        if s.get("action") in ("pick_place", "stack")
    }
    for arm_id in picking_arms:
        arms[arm_id].gripper.open()
    if picking_arms:
        for _ in range(15):
            if simulation_app.is_running():
                world.step(render=True)

    # Validate: warn if two steps for the same arm are in this group
    arm_counts = {}
    for s in steps:
        a = s.get("arm_id")
        if a:
            arm_counts[a] = arm_counts.get(a, 0) + 1
            if arm_counts[a] > 1:
                print(f"  [WARN] {a} has {arm_counts[a]} tasks in same group — "
                      f"second task will reset controller of first!")

    tasks = [t for t in (build_task(s) for s in steps) if t is not None]
    if not tasks:
        return

    print(f"  -- {len(tasks)} task(s) running in parallel "
          f"({', '.join(type(t).__name__ for t in tasks)}) --")

    # Parallel tick loop: all tasks advance one step per world.step()
    while simulation_app.is_running():
        for t in tasks:
            if not t.done:
                t.tick()
        world.step(render=True)
        if all(t.done for t in tasks):
            break

    sim_settle(25)


# ═══════════════════════════════════════════
# PLAN POST-PROCESSOR
# ═══════════════════════════════════════════

def prune_redundant_retreats(groups):
    """
    Remove return_to_base for an arm if that arm has future non-retreat work.
    Only the FINAL return_to_base per arm is kept.
    """
    sorted_gnums = sorted(groups.keys())

    arm_seq = {}
    for g in sorted_gnums:
        for step in groups[g]:
            arm = step.get("arm_id")
            if arm:
                arm_seq.setdefault(arm, []).append((g, step))

    to_remove = set()
    for arm, seq in arm_seq.items():
        for i, (g, step) in enumerate(seq):
            if step["action"] == "return_to_base":
                future_work = [(gg, ss) for gg, ss in seq[i+1:]
                               if ss["action"] != "return_to_base"]
                if future_work:
                    to_remove.add((g, arm))
                    print(f"  [PRUNE] redundant return_to_base for {arm} at group {g}")

    new_groups = {}
    for g in sorted_gnums:
        kept = [s for s in groups[g] if (g, s.get("arm_id")) not in to_remove]
        if kept:
            new_groups[g] = kept
    return new_groups


# ═══════════════════════════════════════════
# MAIN LOOP
# ═══════════════════════════════════════════

try:
    while simulation_app.is_running():
        world.step(render=True)
        world.pause()
        cmd = input("\nCommand (or 'exit'): ").strip()
        world.play()

        if cmd.lower() == "exit":
            break
        if not cmd:
            continue

        state   = get_world_state()
        payload = {**state, "command": cmd}

        print(f"\nSending to planner... cubes: {[c['name'] for c in state['cubes']]}")
        sock.sendall(json.dumps(payload).encode())

        chunks = []
        while True:
            chunk = sock.recv(65536)
            chunks.append(chunk)
            try:
                plan = json.loads(b"".join(chunks).decode())
                break
            except json.JSONDecodeError:
                continue

        if "error" in plan:
            print(f"Planner error: {plan['error']}")
            continue

        print("\n" + "=" * 55)
        print("ANALYSIS:", plan.get("analysis", ""))
        print("=" * 55)

        steps = plan.get("steps", [])
        if not steps:
            print("No steps.")
            continue

        groups = {}
        for step in steps:
            g = step.get("execution_group", 1)
            groups.setdefault(g, []).append(step)

        groups = prune_redundant_retreats(groups)

        print(f"\nPlan: {len(steps)} steps, {len(groups)} groups")
        for g in sorted(groups):
            print(f"  G{g}:")
            for s in groups[g]:
                onto = f" onto={s['stack_onto']}" if s.get("action") == "stack" else ""
                note = f" ({s['note']})"          if s.get("note")        else ""
                print(f"    {s['action']:14s} {s['arm_id']} {s.get('cube', '-')}{onto}{note}")

        t0 = time.time()
        for g in sorted(groups):
            print(f"\n>> GROUP {g}")
            execute_group(groups[g])
        print(f"\nDone in {time.time()-t0:.1f}s")

finally:
    sock.close()
    simulation_app.close()