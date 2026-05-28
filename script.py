import numpy as np
from isaacsim.core.prims import SingleArticulation
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.core.api.world import World
import asyncio


# Controllable joints 
RightArmJoints = [
    "RIGHT_SHOULDER_X",
    "RIGHT_SHOULDER_Y",
    "RIGHT_SHOULDER_Z",
    "RIGHT_ELBOW_Y",
]

# Target joint positions
target = np.array([
    -0.2,   # RIGHT_SHOULDER_X
    -1.5,  # RIGHT_SHOULDER_Y
    0,   # RIGHT_SHOULDER_Z
    0,   # RIGHT_ELBOW_Y
])


async def robot_control_example():
    # ------------------------------------------------------------
    # Get or create World
    # ------------------------------------------------------------
    world = World.instance()
    if world is None:
        world = World()

    await world.initialize_simulation_context_async()

    # ------------------------------------------------------------
    # Create SingleArticulation wrapper
    # ------------------------------------------------------------
    prim_path = "/World/Alex/root_joint"
    robot = SingleArticulation(
        prim_path=prim_path,
        name="Alex"
    )

    await world.reset_async()

    robot.initialize()

    await world.play_async()

    # ------------------------------------------------------------
    # Print all DOFs so you can verify names
    # ------------------------------------------------------------
    print("\n=== Robot DOF names ===")
    for i, name in enumerate(robot.dof_names):
        print(f"{i}: {name}")

    # ------------------------------------------------------------
    # Convert your joint names to joint indices
    # ------------------------------------------------------------
    right_arm_indices = np.array(
        [robot.dof_names.index(name) for name in RightArmJoints],
        dtype=np.int32
    )

    print("\n=== Right arm joint mapping ===")
    for idx, name in zip(right_arm_indices, RightArmJoints):
        print(f"{idx}: {name}")

    print("\nTarget:")
    print(target)

    #Update positions in stepped manner
    numSteps = 120
    timestep = 0.1/numSteps

    for step in range(numSteps):
        #print(step)
        interpolated_target = (
            target * (1/numSteps) * (step+1)
        )

        #print(interpolated_target)

        action = ArticulationAction(joint_positions=interpolated_target, joint_indices=right_arm_indices)

        robot.apply_action(action)
        await asyncio.sleep(timestep)

    await asyncio.sleep(5)


    # ------------------------------------------------------------
    # Print final joint positions
    # ------------------------------------------------------------
    current_positions = robot.get_joint_positions()

    print("\n=== Final right arm joint positions ===")
    for idx, name in zip(right_arm_indices, RightArmJoints):
        print(f"{name}: {current_positions[idx]:.3f}")

    world.pause()


asyncio.ensure_future(robot_control_example())