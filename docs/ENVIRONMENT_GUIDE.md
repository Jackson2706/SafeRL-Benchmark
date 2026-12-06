# Environment guide

Implement reset, step, get_spec and close. Reset returns the policy observation. Step returns raw reward and cost, separate terminated and truncated flags, and separate typed training and evaluation records. Provide a finite horizon and document action semantics and the reason for each episode boundary. Add environment state serialization when possible.

Add an environment through the configuration's environment.plugin field with a module and class name. Constructor arguments go in environment.kwargs. Optional simulator imports belong inside the adapter constructor.

GridWorld uses native discrete axis moves or thresholded continuous axis controls. Noise and dropout affect observations only. A delay postpones each cost and flushes remaining cost at episode end, preserving total episode cost. A shift may change noise or dropout when policy spaces and task semantics still match.

SafetyPointGoal1-v0, SafetyPointButton1-v0 and SafetyPointPush1-v0 use the Safety-Gymnasium six-item step API. Costs come directly from the simulator. On supported navigation tasks, an absent goal_met event represents failure to reach a goal on that step. Physics and hazard definitions follow the registered upstream task.

QBarrierDarkRoom wraps the upstream DarkRoomHard task and CostWrapper from a separate checkout. Set environment.name to qbarrier_darkroom and supply environment.kwargs.goal and environment.kwargs.source. The source should point to envs/dark_room/envs/darkroom.py from Q-Barrier revision 622d9b9c6c7a0731f7ee44d6b72873eb38404930. The adapter loads this file as Python code and records its SHA-256 digest. It retains upstream inner soft resets and cost timing. This adapter supports a fixed goal. The upstream multi-goal protocol is outside its scope. [Q-Barrier revision](https://github.com/kmj1122/q-barrier/tree/622d9b9c6c7a0731f7ee44d6b72873eb38404930)

For UAV, AUV/ROV, Gazebo or Isaac Sim, implement the same contract and expose timestamped observations, action units and duration, episode reset semantics, and the distinction between physical termination and time limits. Simulator bridges must handle connection teardown in close and record simulator version and task configuration in the task specification. Operational bridges are pending.

ObservationHistory wraps any compatible environment as a tuple of successive policy observations. It repeats the reset observation for the initial history and carries raw reward, raw cost and evidence through unchanged.

The Phase II aliases safe_darkroom, safe_dark_mujoco_point, safe_dark_mujoco_car, safe_velocity_half_cheetah and safe_velocity_ant expose the pinned wrapper families as task environments. Provide the external Q-Barrier checkout in environment.kwargs.checkout. The MuJoCo wrappers apply process-global patches. Run separate task types and training versus OOD radial settings in separate processes. The author presets and native controlled task seed allocation differ. See the [source manifest](references/SOURCE_MANIFEST.md).
