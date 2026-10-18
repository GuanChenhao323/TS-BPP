"""KSP data generation (KSP v4 section d): EC recovery demos, B2 detour demos,
constrained-executor feasibility labels. See README.md in this directory.

Pure-numpy modules (unit-tested anywhere): constants, schedules, predicates,
envelope, feasibility_sidecar, integration, env_wrapper, recorder (array layout),
raw_io.ec_span, publish (manifest builders), runner (scope, probe report),
generated_time_contract (needs tsbpp on PYTHONPATH).
Server-only (LIBERO/robosuite/mujoco/h5py): planner, runner.run_task/run_pool,
raw_io.RawTaskWriter, publish.publish_task.
"""
