"""FR3 simulation registration; importing opens no model or devices."""

from gymnasium.envs.registration import register, registry

if 'NubelaXSim-v0' not in registry:
    register(id='NubelaXSim-v0', entry_point='nubelax_sim.insertion_env:NubelaXSimEnv')
