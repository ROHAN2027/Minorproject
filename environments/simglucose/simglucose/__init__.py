from gym.envs.registration import register, registry

if 'simglucose-v0' not in registry.env_specs:
    register(
        id='simglucose-v0',
        entry_point='simglucose.envs:T1DSimEnv',
    )
