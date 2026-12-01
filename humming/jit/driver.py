from types import SimpleNamespace

import torch

if torch.version.hip is None:
    import cuda.bindings.driver as driver
else:
    from humming.jit.hip import LaunchConfig, launch_template

    driver = SimpleNamespace(CUlaunchConfig=LaunchConfig, cuLaunchKernelEx=launch_template)
