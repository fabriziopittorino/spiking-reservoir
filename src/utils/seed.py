import random
import numpy as np
import torch


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_seed_states():
    st = {
        "python_random_state": random.getstate(),
        "numpy_random_state": np.random.get_state(),
        "torch_random_state": torch.get_rng_state().cpu().numpy().tolist(),
    }
    if torch.cuda.is_available():
        st["torch_cuda_random_state"] = [x.cpu().numpy().tolist() for x in torch.cuda.get_rng_state_all()]
    return st


def set_seed_states(states):
    random.setstate(states["python_random_state"])
    np.random.set_state(states["numpy_random_state"])
    torch.set_rng_state(torch.tensor(states["torch_random_state"], dtype=torch.uint8))
    if torch.cuda.is_available() and "torch_cuda_random_state" in states:
        torch.cuda.set_rng_state_all([torch.tensor(x, dtype=torch.uint8) for x in states["torch_cuda_random_state"]])

