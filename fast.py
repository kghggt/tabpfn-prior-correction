"""Optional local GPU scheduling. Keep CUDA blocks cached between TabICL inferences."""
import torch
from tabicl._model.inference import InferenceManager
from runner import main

def free_memory(self):
    # Use actually free bytes, conservatively ignoring reusable cached blocks.
    return torch.cuda.mem_get_info(self.exe_device)[0] / 2**20

if __name__ == '__main__':
    InferenceManager.get_available_gpu_memory = free_memory
    main()
