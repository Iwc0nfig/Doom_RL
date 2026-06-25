import os
import torch



def setup_cuda_optimizations():
    # Reduce VRAM fragmentation — must be set BEFORE any torch.cuda call
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ["SDL_AUDIODRIVER"] = "dummy"

    # Use all available CPU cores for PyTorch operations (intra-op parallelism)

    n_cores = 2 
    torch.set_num_threads(n_cores)
    torch.set_num_interop_threads(n_cores)


    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"


    if torch.cuda.is_available():
        # Prefer faster matmul kernels (Ampere/Ada benefit)
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass
        # Enable optimizations for RTX Ada series
        torch.backends.cudnn.benchmark = True  # Optimize for consistent input sizes
        torch.backends.cudnn.deterministic = False  # Allow non-deterministic for speed
        torch.backends.cuda.matmul.allow_tf32 = True  # Use TF32 for faster training
        torch.backends.cudnn.allow_tf32 = True

        # Set memory allocation strategy for 20GB VRAM
        torch.cuda.empty_cache()

        print(f"CUDA optimizations enabled | CPU threads: {n_cores}")
        return "cuda"
    else:
        print(f"CUDA not available, using CPU | threads: {n_cores}")
        return "cpu"




#Manually set up based on the server that I would rent 
def setup_cuda_optimizations_for_server():
    # Kill audio subsystem — server has no sound, avoids PipeWire errors
    # and ~270ms latency per VizDoom game.init()
    os.environ["SDL_AUDIODRIVER"] = "dummy"

    # Limit math-library threads so they don't fight with 48 Doom processes
    # 48 envs on CPU + 12 threads for PyTorch ops + 4 for OS = 64 cores
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "2"
    os.environ["NUMEXPR_NUM_THREADS"] = "2"

    # Reduce VRAM fragmentation — must be set BEFORE any torch.cuda call
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    # PyTorch intra/inter-op threads — moderate count to avoid thrashing with envs
    n_cores = 4
    torch.set_num_threads(n_cores)
    torch.set_num_interop_threads(n_cores)

    if torch.cuda.is_available():
        # Prefer faster matmul kernels (Ampere/Ada/Blackwell benefit)
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass
        
        # Enable optimizations for RTX Ada/Blackwell series
        torch.backends.cudnn.benchmark = True       # Optimize for consistent input sizes
        torch.backends.cudnn.deterministic = False  # Allow non-deterministic for speed
        torch.backends.cuda.matmul.allow_tf32 = True # Use TF32 for faster training
        torch.backends.cudnn.allow_tf32 = True

        # Clean slate for memory allocation
        torch.cuda.empty_cache()

        print(f"CUDA optimizations enabled | CPU threads limited to: {n_cores}")
        return "cuda"
    else:
        print(f"CUDA not available, using CPU | threads limited to: {n_cores}")
        return "cpu"
