import torch
import torch.distributed as dist

dist.init_process_group(backend="tpu_dist")
try:
    assert dist.get_world_size() == 4
    rank = dist.get_rank()
    a = torch.full((128, 128), rank + 1, dtype=torch.bfloat16, device="tpu")
    b = a @ torch.ones_like(a)
    assert (b.cpu() == (rank + 1) * 128).all()
    dist.all_reduce(b)
    assert (b.cpu() == 1280).all()
    print(f"rank {rank} on {b.device}: BF16 matrix multiplication and all-reduce passed")
finally:
    dist.destroy_process_group()
