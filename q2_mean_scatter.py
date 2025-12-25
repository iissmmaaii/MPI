from mpi4py import MPI
import numpy as np

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

N = 1000

if rank == 0:
    X = np.random.random(N).astype(np.float64)
else:
    X = None

base = N // size
rem = N % size
counts = np.array([base + (1 if r < rem else 0) for r in range(size)], dtype=np.int32)
displs = np.zeros(size, dtype=np.int32)
displs[1:] = np.cumsum(counts)[:-1]

local_n = int(counts[rank])
local_x = np.empty(local_n, dtype=np.float64)

t0 = MPI.Wtime()
comm.Scatterv([X, counts, displs, MPI.DOUBLE], local_x, root=0)
t1 = MPI.Wtime()

print(f"[Rank {rank}] received {local_n} elements: {local_x}")

local_sum = float(np.sum(local_x))
local_mean = local_sum / local_n
print(f"[Rank {rank}] local_mean={local_mean}")

t2 = MPI.Wtime()
total_sum = comm.reduce(local_sum, op=MPI.SUM, root=0)
total_n = comm.reduce(local_n, op=MPI.SUM, root=0)

sum_means = comm.reduce(local_mean, op=MPI.SUM, root=0)
t3 = MPI.Wtime()

scatter_time = t1 - t0
reduce_time = t3 - t2
max_scatter = comm.reduce(scatter_time, op=MPI.MAX, root=0)
max_reduce = comm.reduce(reduce_time, op=MPI.MAX, root=0)

if rank == 0:
    global_mean = total_sum / total_n
    mean_of_means = sum_means / size
    direct_mean = float(np.mean(X))
    print(f"counts={counts.tolist()}")
    print(f"direct_mean={direct_mean}")
    print(f"global_mean={global_mean}")
    print(f"mean_of_means={mean_of_means}")
    print(f"max_scatter_time={max_scatter}")
    print(f"max_reduce_time={max_reduce}")
