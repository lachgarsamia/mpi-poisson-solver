# TP7 - 2D Poisson Solver with MPI (Jacobi)

This folder contains a full MPI implementation of the 2D Poisson equation solved by the Jacobi iterative method, using a 2D Cartesian process topology.

## Features

- 2D decomposition with `MPI_Dims_create`
- Cartesian communicator with `MPI_Cart_create`
- Neighbor discovery with `MPI_Cart_shift`
- Halo exchange (N/S/E/W) with `MPI_Sendrecv`
- Column exchange with `MPI_Type_vector`
- Global convergence with `MPI_Allreduce`
- Dirichlet boundary condition: `u=0`

## Build

```bash
cd TP7_MPI_Poisson
make
```

Equivalent direct command:

```bash
mpicc -O2 -Wall -Wextra -Wpedantic -std=c11 -Iinclude src/main.c src/compute.c -lm -o poisson_mpi
```

## Run

```bash
mpirun -n 4 ./poisson_mpi 64 64 20000 1e-6
```

Arguments:

```text
./poisson_mpi [ntx nty [max_iter [tol]]]
```

Defaults: `ntx=256`, `nty=256`, `max_iter=20000`, `tol=1e-6`.

## Report

The LaTeX report is in:

- `report/main.tex`

Compile with:

```bash
cd report
pdflatex main.tex
pdflatex main.tex
```
