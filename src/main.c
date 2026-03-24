#include <mpi.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "compute.h"

/* Defined in compute.h as extern and used by compute.c */
int ntx = 0, nty = 0;
int sx = 0, ex = -1, sy = 0, ey = -1;

#define MPI_CHECK(call)                                                                 \
    do {                                                                                \
        int _err = (call);                                                              \
        if (_err != MPI_SUCCESS) {                                                      \
            char errstr[MPI_MAX_ERROR_STRING];                                          \
            int len = 0;                                                                \
            MPI_Error_string(_err, errstr, &len);                                       \
            fprintf(stderr, "MPI error at %s:%d: %.*s\n", __FILE__, __LINE__, len, errstr); \
            MPI_Abort(MPI_COMM_WORLD, _err);                                            \
        }                                                                               \
    } while (0)

typedef struct {
    int start;
    int end;
    int count;
} BlockRange;

/* 1D block decomposition of [1..n] over dims processes */
static BlockRange decompose_1d(int n, int coord, int dims) {
    BlockRange r;
    const int base = n / dims;
    const int rem = n % dims;

    r.count = base + (coord < rem ? 1 : 0);
    r.start = coord * base + (coord < rem ? coord : rem) + 1;
    r.end = r.start + r.count - 1;
    return r;
}

#define IDX_LOCAL(i, j, ld, sy0) (((i) - (sx - 1)) * (ld) + ((j) - ((sy0) - 1)))

static double compute_local_residual_sq(const double *u, const double *u_new, int ld) {
    double local = 0.0;

    for (int i = sx; i <= ex; ++i) {
        for (int j = sy; j <= ey; ++j) {
            const int id = IDX_LOCAL(i, j, ld, sy);
            const double d = u_new[id] - u[id];
            local += d * d;
        }
    }

    return local;
}

static double compute_local_max_error(const double *u, const double *u_exact, int ld) {
    double local_max = 0.0;

    for (int i = sx; i <= ex; ++i) {
        for (int j = sy; j <= ey; ++j) {
            const int id = IDX_LOCAL(i, j, ld, sy);
            const double e = fabs(u[id] - u_exact[id]);
            if (e > local_max) {
                local_max = e;
            }
        }
    }

    return local_max;
}

int main(int argc, char **argv) {
    MPI_CHECK(MPI_Init(&argc, &argv));

    int rank = 0, size = 1;
    MPI_CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
    MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &size));

    int max_iter = 20000;
    double tol = 1.0e-6;

    /* CLI: ./poisson_mpi ntx nty [max_iter [tol]] */
    ntx = 256;
    nty = 256;

    if (argc >= 3) {
        ntx = atoi(argv[1]);
        nty = atoi(argv[2]);
    }
    if (argc >= 4) {
        max_iter = atoi(argv[3]);
    }
    if (argc >= 5) {
        tol = atof(argv[4]);
    }

    if (ntx <= 0 || nty <= 0 || max_iter <= 0 || tol <= 0.0) {
        if (rank == 0) {
            fprintf(stderr, "Usage: %s [ntx nty [max_iter [tol]]]\n", argv[0]);
        }
        MPI_CHECK(MPI_Finalize());
        return EXIT_FAILURE;
    }

    int dims[2] = {0, 0};
    int periods[2] = {0, 0};
    MPI_Comm cart_comm;

    MPI_Dims_create(size, 2, dims);

    if (dims[0] > ntx || dims[1] > nty) {
        if (rank == 0) {
            fprintf(stderr,
                    "Invalid decomposition: process grid (%d,%d) larger than domain (%d,%d).\n",
                    dims[0], dims[1], ntx, nty);
        }
        MPI_CHECK(MPI_Finalize());
        return EXIT_FAILURE;
    }

    MPI_CHECK(MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &cart_comm));

    int coords[2] = {0, 0};
    MPI_CHECK(MPI_Cart_coords(cart_comm, rank, 2, coords));

    BlockRange bx = decompose_1d(ntx, coords[0], dims[0]);
    BlockRange by = decompose_1d(nty, coords[1], dims[1]);

    sx = bx.start;
    ex = bx.end;
    sy = by.start;
    ey = by.end;

    int north, south, west, east;
    MPI_CHECK(MPI_Cart_shift(cart_comm, 0, 1, &north, &south));
    MPI_CHECK(MPI_Cart_shift(cart_comm, 1, 1, &west, &east));

    double *u = NULL;
    double *u_new = NULL;
    double *u_exact = NULL;
    initialization(&u, &u_new, &u_exact);

    if (!u || !u_new || !u_exact) {
        fprintf(stderr, "Rank %d: memory allocation failed in initialization\n", rank);
        cleanup_compute();
        free(u);
        free(u_new);
        free(u_exact);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    const int ld = ey - sy + 3;
    const int local_nx = ex - sx + 1;
    const int local_ny = ey - sy + 1;

    MPI_Datatype col_type;
    MPI_CHECK(MPI_Type_vector(local_nx, 1, ld, MPI_DOUBLE, &col_type));
    MPI_CHECK(MPI_Type_commit(&col_type));

    if (rank == 0) {
        printf("2D Poisson with Jacobi (MPI)\n");
        printf("Global domain: ntx=%d nty=%d\n", ntx, nty);
        printf("Process grid : %d x %d\n", dims[0], dims[1]);
        printf("Tolerance    : %.3e\n", tol);
        printf("Max iters    : %d\n", max_iter);
    }

    MPI_CHECK(MPI_Barrier(cart_comm));
    const double t0 = MPI_Wtime();

    double global_residual = INFINITY;
    int iter = 0;

    while (iter < max_iter && global_residual > tol) {
        /* Exchange North/South rows */
        MPI_CHECK(MPI_Sendrecv(
            &u[IDX_LOCAL(sx, sy, ld, sy)], local_ny, MPI_DOUBLE, north, 100,
            &u[IDX_LOCAL(ex + 1, sy, ld, sy)], local_ny, MPI_DOUBLE, south, 100,
            cart_comm, MPI_STATUS_IGNORE));

        MPI_CHECK(MPI_Sendrecv(
            &u[IDX_LOCAL(ex, sy, ld, sy)], local_ny, MPI_DOUBLE, south, 101,
            &u[IDX_LOCAL(sx - 1, sy, ld, sy)], local_ny, MPI_DOUBLE, north, 101,
            cart_comm, MPI_STATUS_IGNORE));

        /* Exchange West/East columns */
        MPI_CHECK(MPI_Sendrecv(
            &u[IDX_LOCAL(sx, sy, ld, sy)], 1, col_type, west, 200,
            &u[IDX_LOCAL(sx, ey + 1, ld, sy)], 1, col_type, east, 200,
            cart_comm, MPI_STATUS_IGNORE));

        MPI_CHECK(MPI_Sendrecv(
            &u[IDX_LOCAL(sx, ey, ld, sy)], 1, col_type, east, 201,
            &u[IDX_LOCAL(sx, sy - 1, ld, sy)], 1, col_type, west, 201,
            cart_comm, MPI_STATUS_IGNORE));

        compute(u, u_new);

        double local_residual_sq = compute_local_residual_sq(u, u_new, ld);
        double global_residual_sq = 0.0;
        MPI_CHECK(MPI_Allreduce(&local_residual_sq, &global_residual_sq, 1,
                                MPI_DOUBLE, MPI_SUM, cart_comm));

        global_residual = sqrt(global_residual_sq / ((double)ntx * (double)nty));

        double *tmp = u;
        u = u_new;
        u_new = tmp;
        ++iter;
    }

    MPI_CHECK(MPI_Barrier(cart_comm));
    const double elapsed = MPI_Wtime() - t0;

    double local_max_error = compute_local_max_error(u, u_exact, ld);
    double global_max_error = 0.0;
    MPI_CHECK(MPI_Allreduce(&local_max_error, &global_max_error, 1,
                            MPI_DOUBLE, MPI_MAX, cart_comm));

    if (rank == 0) {
        printf("Converged in %d iterations\n", iter);
        printf("Final residual: %.8e\n", global_residual);
        printf("Max error vs exact solution: %.8e\n", global_max_error);
        printf("Execution time (s): %.6f\n", elapsed);
        printf("RESULT,size=%d,ntx=%d,nty=%d,iters=%d,time=%.9f,residual=%.9e,maxerr=%.9e\n",
               size, ntx, nty, iter, elapsed, global_residual, global_max_error);
    }

    MPI_CHECK(MPI_Type_free(&col_type));
    cleanup_compute();
    free(u);
    free(u_new);
    free(u_exact);

    MPI_CHECK(MPI_Comm_free(&cart_comm));
    MPI_CHECK(MPI_Finalize());
    return EXIT_SUCCESS;
}
