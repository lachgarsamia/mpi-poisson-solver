#include <stdlib.h>
#include <stdio.h>

#include "compute.h"

/* Right-hand side */
static double *f;
static double coef[3];

/*
 * u dimensions (with halo):
 *   rows    = ex - sx + 3
 *   columns = ey - sy + 3
 */
#define IDX(i, j) (((i) - (sx - 1)) * (ey - sy + 3) + (j) - (sy - 1))

void initialization(double **pu, double **pu_new, double **pu_exact) {
    double hx, hy;
    int iterx, itery;
    double x, y;

    *pu = calloc((size_t)(ex - sx + 3) * (size_t)(ey - sy + 3), sizeof(double));
    *pu_new = calloc((size_t)(ex - sx + 3) * (size_t)(ey - sy + 3), sizeof(double));
    *pu_exact = calloc((size_t)(ex - sx + 3) * (size_t)(ey - sy + 3), sizeof(double));
    f = calloc((size_t)(ex - sx + 3) * (size_t)(ey - sy + 3), sizeof(double));

    /* Grid spacing */
    hx = 1.0 / (ntx + 1.0);
    hy = 1.0 / (nty + 1.0);

    /* Compute coefficients */
    coef[0] = (0.5 * hx * hx * hy * hy) / (hx * hx + hy * hy);
    coef[1] = 1.0 / (hx * hx);
    coef[2] = 1.0 / (hy * hy);

    /* Initialize right-hand side and exact solution on local interior */
    for (iterx = sx; iterx <= ex; ++iterx) {
        for (itery = sy; itery <= ey; ++itery) {
            x = iterx * hx;
            y = itery * hy;
            f[IDX(iterx, itery)] = 2.0 * (x * x - x + y * y - y);
            (*pu_exact)[IDX(iterx, itery)] = x * y * (x - 1.0) * (y - 1.0);
        }
    }
}

/* Compute solution u_new at iteration n+1 for local interior */
void compute(double *u, double *u_new) {
    int iterx, itery;

    for (iterx = sx; iterx <= ex; ++iterx) {
        for (itery = sy; itery <= ey; ++itery) {
            u_new[IDX(iterx, itery)] =
                coef[0] *
                (coef[1] * (u[IDX(iterx + 1, itery)] + u[IDX(iterx - 1, itery)]) +
                 coef[2] * (u[IDX(iterx, itery + 1)] + u[IDX(iterx, itery - 1)]) -
                 f[IDX(iterx, itery)]);
        }
    }
}

void output_results(double *u, double *u_exact) {
    int itery;

    printf("Exact solution u_exact - Computed solution u\n");
    for (itery = sy; itery <= ey; ++itery) {
        printf("%12.5e - %12.5e\n", u_exact[IDX(1, itery)], u[IDX(1, itery)]);
    }
}

void cleanup_compute(void) {
    free(f);
    f = NULL;
}
