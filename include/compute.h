#ifndef COMPUTE_H
#define COMPUTE_H

/* Global decomposition parameters (set in src/main.c) */
extern int ntx, nty;
extern int sx, ex, sy, ey;

void initialization(double **pu, double **pu_new, double **pu_exact);
void compute(double *u, double *u_new);
void output_results(double *u, double *u_exact);
void cleanup_compute(void);

#endif
