// HR1152 GH-C native driver for xauusd-beast-c.c (paper/backtest only).
// Usage: ./xauusd_beast <bars.csv> <comm> <volMult> <kalRho> <calLen>
// CSV columns: ts(unix sec),o,h,l,c,v  (GC=F 60m proxy bars, no header).
#include <stdio.h>
#include <stdlib.h>

int run_strat(const double* o, const double* h, const double* l, const double* c,
              const double* v, const long long* ts, int n,
              double comm, double volMult, double kalRho, int calLen,
              double* out);

int main(int argc, char** argv) {
  if (argc < 6) { fprintf(stderr, "usage: %s bars.csv comm volMult kalRho calLen\n", argv[0]); return 2; }
  FILE* f = fopen(argv[1], "r");
  if (!f) { fprintf(stderr, "cannot open %s\n", argv[1]); return 3; }
  int cap = 20000, n = 0;
  double* o = malloc(cap * sizeof(double));
  double* h = malloc(cap * sizeof(double));
  double* l = malloc(cap * sizeof(double));
  double* c = malloc(cap * sizeof(double));
  double* v = malloc(cap * sizeof(double));
  long long* ts = malloc(cap * sizeof(long long));
  long long t;
  while (n < cap && fscanf(f, "%lld,%lf,%lf,%lf,%lf,%lf", &t, &o[n], &h[n], &l[n], &c[n], &v[n]) == 6) {
    ts[n] = t; n++;
  }
  fclose(f);
  double out[9];
  int rc = run_strat(o, h, l, c, v, ts, n, atof(argv[2]), atof(argv[3]), atof(argv[4]), atoi(argv[5]), out);
  printf("{\"source\":\"GH-C clang native\",\"bars\":%d,\"rc\":%d,"
         "\"trades\":%.0f,\"netPct\":%.6f,\"maxDD\":%.6f,\"bStarLastPct\":%.6f,"
         "\"buys\":%.0f,\"sells\":%.0f,\"avgBars\":%.6f,\"exposureBars\":%.0f,\"lastEquity\":%.6f}\n",
         n, rc, out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7], out[8]);
  free(o); free(h); free(l); free(c); free(v); free(ts);
  return rc;
}
