// XAUUSD Beast Certified — C reference kernel (HR1152).
// Freestanding, libc-free, compiled with devkit clang 23 to wasm32.
// Mirrors Pine v6 long-only VWAP + volume + Kalman drift gate + certified b* exit
// on next-bar-open fills. Freestanding: log is imported from host env.
extern double log(double);
// Inputs: flat arrays of length n, commission c (fraction/side),
// volMult, kalRho, calLen. Outputs [9]: trades, netPct, maxDD, bStarLast, buys, sells,
// avgBars, exposureBars, lastEquity.
int run_strat(const double* o, const double* h, const double* l, const double* c,
              const double* v, const long long* ts, int n,
              double comm, double volMult, double kalRho, int calLen,
              double* out) {
  // out[9..12] = diagnostic checksum of dxWin, medDx, mu, cumV
  if (n < 3 || calLen < 2 || calLen > 512) return -1;
  double equity = 1.0, peak = 1.0, maxDD = 0.0;
  double cumPV = 0.0, cumV = 0.0, mu = 0.0, Pv = 1.0;
  long long lastDay = -1;
  int inPos = 0, entryBar = 0, trades = 0, buys = 0, sells = 0;
  double shares = 0.0, bStarLast = 0.0;
  long long barsInPos = 0;
  double distPrev = 0.0, xPrev = 0.0;
  int havePrev = 0, entryCondPrev = 0, exitCondPrev = 0;
  double dxWin[512];

  for (int i = 0; i < n; i++) {
    long long day = ts[i] / 86400LL;
    if (day != lastDay) { cumPV = 0.0; cumV = 0.0; lastDay = day; }
    double hlc3 = (h[i] + l[i] + c[i]) / 3.0;
    cumPV += hlc3 * v[i];
    cumV += v[i];
    double vwap = cumV > 0.0 ? cumPV / cumV : c[i];
    double dist = c[i] - vwap;
    double x = (c[i] - vwap) / c[i];
    double logret = (i > 0 && c[i-1] > 0.0) ? log(c[i] / c[i-1]) : 0.0;
    if (i > 0) {
      double Pm = Pv + kalRho;
      double Kg = Pm / (Pm + 1.0);
      mu = mu + Kg * (logret - mu);
      Pv = (1.0 - Kg) * Pm;
    }
    double vsum = 0.0;
    int vcnt = 0;
    for (int k = i - 19; k <= i; k++) if (k >= 0) { vsum += v[k]; vcnt++; }
    double volSma = vcnt > 0 ? vsum / vcnt : 0.0;
    int volOk = (volSma > 0.0 && v[i] > volSma * volMult);

    if (havePrev) {
      double dx = x - xPrev;
      if (dx < 0.0) dx = -dx;
      dxWin[i % calLen] = dx;
    }
    double medDx = 0.0;
    if (i >= calLen) {
      double tmp[512];
      for (int k = 0; k < calLen; k++) tmp[k] = dxWin[k];
      for (int a = 1; a < calLen; a++) {
        double key = tmp[a]; int b = a - 1;
        while (b >= 0 && tmp[b] > key) { tmp[b+1] = tmp[b]; b--; }
        tmp[b+1] = key;
      }
      int m = calLen >> 1;
      medDx = (calLen & 1) ? tmp[m] : 0.5 * (tmp[m-1] + tmp[m]);
    }
    double costFloor = 2.0 * comm;
    double bufFrac = medDx > costFloor ? medDx : costFloor;
    bStarLast = bufFrac;
    double bufNow = bufFrac * c[i];

    int entryCond = (dist > 0.0 && volOk && c[i] > o[i] && mu > 0.0);
    int exitCond = (havePrev && distPrev >= -bufNow && dist < -bufNow && volOk);

    // Next-bar-open execution of previous bar's signal
    if (i > 0) {
      if (inPos && exitCondPrev) {
        equity = shares * o[i] * (1.0 - comm);
        if (equity > peak) peak = equity;
        double dd = 1.0 - equity / peak;
        if (dd > maxDD) maxDD = dd;
        shares = 0.0; inPos = 0; sells++; trades++;
        barsInPos += (i - entryBar);
      } else if (!inPos && entryCondPrev) {
        shares = equity / (o[i] * (1.0 + comm));
        inPos = 1; entryBar = i; buys++;
      }
    }
    entryCondPrev = entryCond;
    exitCondPrev = exitCond;
    distPrev = dist; xPrev = x; havePrev = 1;
  }
  if (inPos) {
    equity = shares * c[n-1] * (1.0 - comm);
    if (equity > peak) peak = equity;
    double dd = 1.0 - equity / peak;
    if (dd > maxDD) maxDD = dd;
    sells++; trades++; barsInPos += (n - 1 - entryBar);
  }
  out[0] = trades;
  out[1] = (equity - 1.0) * 100.0;
  out[2] = maxDD * 100.0;
  out[3] = bStarLast * 100.0;
  out[4] = buys;
  out[5] = sells;
  out[6] = trades > 0 ? (double)barsInPos / trades : 0.0;
  out[7] = barsInPos;
  out[8] = equity;
  return 0;
}
