// HR1154 Autoregressive Regime Solver — C kernel (HALT-R closed-loop mimic).
// Faithful port of scratch/trading/ar-solver.js load()+evaluate(). Paper/backtest only.
// Compile: clang -O3 -march=x86-64-v3 -ffp-contract=off -std=c11 -Wall -lm
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define K 4
#define CAL 100
#define VMA 20
#define COMM 0.0002
#define VOLMULT 1.2
#define ZCLIP 3.0
#define D 9

static double clampd(double x,double a,double b){return x<a?a:(x>b?b:x);}
static double median100(const double* v,int n){
  double t[100]; for(int i=0;i<n;i++)t[i]=v[i];
  for(int a=1;a<n;a++){double key=t[a];int b=a-1;while(b>=0&&t[b]>key){t[b+1]=t[b];b--;}t[b+1]=key;}
  int m=n>>1; return (n&1)?t[m]:0.5*(t[m-1]+t[m]);
}
static double tok2(double z){return (double)clampd((int)floor(z+1.5),0,4)-2.0;}

// mode: 0=base, 1=arGate, 2=arSolve
int run_ar(const double* o,const double* h,const double* l,const double* c,const double* v,
           const long long* ts,int n,long long tz,const double* w,int mode,double* out){
  if(n<=K+2) return -1;
  double* x=(double*)malloc(n*sizeof(double));
  double* sigma=(double*)malloc(n*sizeof(double));
  double* z=(double*)malloc(n*sizeof(double));
  double* vr=(double*)malloc(n*sizeof(double));
  double* br=(double*)malloc(n*sizeof(double));
  double* zHat=(double*)calloc(n,sizeof(double));
  double dxWin[100],cpv=0,cv=0,xPrev=0;
  long long lastDay=-1;
  int havePrev=0;
  for(int i=0;i<n;i++){
    long long day=(ts[i]+tz)/86400;
    if(day!=lastDay){cpv=0;cv=0;lastDay=day;}
    double hlc3=(h[i]+l[i]+c[i])/3.0; cpv+=hlc3*v[i]; cv+=v[i];
    double vwap=cv>0?cpv/cv:c[i];
    double xx=(c[i]-vwap)/c[i];
    if(havePrev) dxWin[i%CAL]=fabs(xx-xPrev);
    double sig=i>=CAL?fmax(1e-8,median100(dxWin,CAL)):1e-8;
    double vs=0; int vc=0;
    for(int k=i-VMA+1;k<=i;k++) if(k>=0){vs+=v[k];vc++;}
    double vSma=vc>0?vs/vc:0;
    x[i]=xx; sigma[i]=sig; z[i]=clampd(xx/sig,-ZCLIP,ZCLIP);
    vr[i]=vSma>0?clampd(v[i]/vSma,0,5):1.0;
    br[i]=clampd((c[i]/o[i]-1.0)/sig,-ZCLIP,ZCLIP);
    xPrev=xx; havePrev=1;
  }
  double equity=1,peak=1,maxDD=0,grossP=0,grossL=0;
  int inPos=0,trades=0,wins=0,entryCondPrev=0,exitCondPrev=0;
  double entryPx=0;
  for(int i=K;i<n;i++){
    if(i>0){
      if(inPos&&exitCondPrev){
        double r=(o[i]*(1-COMM))/(entryPx*(1+COMM));
        double pnl=equity*(r-1.0);
        equity*=r; if(equity>peak)peak=equity;
        double dd=1.0-equity/peak; if(dd>maxDD)maxDD=dd;
        if(pnl>=0){wins++;grossP+=pnl;}else grossL+=-pnl;
        inPos=0;trades++;
      } else if(!inPos&&entryCondPrev){entryPx=o[i];inPos=1;}
    }
    double z1=(i-1>=K?zHat[i-1]:z[i-1]);
    double z2=(i-2>=K?zHat[i-2]:z[i-2]);
    double z3=(i-3>=K?zHat[i-3]:z[i-3]);
    double z4=(i-4>=K?zHat[i-4]:z[i-4]);
    double f[D]={1,z1,z2,z3,z4,vr[i]-1,br[i],tok2(z1),tok2(z2)};
    double pred=0; for(int k=0;k<D;k++)pred+=w[k]*f[k];
    pred=clampd(pred,-ZCLIP,ZCLIP); zHat[i]=pred;
    double bZ=fmax(2*COMM/sigma[i],1.0);
    double arGate=mode==0?1:(pred>(mode==2?0.05:0));
    double bExit=mode==2?fmax(bZ,0.5+2.0*fabs(pred)):bZ;
    entryCondPrev=(x[i]>0 && vr[i]>VOLMULT && arGate)?1:0;
    if(mode==0) exitCondPrev=(z[i]<-bZ)?1:0;
    else if(mode==2) exitCondPrev=(z[i]<-bExit)?1:0;
    else exitCondPrev=(z[i]<-bExit || pred<-bExit*0.8)?1:0;
  }
  if(inPos){
    double r=(c[n-1]*(1-COMM))/(entryPx*(1+COMM));
    equity*=r; if(equity>peak)peak=equity;
    double dd=1.0-equity/peak; if(dd>maxDD)maxDD=dd; trades++;
  }
  double bh=(c[n-1]*(1-COMM))/(c[K]*(1+COMM));
  out[0]=(equity-1)*100; out[1]=maxDD*100;
  out[2]=grossL>0?grossP/grossL:(grossP>0?99:0);
  out[3]=trades; out[4]=trades>0?(double)wins/trades:0;
  out[5]=(bh-1)*100; out[6]=equity;
  free(x);free(sigma);free(z);free(vr);free(br);free(zHat);
  return 0;
}

#ifndef KERNEL_ONLY
int main(int argc,char**argv){
  if(argc<13){fprintf(stderr,"usage: %s bars.csv tz mode w0..w8\n",argv[0]);return 2;}
  FILE*f=fopen(argv[1],"r"); if(!f){fprintf(stderr,"cannot open %s\n",argv[1]);return 3;}
  int cap=20000,n=0;
  double*o=malloc(cap*sizeof(double)),*h=malloc(cap*sizeof(double)),*l=malloc(cap*sizeof(double));
  double*c=malloc(cap*sizeof(double)),*v=malloc(cap*sizeof(double));
  long long*ts=malloc(cap*sizeof(long long)),t;
  while(n<cap&&fscanf(f,"%lld,%lf,%lf,%lf,%lf,%lf",&t,&o[n],&h[n],&l[n],&c[n],&v[n])==6){ts[n]=t;n++;}
  fclose(f);
  double w[D]; for(int k=0;k<D;k++)w[k]=atof(argv[4+k]);
  double out[7]; int rc=run_ar(o,h,l,c,v,ts,n,atoll(argv[2]),w,atoi(argv[3]),out);
  printf("{\"source\":\"GH-C clang native\",\"bars\":%d,\"mode\":%d,\"rc\":%d,"
         "\"netPct\":%.6f,\"maxDD\":%.6f,\"pf\":%.6f,\"trades\":%.0f,\"winRate\":%.6f,\"bhPct\":%.6f,\"lastEquity\":%.6f}\n",
         n,atoi(argv[3]),rc,out[0],out[1],out[2],out[3],out[4],out[5],out[6]);
  free(o);free(h);free(l);free(c);free(v);free(ts);
  return rc;
}
#endif
