#define _POSIX_C_SOURCE 199309L
/* nca6-c-train.c — gated-sync pure Shift-and-Park trainer (P-GATED-ALIGN, cloned from nca5pm).
   Architecture: S=12 state, H=64 hidden, IN=13 tokens (0-9,10=+,11==,12=blank) + 3*S neighbours = 49, OUT=13 token classes.
   Train operand lengths 1-2 only (nca5 fixed). --detach K: run K steps forward-only (no grad tape), backprop last T-K (phantom/truncated BPTT). K=0 = full BPTT.
   Build: cc -O3 -march=native -ffast-math -std=c11 -Wall -o nca nca-c-train.c -lm
*/
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <time.h>
#include <pthread.h>

static const int S=24, H=64, DIG=13, IN=85, OUT=13, T=14;
static int CAUSAL=0;
static int GCHECK=0;
static float LAM=0.01f;
static const int LASTK=4;
static const float AUXW=0.5f;
static float asyncP=0.5f;

/* portable deterministic math: IEEE double/float ops + bit ops only, no libm calls (parity2 G1 remedy) */
static double pexp_d(double x){
  if(x < -745.0) return 0.0;
  if(x > 709.0) x = 709.0;
  double kd = x * 1.4426950408889634;
  long k = (long)(kd >= 0 ? kd + 0.5 : kd - 0.5);
  double r = x - (double)k * 0.6931471805599453;
  double sum = 1.0, term = 1.0;
  for(int i=1;i<=14;i++){ term *= r/(double)i; sum += term; }
  long k1 = k/2, k2 = k - k1;
  double s1, s2;
  { unsigned long long u = (unsigned long long)(k1 + 1023) << 52; memcpy(&s1, &u, 8); }
  { unsigned long long u = (unsigned long long)(k2 + 1023) << 52; memcpy(&s2, &u, 8); }
  return sum * s1 * s2;
}
static float pexpf(float x){ return (float)pexp_d((double)x); }
static float plogf(float x){
  if(!(x > 0.0f)) return -1e30f;
  unsigned int u; memcpy(&u, &x, 4);
  int e = (int)((u >> 23) & 0xffu) - 127;
  unsigned int mu = (u & 0x7fffffu) | 0x3f800000u;
  float mf; memcpy(&mf, &mu, 4);
  double m = (double)mf;
  double t = (m - 1.0) / (m + 1.0);
  double t2 = t*t, sum = t, term = t;
  for(int i=1;i<=12;i++){ term *= t2; sum += term / (double)(2*i+1); }
  return (float)((double)e * 0.6931471805599453 + 2.0*sum);
}
static float ptanhf(float x){
  double ax = (double)x; int neg = 0;
  if(ax < 0){ neg = 1; ax = -ax; }
  if(ax > 20.0) return neg ? -1.0f : 1.0f;
  double e = pexp_d(-2.0*ax);
  double t = (1.0 - e) / (1.0 + e);
  float r = (float)t;
  return neg ? -r : r;
}
static float ppowf(float base, float ex){
  int n = (int)ex;
  float r = 1.0f;
  for(int i=0;i<n;i++) r *= base;
  return r;
}
static float psqrtf(float x){
  if(!(x > 0.0f)) return 0.0f;
  unsigned int u; memcpy(&u, &x, 4);
  u = (u >> 1) + 0x1f800000u;
  float y; memcpy(&y, &u, 4);
  for(int i=0;i<5;i++) y = 0.5f*(y + x/y);
  return y;
}
static float pmaxf(float a, float b){ return a > b ? a : b; }

static _Thread_local uint32_t rng_state; /* workers never draw; main-thread semantics unchanged */
static uint32_t rng_next(void){
  uint32_t z=(rng_state+=0x6D2B79F5u);
  z=(z^(z>>15))*(z|1u); z^=z+(z^(z<<14))*(z|(z>>7)); z^=(z<<31)|(z>>17);
  return (z^(z>>14));
}
static double rng_dbl(void){ return (rng_next()>>8)*(1.0/16777216.0); }
static void rng_seed(uint32_t s){ rng_state=s?s:1; }

typedef struct { float *W1,*b1,*W2,*b2,*Wg,*bg,*Wh,*bh,*Wr,*br; } Params;
typedef struct { int len; int tape[24]; int target[24]; } ExSmall;
static Params P,Mm,Vv; static _Thread_local Params G; /* per-thread grad accumulator (main thread = reduction target) */
static float *allocf(size_t n){ float *p=(float*)calloc(n,sizeof(float)); if(!p){fprintf(stderr,"OOM\n");exit(1);} return p; }
static void params_alloc(Params *q){
  q->W1=allocf((size_t)H*IN); q->b1=allocf(H); q->W2=allocf((size_t)S*H); q->b2=allocf(S); q->Wg=allocf((size_t)S*H); q->bg=allocf(S); q->Wh=allocf((size_t)OUT*S); q->bh=allocf(OUT); q->Wr=allocf((size_t)3*S*H); q->br=allocf(3*S);
}
static void params_zero(Params *q){ memset(q->W1,0,(size_t)H*IN*4); memset(q->b1,0,H*4); memset(q->W2,0,(size_t)S*H*4); memset(q->b2,0,S*4); memset(q->Wg,0,(size_t)S*H*4); memset(q->bg,0,S*4); memset(q->Wh,0,(size_t)OUT*S*4); memset(q->bh,0,OUT*4); memset(q->Wr,0,(size_t)3*S*H*4); memset(q->br,0,3*S*4); }
static void params_init(void){
  params_alloc(&P); params_alloc(&G); params_alloc(&Mm); params_alloc(&Vv);
  float s1=psqrtf(1.0f/IN), s2=psqrtf(1.0f/H)*0.5f, s3=psqrtf(1.0f/S);
  for(int i=0;i<H*IN;i++)P.W1[i]=(float)((rng_dbl()*2-1)*s1);
  for(int i=0;i<S*H;i++)P.W2[i]=(float)((rng_dbl()*2-1)*s2);
  for(int i=0;i<S*H;i++)P.Wg[i]=(float)((rng_dbl()*2-1)*s2);
  for(int i=0;i<OUT*S;i++)P.Wh[i]=(float)((rng_dbl()*2-1)*s3);
  for(int i=0;i<3*S*H;i++)P.Wr[i]=(float)((rng_dbl()*2-1)*s2);
  for(int k=0;k<S;k++){P.br[k]=0.0f; P.br[S+k]=1.0f; P.br[2*S+k]=0.0f;}
}
static int param_count(void){ return H*IN+H+S*H+S+S*H+S+OUT*S+OUT+3*S*H+3*S; }

static void rand_example(int Lmax,uint32_t *rs,ExSmall *ex){
  (void)rs; (void)Lmax;
  int la=2+(int)(rng_dbl()*4), lb=2+(int)(rng_dbl()*4);
  int A[6]={0},B[6]={0};
  int ml=la>lb?la:lb;
  double u=rng_dbl();
  if(u<0.025){
    for(int k=0;k<ml;k++){A[k]=9;B[k]=0;}
    B[0]=1+(int)(rng_dbl()*3);
    if(rng_dbl()<0.4){ for(int k=0;k<ml;k++){int t=A[k];A[k]=B[k];B[k]=t;} }
  } else if(u<0.05){
    for(int k=0;k<ml;k++){A[k]=5+(int)(rng_dbl()*5);B[k]=5+(int)(rng_dbl()*5);}
  } else {
    for(int k=0;k<ml;k++){A[k]=(int)(rng_dbl()*10);B[k]=(int)(rng_dbl()*10);}
  }
  if(la>1&&A[la-1]==0)A[la-1]=1+(int)(rng_dbl()*9);
  if(lb>1&&B[lb-1]==0)B[lb-1]=1+(int)(rng_dbl()*9);
  int tl=la+1+lb+1+2; ex->len=tl;
  for(int p=0;p<tl;p++){ex->tape[p]=12; ex->target[p]=-1;}
  for(int i=0;i<la;i++)ex->tape[i]=A[la-1-i];
  ex->tape[la]=10;
  for(int i=0;i<lb;i++)ex->tape[la+1+i]=B[lb-1-i];
  ex->tape[la+1+lb]=11;
  for(int i=0;i<lb;i++){int k=lb-1-i; ex->target[la+1+i]=(k<la)?A[k]:0;}
}

/* training workspace, max N=24 (tape len <=18 for train len<=6) */
static _Thread_local float *ws_states,*ws_xs,*ws_hs; static _Thread_local uint8_t *ws_masks; static _Thread_local float *ws_probs; static _Thread_local float *ws_cand,*ws_gate;
static _Thread_local float *lean_s,*lean_sn,*lean_x,*lean_h;
static void ws_alloc(void){
  ws_states=allocf((size_t)27*24*S); ws_xs=allocf((size_t)26*24*IN); ws_hs=allocf((size_t)26*24*H); ws_probs=allocf((size_t)26*24*S*3); ws_cand=allocf((size_t)26*24*S); ws_gate=allocf((size_t)26*24*S);
  ws_masks=(uint8_t*)calloc((size_t)26*24,1);
  lean_s=allocf((size_t)24*S); lean_sn=allocf((size_t)24*S); lean_x=allocf((size_t)24*IN); lean_h=allocf((size_t)24*H);
  if(!ws_masks){fprintf(stderr,"OOM\n");exit(1);}
}
static void fill_xo(float *xo,const ExSmall *ex,int p,int N,const float *s){
  for(int j=0;j<IN;j++)xo[j]=0.0f;
  if(p<ex->len){ xo[ex->tape[p]]=1.0f; }
  for(int k=0;k<S;k++){
    xo[DIG+k]=(p>0)?s[(p-1)*S+k]:0.0f;
    xo[DIG+S+k]=s[p*S+k];
    xo[DIG+2*S+k]=(!CAUSAL&&p<N-1)?s[(p+1)*S+k]:0.0f;
  }
}
static float *curStatesPtr(int t,int N){ return ws_states+(size_t)t*N*S; }

__attribute__((target("avx2")))
static void pexpd4(const double x[4], double out[4]){
  for(int l=0;l<4;l++){
    double xv=x[l]; if(xv<-745.0) xv=-745.0; if(xv>709.0) xv=709.0;
    double kd=xv*1.4426950408889634;
    long k=(long)(kd>=0?kd+0.5:kd-0.5);
    double r=xv-(double)k*0.6931471805599453;
    double sum=1.0, term=1.0;
    for(int i=1;i<=14;i++){term*=r/(double)i; sum+=term;}
    long k1=k/2, k2=k-k1; double s1,s2;
    {unsigned long long u=(unsigned long long)(k1+1023)<<52; memcpy(&s1,&u,8);}
    {unsigned long long u=(unsigned long long)(k2+1023)<<52; memcpy(&s2,&u,8);}
    double e=sum*s1*s2;
    out[l]=(x[l]<-745.0)?0.0:e;
  }
}
__attribute__((target("avx2")))
static void ptanhf4(const float x[4], float out[4]){
  double xa[4], xm[4], e[4];
  for(int l=0;l<4;l++){double ax=(double)x[l]; xa[l]=ax<0?-ax:ax; xm[l]=-2.0*xa[l];}
  pexpd4(xm,e);
  for(int l=0;l<4;l++){
    float r;
    if(xa[l]>20.0) r=1.0f; else {double t=(1.0-e[l])/(1.0+e[l]); r=(float)t;}
    out[l]=(x[l]<0.0f)?-r:r;
  }
}
__attribute__((target("avx2")))
static void pexpf4(const float x[4], float out[4]){
  double xd[4], e[4];
  for(int l=0;l<4;l++) xd[l]=(double)x[l];
  pexpd4(xd,e);
  for(int l=0;l<4;l++) out[l]=(float)e[l];
}
static void route_probs(const float *ho,int k,float pr[3]){
  float z[3]; float mx=-1e30f;
  for(int r=0;r<3;r++){ float acc=P.br[r*S+k]; const float *row=P.Wr+((size_t)r*S+k)*H; for(int i=0;i<H;i++)acc+=row[i]*ho[i]; z[r]=acc; if(acc>mx)mx=acc; }
  float sm=0; for(int r=0;r<3;r++){ float e=pexpf(z[r]-mx); pr[r]=e; sm+=e; }
  for(int r=0;r<3;r++)pr[r]/=sm;
}
/* detached forward (no recording), init zero, returns final state in lean_s (swapped) */
static void forward_detach(const ExSmall *ex,int steps,int useMask){
  (void)useMask;
  int N=ex->len;
  memset(lean_s,0,(size_t)N*S*4);
  float *s=lean_s,*sn=lean_sn;
  for(int t=0;t<steps;t++){
    for(int p0=0;p0<N;p0+=4){
      int nb=N-p0; if(nb>4)nb=4;
      float ho4[4][64]; float xo4[4][85]; float xoT[85][4]; float hoT[64][4];
      for(int l=0;l<4;l++){ if(l<nb) fill_xo(xo4[l],ex,p0+l,N,s); else memset(xo4[l],0,sizeof(xo4[l])); }
      for(int l=0;l<4;l++)for(int j=0;j<IN;j++)xoT[j][l]=xo4[l][j];
      for(int i=0;i<H;i++){
        float acc4[4]; float th[4];
        for(int l=0;l<4;l++)acc4[l]=P.b1[i];
        for(int j=0;j<IN;j++){ float w=P.W1[(size_t)i*IN+j]; for(int l=0;l<4;l++)acc4[l]+=w*xoT[j][l]; }
        ptanhf4(acc4,th);
        for(int l=0;l<4;l++){ho4[l][i]=th[l]; hoT[i][l]=th[l];}
      }
      for(int k=0;k<S;k++){
        float accC4[4],accG4[4],z4[4][3];
        for(int l=0;l<4;l++){accC4[l]=P.b2[k]; accG4[l]=P.bg[k]; z4[l][0]=P.br[k]; z4[l][1]=P.br[S+k]; z4[l][2]=P.br[2*S+k];}
        for(int i=0;i<H;i++){
          float wC=P.W2[(size_t)k*H+i]; float wG=P.Wg[(size_t)k*H+i];
          float wR0=P.Wr[((size_t)0*S+k)*H+i]; float wR1=P.Wr[((size_t)1*S+k)*H+i]; float wR2=P.Wr[((size_t)2*S+k)*H+i];
          for(int l=0;l<4;l++){float hv=hoT[i][l]; accC4[l]+=wC*hv; accG4[l]+=wG*hv; z4[l][0]+=wR0*hv; z4[l][1]+=wR1*hv; z4[l][2]+=wR2*hv;}
        }
        float cand4[4],gt4[4],gacc[4]; ptanhf4(accC4,cand4);
        for(int l=0;l<4;l++)gacc[l]=accG4[l]*0.5f;
        ptanhf4(gacc,gt4);
        float mx4[4]; for(int l=0;l<4;l++){float mx=-1e30f; for(int r=0;r<3;r++)if(z4[l][r]>mx)mx=z4[l][r]; mx4[l]=mx;}
        float pr4[4][3];
        for(int r=0;r<3;r++){float in4[4],o4[4]; for(int l=0;l<4;l++)in4[l]=z4[l][r]-mx4[l]; pexpf4(in4,o4); for(int l=0;l<4;l++)pr4[l][r]=o4[l];}
        for(int l=0;l<nb;l++){
          int p=p0+l; float cand=cand4[l]; float g=0.5f*(1.0f+gt4[l]);
          float pr[3]; float sm=0.0f; for(int r=0;r<3;r++)sm+=pr4[l][r];
          for(int r=0;r<3;r++)pr[r]=pr4[l][r]/sm;
          float sL=(p>0)?s[(p-1)*S+k]:0.0f, sR=(!CAUSAL&&p<N-1)?s[(p+1)*S+k]:0.0f;
          sn[p*S+k]=pr[0]*sL+pr[1]*s[p*S+k]+pr[2]*sR+g*cand;
        }
      }
    }
    float *tmp=s;s=sn;sn=tmp;
  }
  memcpy(lean_s,s,(size_t)N*S*4);
}
/* recorded phase starting from initState (N*S), steps T2 */
static void forward_phase(const ExSmall *ex,int T2,int useMask,const float *initState){
  (void)useMask;
  int N=ex->len;
  memcpy(curStatesPtr(0,N),initState,(size_t)N*S*4);
  float *s=curStatesPtr(0,N);
  for(int t=0;t<T2;t++){
    float *sn=curStatesPtr(t+1,N);
    for(int p0=0;p0<N;p0+=4){
      int nb=N-p0; if(nb>4)nb=4;
      float ho4[4][64]; float xo4[4][85]; float xoT[85][4]; float hoT[64][4];
      for(int l=0;l<4;l++){ int p=p0+l; if(l<nb){ fill_xo(xo4[l],ex,p,N,s); ws_masks[(size_t)t*N+p]=1; memcpy(ws_xs+((size_t)t*N+p)*IN, xo4[l], sizeof(xo4[l])); } else memset(xo4[l],0,sizeof(xo4[l])); }
      for(int l=0;l<4;l++)for(int j=0;j<IN;j++)xoT[j][l]=xo4[l][j];
      for(int i=0;i<H;i++){
        float acc4[4]; float th[4];
        for(int l=0;l<4;l++)acc4[l]=P.b1[i];
        for(int j=0;j<IN;j++){ float w=P.W1[(size_t)i*IN+j]; for(int l=0;l<4;l++)acc4[l]+=w*xoT[j][l]; }
        ptanhf4(acc4,th);
        for(int l=0;l<4;l++){ho4[l][i]=th[l]; hoT[i][l]=th[l];}
      }
      for(int l=0;l<nb;l++) memcpy(ws_hs+((size_t)t*N+p0+l)*H, ho4[l], sizeof(ho4[l]));
      for(int k=0;k<S;k++){
        float accC4[4],accG4[4],z4[4][3];
        for(int l=0;l<4;l++){accC4[l]=P.b2[k]; accG4[l]=P.bg[k]; z4[l][0]=P.br[k]; z4[l][1]=P.br[S+k]; z4[l][2]=P.br[2*S+k];}
        for(int i=0;i<H;i++){
          float wC=P.W2[(size_t)k*H+i]; float wG=P.Wg[(size_t)k*H+i];
          float wR0=P.Wr[((size_t)0*S+k)*H+i]; float wR1=P.Wr[((size_t)1*S+k)*H+i]; float wR2=P.Wr[((size_t)2*S+k)*H+i];
          for(int l=0;l<4;l++){float hv=hoT[i][l]; accC4[l]+=wC*hv; accG4[l]+=wG*hv; z4[l][0]+=wR0*hv; z4[l][1]+=wR1*hv; z4[l][2]+=wR2*hv;}
        }
        float cand4[4],gt4[4],gacc[4]; ptanhf4(accC4,cand4);
        for(int l=0;l<4;l++)gacc[l]=accG4[l]*0.5f;
        ptanhf4(gacc,gt4);
        float mx4[4]; for(int l=0;l<4;l++){float mx=-1e30f; for(int r=0;r<3;r++)if(z4[l][r]>mx)mx=z4[l][r]; mx4[l]=mx;}
        float pr4[4][3];
        for(int r=0;r<3;r++){float in4[4],o4[4]; for(int l=0;l<4;l++)in4[l]=z4[l][r]-mx4[l]; pexpf4(in4,o4); for(int l=0;l<4;l++)pr4[l][r]=o4[l];}
        for(int l=0;l<nb;l++){
          int p=p0+l; float cand=cand4[l]; float g=0.5f*(1.0f+gt4[l]);
          float pr[3]; float sm=0.0f; for(int r=0;r<3;r++)sm+=pr4[l][r];
          for(int r=0;r<3;r++)pr[r]=pr4[l][r]/sm;
          { float *tp=ws_probs+((size_t)t*N+p)*S*3+(size_t)k*3; tp[0]=pr[0]; tp[1]=pr[1]; tp[2]=pr[2]; }
          { float *tc=ws_cand+((size_t)t*N+p)*S+(size_t)k; float *tg=ws_gate+((size_t)t*N+p)*S+(size_t)k; *tc=cand; *tg=g; }
          float sL=(p>0)?s[(p-1)*S+k]:0.0f, sR=(!CAUSAL&&p<N-1)?s[(p+1)*S+k]:0.0f;
          sn[p*S+k]=pr[0]*sL+pr[1]*s[p*S+k]+pr[2]*sR+g*cand;
        }
      }
    }
    s=sn;
  }
}
static void head_logits(const float *st,int p,float *lg){
  for(int o=0;o<OUT;o++){float acc=P.bh[o];const float *row=P.Wh+(size_t)o*S; for(int k=0;k<S;k++)acc+=row[k]*st[p*S+k]; lg[o]=acc;}
}
static float ce_loss_argmax(const float *st,int p,int tgt,int *am){
  float lg[OUT]; head_logits(st,p,lg);
  float mx=-1e30f; for(int o=0;o<OUT;o++)if(lg[o]>mx)mx=lg[o];
  float sum=0; float pr[OUT];
  for(int o=0;o<OUT;o++){pr[o]=pexpf(lg[o]-mx);sum+=pr[o];}
  int best=0; for(int o=1;o<OUT;o++)if(lg[o]>lg[best])best=o;
  if(am)*am=best;
  return -plogf(pmaxf(pr[tgt]/sum,1e-30f));
}
/* backward over recorded phase; auxIdx<0 none, else aux head weight at that t */
static void backward_phase(const ExSmall *ex,int T2,int auxIdx,int N){
  float *dS=allocf((size_t)N*S),*dSIn=allocf((size_t)N*S),*dh=allocf((size_t)N*H);
  float dlog[OUT];
  /* addHead(T2,1) */
  {
    float *st=curStatesPtr(T2,N);
    for(int p=0;p<N;p++){
      if(ex->target[p]<0)continue;
      float lg[OUT]; head_logits(st,p,lg);
      float mx=-1e30f; for(int o=0;o<OUT;o++)if(lg[o]>mx)mx=lg[o];
      float sum=0,pr[OUT]; for(int o=0;o<OUT;o++){pr[o]=pexpf(lg[o]-mx);sum+=pr[o];}
      for(int o=0;o<OUT;o++)pr[o]/=sum;
      pr[ex->target[p]]-=1.0f; memcpy(dlog,pr,sizeof(pr));
      for(int o=0;o<OUT;o++){
        float g=dlog[o]/(float)N;
        G.bh[o]+=g;
        for(int k=0;k<S;k++){G.Wh[(size_t)o*S+k]+=g*st[p*S+k]; dS[p*S+k]+=P.Wh[(size_t)o*S+k]*g;}
      }
    }
  }
  for(int t=T2-1;t>=0;t--){
    float *sIn=curStatesPtr(t,N),*sNext=curStatesPtr(t+1,N);
    float *x=ws_xs+(size_t)t*N*IN,*hh=ws_hs+(size_t)t*N*H;
    uint8_t *mk=ws_masks+(size_t)t*N;
    memset(dSIn,0,(size_t)N*S*4); memset(dh,0,(size_t)N*H*4);
    int contracted=(LAM!=0.0f&&t>=T2-LASTK);
    if(contracted){float cf=2.0f*LAM/(float)N; for(int q=0;q<N*S;q++)dS[q]+=cf*(sNext[q]-sIn[q]);}
    for(int p=0;p<N;p++){
      if(!mk[p]){ for(int k=0;k<S;k++)dSIn[p*S+k]+=dS[p*S+k]; continue; }
      float du[24]; float dv[24]; float dx[IN]; for(int j=0;j<IN;j++)dx[j]=0.0f;
      float *ho=hh+(size_t)p*H; float *xo=x+(size_t)p*IN;
      float *sInP=sIn+(size_t)p*S;
      float dzr[3][24];
      for(int k=0;k<S;k++){
        float cand=ws_cand[((size_t)t*N+p)*S+k];
        float g=ws_gate[((size_t)t*N+p)*S+k];
        float pr[3]; { const float *tp=ws_probs+((size_t)t*N+p)*S*3+(size_t)k*3; pr[0]=tp[0]; pr[1]=tp[1]; pr[2]=tp[2]; }
        float sL=(p>0)?sIn[(p-1)*S+k]:0.0f, sR=(!CAUSAL&&p<N-1)?sIn[(p+1)*S+k]:0.0f;
        float dsn=dS[p*S+k];
        du[k]=dsn*g*(1.0f-cand*cand);
        dv[k]=dsn*(cand-sInP[k])*g*(1.0f-g);
        float dpr[3]; dpr[0]=dsn*sL; dpr[1]=dsn*sInP[k]; dpr[2]=dsn*sR;
        float dot=pr[0]*dpr[0]+pr[1]*dpr[1]+pr[2]*dpr[2];
        for(int r=0;r<3;r++)dzr[r][k]=pr[r]*(dpr[r]-dot);
        if(p>0)dSIn[(p-1)*S+k]+=dsn*pr[0];
        dSIn[p*S+k]+=dsn*pr[1];
        if(p<N-1&&!CAUSAL)dSIn[(p+1)*S+k]+=dsn*pr[2];
      }
      for(int k=0;k<S;k++){
        G.b2[k]+=du[k]; G.bg[k]+=dv[k];
        const float *rowC=P.W2+(size_t)k*H; const float *rowG=P.Wg+(size_t)k*H;
        for(int i=0;i<H;i++){G.W2[(size_t)k*H+i]+=du[k]*ho[i]; G.Wg[(size_t)k*H+i]+=dv[k]*ho[i]; dh[p*H+i]+=du[k]*rowC[i]+dv[k]*rowG[i];}
        for(int r=0;r<3;r++){ G.br[r*S+k]+=dzr[r][k]; const float *rowR=P.Wr+((size_t)r*S+k)*H; for(int i=0;i<H;i++){G.Wr[((size_t)r*S+k)*H+i]+=dzr[r][k]*ho[i]; dh[p*H+i]+=dzr[r][k]*rowR[i];} }
      }
      for(int i=0;i<H;i++){
        float dpre=dh[p*H+i]*(1.0f-ho[i]*ho[i]);
        G.b1[i]+=dpre;
        float *grow=P.W1; (void)grow; const float *row=P.W1+(size_t)i*IN;
        for(int j=0;j<IN;j++){G.W1[(size_t)i*IN+j]+=dpre*xo[j]; dx[j]+=dpre*row[j];}
      }
      for(int k=0;k<S;k++){
        dSIn[p*S+k]+=dx[DIG+S+k];
        if(p>0)dSIn[(p-1)*S+k]+=dx[DIG+k];
        if(p<N-1&&!CAUSAL)dSIn[(p+1)*S+k]+=dx[DIG+2*S+k];
      }
    }
    if(contracted){float cf=2.0f*LAM/(float)N; for(int q=0;q<N*S;q++)dSIn[q]-=cf*(sNext[q]-sIn[q]);}
    float *tmp=dS;dS=dSIn;dSIn=tmp;
    if(t==auxIdx){
      float *st=curStatesPtr(t,N);
      for(int p=0;p<N;p++){
        if(ex->target[p]<0)continue;
        float lg[OUT]; head_logits(st,p,lg);
        float mx=-1e30f; for(int o=0;o<OUT;o++)if(lg[o]>mx)mx=lg[o];
        float sum=0,pr[OUT]; for(int o=0;o<OUT;o++){pr[o]=pexpf(lg[o]-mx);sum+=pr[o];}
        for(int o=0;o<OUT;o++)pr[o]/=sum;
        pr[ex->target[p]]-=1.0f; memcpy(dlog,pr,sizeof(pr));
        for(int o=0;o<OUT;o++){
          float g=dlog[o]*AUXW/(float)N;
          G.bh[o]+=g;
          for(int k=0;k<S;k++){G.Wh[(size_t)o*S+k]+=g*st[p*S+k]; dS[p*S+k]+=P.Wh[(size_t)o*S+k]*g;}
        }
      }
    }
  }
  free(dS); free(dSIn); free(dh);
}
static void adam_step(int step,float lr){
  float b1=0.9f,b2=0.999f;
  float bc1=1.0f-ppowf(b1,(float)step),bc2=1.0f-ppowf(b2,(float)step);
  float *arrs[10]={P.W1,P.b1,P.W2,P.b2,P.Wg,P.bg,P.Wh,P.bh,P.Wr,P.br};
  float *garrs[10]={G.W1,G.b1,G.W2,G.b2,G.Wg,G.bg,G.Wh,G.bh,G.Wr,G.br};
  float *marrs[10]={Mm.W1,Mm.b1,Mm.W2,Mm.b2,Mm.Wg,Mm.bg,Mm.Wh,Mm.bh,Mm.Wr,Mm.br};
  float *varrs[10]={Vv.W1,Vv.b1,Vv.W2,Vv.b2,Vv.Wg,Vv.bg,Vv.Wh,Vv.bh,Vv.Wr,Vv.br};
  int sizes[10]={H*IN,H,S*H,S,S*H,S,OUT*S,OUT,3*S*H,3*S};
  for(int a=0;a<10;a++){
    for(int i=0;i<sizes[a];i++){
      float g=garrs[a][i];
      marrs[a][i]=b1*marrs[a][i]+(1-b1)*g;
      varrs[a][i]=b2*varrs[a][i]+(1-b2)*g*g;
      float mh=marrs[a][i]/bc1, vh=varrs[a][i]/bc2;
      arrs[a][i]-=lr*mh/(psqrtf(vh)+1e-8f);
    }
  }
}
static void grad_zero(void){ params_zero(&G); }
static void grad_scale(float inv){ float *garrs[10]={G.W1,G.b1,G.W2,G.b2,G.Wg,G.bg,G.Wh,G.bh,G.Wr,G.br}; int sizes[10]={H*IN,H,S*H,S,S*H,S,OUT*S,OUT,3*S*H,3*S}; for(int a=0;a<10;a++)for(int i=0;i<sizes[a];i++)garrs[a][i]*=inv; }

/* eval lean sync for arbitrary W (allocates per call) */
typedef struct { int W; int len; int *tape,*target; int type; } ExBig; /* type 0 uniform 1 high 2 chain */
static void eval_lean(const ExBig *ex,int steps,float *outState){
  int N=ex->len;
  float *s=(float*)calloc((size_t)N*S,4),*sn=(float*)calloc((size_t)N*S,4),*x=(float*)calloc((size_t)N*IN,4),*h=(float*)calloc((size_t)N*H,4);
  if(!s||!sn||!x||!h){fprintf(stderr,"OOM eval\n");exit(1);}
  for(int t=0;t<steps;t++){
    for(int p0=0;p0<N;p0+=4){
      int nb=N-p0; if(nb>4)nb=4;
      float ho4[4][64]; float xo4[4][85]; float xoT[85][4]; float hoT[64][4];
      for(int l=0;l<4;l++){
        float *xo=xo4[l]; for(int j=0;j<IN;j++)xo[j]=0.0f;
        if(l<nb){ int p=p0+l; xo[ex->tape[p]]=1.0f;
          for(int k=0;k<S;k++){xo[DIG+k]=(p>0)?s[(p-1)*S+k]:0.0f; xo[DIG+S+k]=s[p*S+k]; xo[DIG+2*S+k]=(!CAUSAL&&p<N-1)?s[(p+1)*S+k]:0.0f;} }
      }
      for(int l=0;l<4;l++)for(int j=0;j<IN;j++)xoT[j][l]=xo4[l][j];
      for(int i=0;i<H;i++){
        float acc4[4]; float th[4];
        for(int l=0;l<4;l++)acc4[l]=P.b1[i];
        for(int j=0;j<IN;j++){ float w=P.W1[(size_t)i*IN+j]; for(int l=0;l<4;l++)acc4[l]+=w*xoT[j][l]; }
        ptanhf4(acc4,th);
        for(int l=0;l<4;l++){ho4[l][i]=th[l]; hoT[i][l]=th[l];}
      }
      for(int k=0;k<S;k++){
        float accC4[4],accG4[4],z4[4][3];
        for(int l=0;l<4;l++){accC4[l]=P.b2[k]; accG4[l]=P.bg[k]; z4[l][0]=P.br[k]; z4[l][1]=P.br[S+k]; z4[l][2]=P.br[2*S+k];}
        for(int i=0;i<H;i++){
          float wC=P.W2[(size_t)k*H+i]; float wG=P.Wg[(size_t)k*H+i];
          float wR0=P.Wr[((size_t)0*S+k)*H+i]; float wR1=P.Wr[((size_t)1*S+k)*H+i]; float wR2=P.Wr[((size_t)2*S+k)*H+i];
          for(int l=0;l<4;l++){float hv=hoT[i][l]; accC4[l]+=wC*hv; accG4[l]+=wG*hv; z4[l][0]+=wR0*hv; z4[l][1]+=wR1*hv; z4[l][2]+=wR2*hv;}
        }
        float cand4[4],gt4[4],gacc[4]; ptanhf4(accC4,cand4);
        for(int l=0;l<4;l++)gacc[l]=accG4[l]*0.5f;
        ptanhf4(gacc,gt4);
        float mx4[4]; for(int l=0;l<4;l++){float mx=-1e30f; for(int r=0;r<3;r++)if(z4[l][r]>mx)mx=z4[l][r]; mx4[l]=mx;}
        float pr4[4][3];
        for(int r=0;r<3;r++){float in4[4],o4[4]; for(int l=0;l<4;l++)in4[l]=z4[l][r]-mx4[l]; pexpf4(in4,o4); for(int l=0;l<4;l++)pr4[l][r]=o4[l];}
        for(int l=0;l<nb;l++){
          int p=p0+l; float cand=cand4[l]; float g=0.5f*(1.0f+gt4[l]);
          float pr[3]; float sm=0.0f; for(int r=0;r<3;r++)sm+=pr4[l][r];
          for(int r=0;r<3;r++)pr[r]=pr4[l][r]/sm;
          float sL=(p>0)?s[(p-1)*S+k]:0.0f, sR=(!CAUSAL&&p<N-1)?s[(p+1)*S+k]:0.0f;
          sn[p*S+k]=pr[0]*sL+pr[1]*s[p*S+k]+pr[2]*sR+g*cand;
        }
      }
    }
    float *tmp=s;s=sn;sn=tmp;
  }
  memcpy(outState,s,(size_t)N*S*4);
  free(s);free(sn);free(x);free(h);
}
static void gen_tagged(int W,uint32_t *rs,ExBig *ex){
  ex->W=W; ex->type=0;
  uint32_t st=*rs;
  #define RD() ({ uint32_t z=(st+=0x6D2B79F5u); z=(z^(z>>15))*(z|1u); z^=z+(z^(z<<14))*(z|(z>>7)); z=(z^(z>>14)); z; })
  #define RDBL() ((RD()>>8)*(1.0/16777216.0))
  static int A[64],B[64];
  for(int k=0;k<W;k++){A[k]=(int)(RDBL()*10); B[k]=(int)(RDBL()*10);}
  if(W>1&&A[W-1]==0)A[W-1]=1+(int)(RDBL()*9);
  if(W>1&&B[W-1]==0)B[W-1]=1+(int)(RDBL()*9);
  *rs=st;
  int la=W, lb=W;
  int tl=la+1+lb+1+2; ex->len=tl;
  ex->tape=(int*)malloc(tl*4); ex->target=(int*)malloc(tl*4);
  for(int p=0;p<tl;p++){ex->tape[p]=12;ex->target[p]=-1;}
  for(int i=0;i<la;i++)ex->tape[i]=A[la-1-i];
  ex->tape[la]=10;
  for(int i=0;i<lb;i++)ex->tape[la+1+i]=B[lb-1-i];
  ex->tape[la+1+lb]=11;
  for(int i=0;i<lb;i++){int k=lb-1-i; ex->target[la+1+i]=A[k];}
  #undef RD
  #undef RDBL
}
typedef struct { int n,exact,errCells,cells; int un,uex,hn,hex,cn,cex; } EvalRes;
static EvalRes eval_strat(int W,int n,uint32_t seed){
  EvalRes R; memset(&R,0,sizeof(R)); R.n=n;
  uint32_t rs=seed?seed:1;
  int steps=(W<=3)?14:(3*W+4);
  float *state=(float*)malloc((size_t)(2*W+8)*S*4);
  long c999tot=0,c999err=0;
  for(int i=0;i<n;i++){
    ExBig ex; gen_tagged(W,&rs,&ex);
    eval_lean(&ex,steps,state);
    int ok=1;
    for(int p=0;p<ex.len;p++){
      if(ex.target[p]<0)continue;
      int am; ce_loss_argmax(state,p,ex.target[p],&am);
      if(am!=ex.target[p]){ok=0;R.errCells++;}
      R.cells++;
    }
    if(ex.type==0){R.un++; if(ok)R.uex++;} else if(ex.type==1){R.hn++; if(ok)R.hex++;} else {R.cn++; if(ok)R.cex++;}
    if(ok)R.exact++;
    free(ex.tape);free(ex.target);
  }
  free(state);
  (void)c999tot;(void)c999err;
  return R;
}
static long eval_c999(void){
  return 0; /* BossFightA v1: census dropped (aligned-pair definition only) */
}
static double now_sec(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); return ts.tv_sec+ts.tv_nsec*1e-9; }

/* ---- threaded batch (nca7ab2aT): examples pre-generated serially in main
   (identical values/order as champion); workers run forward+backward into
   their _Thread_local G/workspace (P read-only); main reduces partials in
   fixed thread order. Deterministic for fixed thread count on any lane;
   NOT bitwise vs champion (FP batch-sum regrouped) -> new-build category,
   needs own parity + descriptive gate before any adoption claim. */
static ExSmall g_exs[24];
static int g_T2,g_auxIdx,g_detach,g_batch;
static pthread_mutex_t g_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_go = PTHREAD_COND_INITIALIZER, g_done = PTHREAD_COND_INITIALIZER;
static long g_gen=0; static int g_remaining=0;
typedef struct { int tid; int nthreads; double loss; Params partial; } Worker;
static void *worker_main(void *arg){
  Worker *w=(Worker*)arg;
  ws_alloc(); params_alloc(&G);
  int per=(g_batch+w->nthreads-1)/w->nthreads;
  int b0=w->tid*per, b1=b0+per; if(b1>g_batch)b1=g_batch;
  long seen=0;
  for(;;){
    pthread_mutex_lock(&g_mtx);
    while(seen==g_gen) pthread_cond_wait(&g_go,&g_mtx);
    seen=g_gen; int stop=(g_gen<0);
    pthread_mutex_unlock(&g_mtx);
    if(stop) break;
    double totL=0;
    grad_zero();
    for(int b=b0;b<b1;b++){
      ExSmall *ex=&g_exs[b]; int N=ex->len; float *initState;
      float zeroInit[24*24]; memset(zeroInit,0,sizeof(zeroInit));
      if(g_detach>0){ forward_detach(ex,g_detach,1); initState=lean_s; }
      else initState=zeroInit;
      forward_phase(ex,g_T2,1,initState);
      float *st=curStatesPtr(g_T2,N); double L=0;
      for(int p=0;p<N;p++)if(ex->target[p]>=0)L+=ce_loss_argmax(st,p,ex->target[p],NULL);
      totL+=L/N;
      backward_phase(ex,g_T2,g_auxIdx,N);
    }
    w->loss=totL; w->partial=G;
    pthread_mutex_lock(&g_mtx);
    if(--g_remaining==0) pthread_cond_signal(&g_done);
    pthread_mutex_unlock(&g_mtx);
  }
  return NULL;
}

int main(int argc,char **argv){
  uint32_t seed=12345; int iters=18000; int detach=0; int nthreads=1;
  const char *outPath="nca-out.json"; const char *wPath="nca-weights.bin";
  for(int i=1;i<argc;i++){
    if(!strcmp(argv[i],"--seed")&&i+1<argc)seed=(uint32_t)strtoul(argv[++i],NULL,10);
    else if(!strcmp(argv[i],"--iters")&&i+1<argc)iters=atoi(argv[++i]);
    else if(!strcmp(argv[i],"--detach")&&i+1<argc)detach=atoi(argv[++i]);
    else if(!strcmp(argv[i],"--causal"))CAUSAL=1;
    else if(!strcmp(argv[i],"--threads")&&i+1<argc)nthreads=atoi(argv[++i]);
    else if(!strcmp(argv[i],"--gradcheck"))GCHECK=1;
    else if(!strcmp(argv[i],"--lam")&&i+1<argc)LAM=(float)atof(argv[++i]);
    else if(!strcmp(argv[i],"--out")&&i+1<argc)outPath=argv[++i];
    else if(!strcmp(argv[i],"--weights")&&i+1<argc)wPath=argv[++i];
  }
  int T2=T-detach; if(T2<1){fprintf(stderr,"detach>=T\n");return 2;}
  const int BATCH=24;
  const float LR=0.003f;
  rng_seed(seed);
  params_init();
  ws_alloc();
  if(GCHECK){
    LAM=0.0f;
    ExSmall ex; rand_example(6,NULL,&ex); int N=ex.len;
    float *z=allocf((size_t)N*S);
    forward_phase(&ex,T,1,z);
    grad_zero(); backward_phase(&ex,T,-1,N);
    float *groups[10]={P.W1,P.b1,P.W2,P.b2,P.Wg,P.bg,P.Wh,P.bh,P.Wr,P.br};
    float *ggr[10]={G.W1,G.b1,G.W2,G.b2,G.Wg,G.bg,G.Wh,G.bh,G.Wr,G.br};
    int gsz[10]={H*IN,H,S*H,S,S*H,S,OUT*S,OUT,3*S*H,3*S};
    const char *gnm[10]={"W1","b1","W2","b2","Wg","bg","Wh","bh","Wr","br"};
    float hstep=1e-3f;
    for(int a=0;a<10;a++){
      double worst=0; int wi=-1; double wana=0,wnum=0;
      int nsamp=12; if(gsz[a]<nsamp)nsamp=gsz[a];
      for(int s2=0;s2<nsamp;s2++){
        int idx=(int)(((long long)(s2+1)*2654435761LL)>>8)%gsz[a];
        float orig=groups[a][idx];
        groups[a][idx]=orig+hstep; forward_phase(&ex,T,1,z); float *stp=curStatesPtr(T,N); double lp=0; for(int p=0;p<N;p++)if(ex.target[p]>=0)lp+=ce_loss_argmax(stp,p,ex.target[p],NULL);
        groups[a][idx]=orig-hstep; forward_phase(&ex,T,1,z); float *stm=curStatesPtr(T,N); double lm=0; for(int p=0;p<N;p++)if(ex.target[p]>=0)lm+=ce_loss_argmax(stm,p,ex.target[p],NULL);
        groups[a][idx]=orig;
        double num=(lp-lm)/(2.0*(double)hstep*(double)N); double ana=ggr[a][idx];
        double rd=((num-ana<0)?(ana-num):(num-ana))/(1.0+((num<0)?-num:num)+((ana<0)?-ana:ana));
        if(rd>worst&&((ana<0?-ana:ana)>1e-3)){worst=rd;wi=idx;wana=ana;wnum=num;}
      }
      printf("GRADCHECK %s worstRel %.4f idx %d ana %.6f num %.6f\n",gnm[a],worst,wi,wana,wnum); fflush(stdout);
    }
    return 0;
  }
  double t0=now_sec();
  int auxIdx=(T-6>=detach)?(T-6-detach):-1;
  /* log rows stored in temp file lines */
  char logbuf[65536]; logbuf[0]=0; size_t loglen=0;
  int firstPerfectIter=-1;
  Worker *workers=NULL; pthread_t *tids=NULL;
  if(nthreads>1){
    if(nthreads>24)nthreads=24;
    g_batch=BATCH; g_T2=T2; g_auxIdx=auxIdx; g_detach=detach;
    workers=(Worker*)calloc((size_t)nthreads,sizeof(Worker));
    tids=(pthread_t*)calloc((size_t)nthreads,sizeof(pthread_t));
    for(int t=0;t<nthreads;t++){workers[t].tid=t;workers[t].nthreads=nthreads;
      if(pthread_create(&tids[t],NULL,worker_main,&workers[t])){fprintf(stderr,"pthread_create fail\n");return 2;}}
  }
  for(int it=1;it<=iters;it++){
    asyncP=(it>(int)(iters*0.75))?1.0f:0.5f;
    double totL=0;
    if(nthreads<=1){
    grad_zero();
    for(int b=0;b<BATCH;b++){
      ExSmall ex; rand_example(6,NULL,&ex);
      int N=ex.len;
      float *initState;
      float zeroInit[24*24]; memset(zeroInit,0,sizeof(zeroInit));
      if(detach>0){ forward_detach(&ex,detach,1); initState=lean_s; }
      else initState=zeroInit;
      forward_phase(&ex,T2,1,initState);
      /* final loss */
      float *st=curStatesPtr(T2,N); double L=0;
      for(int p=0;p<N;p++)if(ex.target[p]>=0)L+=ce_loss_argmax(st,p,ex.target[p],NULL);
      totL+=L/N;
      backward_phase(&ex,T2,auxIdx,N);
    }
    } else {
      for(int b=0;b<BATCH;b++)rand_example(6,NULL,&g_exs[b]);
      pthread_mutex_lock(&g_mtx); g_remaining=nthreads; g_gen++; pthread_cond_broadcast(&g_go); pthread_mutex_unlock(&g_mtx);
      pthread_mutex_lock(&g_mtx); while(g_remaining>0)pthread_cond_wait(&g_done,&g_mtx); pthread_mutex_unlock(&g_mtx);
      grad_zero();
      float *gdst[10]={G.W1,G.b1,G.W2,G.b2,G.Wg,G.bg,G.Wh,G.bh,G.Wr,G.br};
      int gsx[10]={H*IN,H,S*H,S,S*H,S,OUT*S,OUT,3*S*H,3*S};
      for(int t=0;t<nthreads;t++){
        float *gsrc[10]={workers[t].partial.W1,workers[t].partial.b1,workers[t].partial.W2,workers[t].partial.b2,workers[t].partial.Wg,workers[t].partial.bg,workers[t].partial.Wh,workers[t].partial.bh,workers[t].partial.Wr,workers[t].partial.br};
        for(int a=0;a<10;a++)for(int i=0;i<gsx[a];i++)gdst[a][i]+=gsrc[a][i];
        totL+=workers[t].loss;
      }
    }
    grad_scale(1.0f/BATCH);
    { float gn=0; float *ga[10]={G.W1,G.b1,G.W2,G.b2,G.Wg,G.bg,G.Wh,G.bh,G.Wr,G.br}; int gs[10]={H*IN,H,S*H,S,S*H,S,OUT*S,OUT,3*S*H,3*S}; for(int a=0;a<10;a++)for(int i=0;i<gs[a];i++)gn+=(double)ga[a][i]*ga[a][i]; gn=psqrtf((float)gn); if(gn>1.0f)grad_scale(1.0f/gn); }
    float lr=LR*(it>(int)(iters*0.7)?0.3f:1.0f);
    adam_step(it,lr);
    if(it%1000==0||it==1){
      /* quick W6 eval n=30 tagged seed 999 fresh */
      EvalRes q=eval_strat(2,30,999);
      double el=now_sec()-t0;
      if(firstPerfectIter<0&&q.exact==q.n)firstPerfectIter=it;
      char line[256]; int ll=snprintf(line,sizeof(line),"{\"iter\":%d,\"loss\":%.4f,\"W2exact30\":%d,\"W2cell30\":%.4f,\"elapsed\":%.1f}",it,totL/BATCH,q.exact,q.n?q.cells?1.0-(double)q.errCells/(double)q.cells:0:0,el);
      if(loglen+ll+2<sizeof(logbuf)){memcpy(logbuf+loglen,line,ll);loglen+=ll;logbuf[loglen++]=',';logbuf[loglen]=0;}
      printf("iter %d loss %.4f W2exact30 %d cell %.3f elapsed %.1fs\n",it,totL/BATCH,q.exact,q.cells?1.0-(double)q.errCells/(double)q.cells:0,el); fflush(stdout);
    }
  }
  if(workers){
    pthread_mutex_lock(&g_mtx); g_gen=-1; pthread_cond_broadcast(&g_go); pthread_mutex_unlock(&g_mtx);
    for(int t=0;t<nthreads;t++)pthread_join(tids[t],NULL);
  }
  double trainSec=now_sec()-t0;
  /* weights out */
  {
    FILE *f=fopen(wPath,"wb");
    if(f){fwrite(P.W1,4,H*IN,f);fwrite(P.b1,4,H,f);fwrite(P.W2,4,S*H,f);fwrite(P.b2,4,S,f);fwrite(P.Wg,4,S*H,f);fwrite(P.bg,4,S,f);fwrite(P.Wh,4,OUT*S,f);fwrite(P.bh,4,OUT,f);fwrite(P.Wr,4,3*S*H,f);fwrite(P.br,4,3*S,f);fclose(f);}
  }
  int widths[]={1,2,3,6,8,10};
  int ns[]={60,60,60,60,60,60};
  char evalbuf[8192]; int eoff=0;
  for(int wi=0;wi<6;wi++){
    EvalRes r=eval_strat(widths[wi],ns[wi],4242);
    double exact=r.n?(double)r.exact/r.n:0, cell=r.cells?1.0-(double)r.errCells/r.cells:0;
    int ll=snprintf(evalbuf+eoff,sizeof(evalbuf)-eoff,"%s\"%d\":{\"exact\":%.4f,\"cell\":%.4f,\"uniformExact\":\"%d/%d\",\"highExact\":\"%d/%d\",\"chainExact\":\"%d/%d\"}",wi?",":"",widths[wi],exact,cell,r.uex,r.un,r.hex,r.hn,r.cex,r.cn);
    if(ll>0)eoff+=ll;
    printf("eval W%d exact %.4f cell %.4f uniform %d/%d\n",widths[wi],exact,cell,r.uex,r.un); fflush(stdout);
  }
  long c999=eval_c999(); long c999tot=c999/1000000L, c999err=c999%1000000L;
  if(loglen>0&&logbuf[loglen-1]==',')logbuf[--loglen]=0;
  FILE *f=fopen(outPath,"w");
  if(!f){fprintf(stderr,"cannot open out\n");return 1;}
  fprintf(f,"{\"seed\":%u,\"iters\":%d,\"detach\":%d,\"causal\":%d,\"lam\":%.3f,\"params\":%d,\"trainSec\":%.1f,\"firstPerfectIter\":%d,\"log\":[%s],\"eval\":{%s},\"census999\":{\"tot\":%ld,\"err\":%ld}}\n",
    (unsigned)seed,iters,detach,CAUSAL,LAM,param_count(),trainSec,firstPerfectIter,logbuf,evalbuf,c999tot,c999err);
  fclose(f);
  printf("DONE trainSec %.1f firstPerfectIter %d c999 err %ld/%ld\n",trainSec,firstPerfectIter,c999err,c999tot);
  return 0;
}
