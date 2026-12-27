#define _POSIX_C_SOURCE 199309L
/* nca4pm2-c-train.c — 1D NCA signed-subtraction trainer (cloned from nca-c-train.c v3; freeze in subtraction-design.md).
   Architecture: S=12 state, H=64 hidden, IN=20 one-hot digits + 3*S neighbours = 56, OUT=10. Position W = sign cell (0=a>=b, 1=a<b); positions <W = magnitude digits of |a-b|.
   Train widths 2-4 only (two-wave horizon). --detach K: run K steps forward-only (no grad tape), backprop last T-K. K=0 = full BPTT.
   Build: cc -O3 -march=x86-64-v2 -ffp-contract=off -std=c11 -Wall (strict IEEE, NO fast-math: HR937/938 parity discriminator) -o nca nca-c-train.c -lm
*/
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <time.h>
#include <sys/resource.h>

static const int S=32, H=384, DIG=20, IN=116, OUT=10, T=26;
static int CAUSAL=0;
static int LITE=0;
static float LAM=0.01f;
static const int LASTK=4;
static const float AUXW=0.5f;
static float asyncP=0.5f;
/* HR1017 OPTSCREEN flags (defaults = pm2c champion recipe, inert) */
static float LRSF=1.0f, COOLF=0.0f, GROKL=0.0f, DWDF=0.0f, INITW2F=1.0f;
static int BATCHF=24, MUONF=0;
static int MUONMASK=0, NSIT=5; static float MUONSF=1.0f;
static float DILUTF=1.0f, WHLRF=1.0f; static int MUONUNTIL=0;
static float W1LRF=1.0f, W2LRF=1.0f; static int NTHREADS=1;
/* HR1083 RAM-trade flags (defaults inert = ncabig3 bitwise) */
static int BTTHREADS=1, REUSEBUF=0, PROFILE=0, TAPEB=0;
static int VITAL=0; /* HR1087 L9: read-only vital metrics at log rows (pr2 stable-rank of W1 Gram + param displacement); consumes no RNG, modifies no params */
static float STOP1000=0.0f; /* HR1087 S4: if >0, at iter1000 stop training when W4 cell30 < STOP1000 (lane-scoped threshold; default 0 = inert) */
static double prof_gen=0,prof_detach=0,prof_phase=0,prof_loss=0,prof_bwd=0,prof_par=0,prof_pre=0;
static float *MbW1=NULL,*MbW2=NULL;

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

static uint32_t rng_state;
static uint32_t rng_next(void){
  uint32_t z=(rng_state+=0x6D2B79F5u);
  z=(z^(z>>15))*(z|1u); z^=z+(z^(z<<14))*(z|(z>>7)); z^=(z<<31)|(z>>17);
  return (z^(z>>14));
}
static double rng_dbl(void){ return (rng_next()>>8)*(1.0/16777216.0); }
static void rng_seed(uint32_t s){ rng_state=s?s:1; }

typedef struct { float *W1,*b1,*W2,*b2,*Wh,*bh; } Params;
typedef struct { int W; int a[8],b[8],target[9],cin[9]; } ExSmall;
static Params P,G,Mm,Vv,Eg;
static float *allocf(size_t n){ float *p=(float*)calloc(n,sizeof(float)); if(!p){fprintf(stderr,"OOM\n");exit(1);} return p; }
static void params_alloc(Params *q){
  q->W1=allocf((size_t)H*IN); q->b1=allocf(H); q->W2=allocf((size_t)S*H); q->b2=allocf(S); q->Wh=allocf((size_t)OUT*S); q->bh=allocf(OUT);
}
static void params_zero(Params *q){ memset(q->W1,0,(size_t)H*IN*4); memset(q->b1,0,H*4); memset(q->W2,0,(size_t)S*H*4); memset(q->b2,0,S*4); memset(q->Wh,0,(size_t)OUT*S*4); memset(q->bh,0,OUT*4); }
static void params_init(void){
  params_alloc(&P); params_alloc(&G); params_alloc(&Mm); params_alloc(&Vv); params_alloc(&Eg); MbW1=allocf((size_t)H*IN); MbW2=allocf((size_t)S*H);
  float s1=psqrtf(1.0f/IN), s2=psqrtf(1.0f/H)*0.5f*INITW2F, s3=psqrtf(1.0f/S);
  for(int i=0;i<H*IN;i++)P.W1[i]=(float)((rng_dbl()*2-1)*s1);
  for(int i=0;i<S*H;i++)P.W2[i]=(float)((rng_dbl()*2-1)*s2);
  for(int i=0;i<OUT*S;i++)P.Wh[i]=(float)((rng_dbl()*2-1)*s3);
}
static int param_count(void){ return H*IN+H+S*H+S+OUT*S+OUT; }

static void rand_example(int W,uint32_t *rs,ExSmall *ex){
  /* rs unused placeholder kept simple: uses global rng */
  (void)rs;
  double u=rng_dbl(); ex->W=W;
  if(u<0.025){
    for(int p=0;p<W;p++){ex->a[p]=9;ex->b[p]=0;}
    ex->b[0]=1+(int)(rng_dbl()*3);
    if(rng_dbl()<0.4){ for(int p=0;p<W;p++){int t=ex->a[p];ex->a[p]=ex->b[p];ex->b[p]=t;} }
  } else if(u<0.05){
    for(int p=0;p<W;p++){ex->a[p]=5+(int)(rng_dbl()*5);ex->b[p]=5+(int)(rng_dbl()*5);}
  } else {
    for(int p=0;p<W;p++){ex->a[p]=(int)(rng_dbl()*10);ex->b[p]=(int)(rng_dbl()*10);}
  }
  int c=0; for(int p=0;p<W;p++){ex->cin[p]=c; int d=ex->a[p]-ex->b[p]-c; if(d<0){ex->target[p]=d+10;c=1;}else{ex->target[p]=d;c=0;}}
  ex->cin[W]=0; ex->target[W]=c;
}

/* training workspace, max N=7 (W<=6); thread-local so batchthreads workers each own copies in RAM */
static __thread float *ws_states,*ws_xs,*ws_hs; static __thread uint8_t *ws_masks;
static __thread float *lean_s,*lean_sn,*lean_x,*lean_h;
static __thread Params *tG=NULL; /* per-thread grad accumulator (batchthreads); NULL => use global G */
static void ws_alloc(void){
  ws_states=allocf((size_t)27*7*S); ws_xs=allocf((size_t)26*7*IN); ws_hs=allocf((size_t)26*7*H);
  ws_masks=(uint8_t*)calloc((size_t)26*7,1);
  lean_s=allocf((size_t)7*S); lean_sn=allocf((size_t)7*S); lean_x=allocf((size_t)7*IN); lean_h=allocf((size_t)7*H);
  if(!ws_masks){fprintf(stderr,"OOM\n");exit(1);}
}
static void fill_xo(float *xo,const ExSmall *ex,int p,int N,const float *s){
  for(int j=0;j<IN;j++)xo[j]=0.0f;
  if(p<ex->W){ xo[ex->a[p]]=1.0f; xo[10+ex->b[p]]=1.0f; }
  for(int k=0;k<S;k++){
    xo[DIG+k]=(p>0)?s[(p-1)*S+k]*DILUTF:0.0f;
    xo[DIG+S+k]=s[p*S+k]*DILUTF;
    xo[DIG+2*S+k]=(!CAUSAL&&p<N-1)?s[(p+1)*S+k]*DILUTF:0.0f;
  }
}
static float *curStatesPtr(int t,int N){ return ws_states+(size_t)t*N*S; }

/* detached forward (no recording), init zero, returns final state in lean_s (swapped) */
static void forward_detach(const ExSmall *ex,int steps,int useMask,const uint8_t *masksPtr){
  int W=ex->W,N=W+1; int mi=0;
  memset(lean_s,0,(size_t)N*S*4);
  float *s=lean_s,*sn=lean_sn;
  for(int t=0;t<steps;t++){
    for(int p=0;p<N;p++){
      int mk=masksPtr?masksPtr[mi++]:((!useMask||rng_dbl()<asyncP)?1:0);
      float *xo=lean_x+(size_t)p*IN;
      fill_xo(xo,ex,p,N,s);
      float *ho=lean_h+(size_t)p*H;
      for(int i=0;i<H;i++){float acc=P.b1[i];const float *row=P.W1+(size_t)i*IN; for(int j=0;j<IN;j++)acc+=row[j]*xo[j]; ho[i]=ptanhf(acc);}
      for(int k=0;k<S;k++){
        float acc=P.b2[k];const float *row=P.W2+(size_t)k*H; for(int i=0;i<H;i++)acc+=row[i]*ho[i];
        sn[p*S+k]=mk?ptanhf(s[p*S+k]+acc):s[p*S+k];
      }
    }
    float *tmp=s;s=sn;sn=tmp;
  }
  /* copy final into lean_s buffer start for caller use via lean_final pointer */
  memcpy(lean_s,s,(size_t)N*S*4);
}
/* recorded phase starting from initState (N*S), steps T2 */
static void forward_phase(const ExSmall *ex,int T2,int useMask,const float *initState,const uint8_t *masksPtr){
  int W=ex->W,N=W+1; int mi=0;
  memcpy(curStatesPtr(0,N),initState,(size_t)N*S*4);
  float *s=curStatesPtr(0,N);
  for(int t=0;t<T2;t++){
    float *sn=curStatesPtr(t+1,N);
    for(int p=0;p<N;p++){
      int mk=masksPtr?masksPtr[mi++]:((!useMask||rng_dbl()<asyncP)?1:0);
      ws_masks[(size_t)t*N+p]=(uint8_t)mk;
      float *xo=ws_xs+((size_t)t*N+p)*IN;
      fill_xo(xo,ex,p,N,s);
      float *ho=ws_hs+((size_t)t*N+p)*H;
      for(int i=0;i<H;i++){float acc=P.b1[i];const float *row=P.W1+(size_t)i*IN; for(int j=0;j<IN;j++)acc+=row[j]*xo[j]; ho[i]=ptanhf(acc);}
      for(int k=0;k<S;k++){
        float acc=P.b2[k];const float *row=P.W2+(size_t)k*H; for(int i=0;i<H;i++)acc+=row[i]*ho[i];
        sn[p*S+k]=mk?ptanhf(s[p*S+k]+acc):s[p*S+k];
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
  Params *Gp=tG?tG:&G;
  static __thread float *rb1=NULL,*rb2=NULL,*rb3=NULL;
  float *dS,*dSIn,*dh; int reused=0;
  if(REUSEBUF){
    if(!rb1){ rb1=allocf((size_t)7*S); rb2=allocf((size_t)7*S); rb3=allocf((size_t)7*H); }
    dS=rb1; dSIn=rb2; dh=rb3; memset(dS,0,(size_t)N*S*4); reused=1;
  } else { dS=allocf((size_t)N*S); dSIn=allocf((size_t)N*S); dh=allocf((size_t)N*H); }
  float dlog[OUT];
  /* addHead(T2,1) */
  {
    float *st=curStatesPtr(T2,N);
    for(int p=0;p<N;p++){
      float lg[OUT]; head_logits(st,p,lg);
      float mx=-1e30f; for(int o=0;o<OUT;o++)if(lg[o]>mx)mx=lg[o];
      float sum=0,pr[OUT]; for(int o=0;o<OUT;o++){pr[o]=pexpf(lg[o]-mx);sum+=pr[o];}
      for(int o=0;o<OUT;o++)pr[o]/=sum;
      pr[ex->target[p]]-=1.0f; memcpy(dlog,pr,sizeof(pr));
      for(int o=0;o<OUT;o++){
        float g=dlog[o]/(float)N;
        Gp->bh[o]+=g;
        for(int k=0;k<S;k++){Gp->Wh[(size_t)o*S+k]+=g*st[p*S+k]; dS[p*S+k]+=P.Wh[(size_t)o*S+k]*g;}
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
      float du[32]; float dx[IN]; for(int j=0;j<IN;j++)dx[j]=0.0f;
      float *ho=hh+(size_t)p*H; float *xo=x+(size_t)p*IN;
      for(int k=0;k<S;k++){float snv=sNext[p*S+k]; du[k]=dS[p*S+k]*(1.0f-snv*snv);}
      for(int k=0;k<S;k++){
        Gp->b2[k]+=du[k];
        const float *row=P.W2+(size_t)k*H;
        for(int i=0;i<H;i++){Gp->W2[(size_t)k*H+i]+=du[k]*ho[i]; dh[p*H+i]+=du[k]*row[i];}
      }
      for(int i=0;i<H;i++){
        float dpre=dh[p*H+i]*(1.0f-ho[i]*ho[i]);
        Gp->b1[i]+=dpre;
        float *grow=P.W1; (void)grow; const float *row=P.W1+(size_t)i*IN;
        for(int j=0;j<IN;j++){Gp->W1[(size_t)i*IN+j]+=dpre*xo[j]; dx[j]+=dpre*row[j];}
      }
      for(int k=0;k<S;k++){
        dSIn[p*S+k]+=du[k];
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
        float lg[OUT]; head_logits(st,p,lg);
        float mx=-1e30f; for(int o=0;o<OUT;o++)if(lg[o]>mx)mx=lg[o];
        float sum=0,pr[OUT]; for(int o=0;o<OUT;o++){pr[o]=pexpf(lg[o]-mx);sum+=pr[o];}
        for(int o=0;o<OUT;o++)pr[o]/=sum;
        pr[ex->target[p]]-=1.0f; memcpy(dlog,pr,sizeof(pr));
        for(int o=0;o<OUT;o++){
          float g=dlog[o]*AUXW/(float)N;
          Gp->bh[o]+=g;
          for(int k=0;k<S;k++){Gp->Wh[(size_t)o*S+k]+=g*st[p*S+k]; dS[p*S+k]+=P.Wh[(size_t)o*S+k]*g;}
        }
      }
    }
  }
  if(!reused){free(dS); free(dSIn); free(dh);}
}
static float NSbuf1[384*384],NSbuf2[384*384],NSbuf3[384*384];
static void ns_orth(float *X,int r,int c){
  /* in-place quintic Newton-Schulz (a,b,c Jordan), operates on smaller Gram side */
  float nrm=0.0f; for(int i=0;i<r*c;i++)nrm+=X[i]*X[i]; nrm=psqrtf(nrm)+1e-12f;
  for(int i=0;i<r*c;i++)X[i]/=nrm;
  int tr=(r>c); int gr=tr?c:r;
  float *G=NSbuf3;
  for(int it=0;it<NSIT;it++){
    /* G = (r<=c? X X^T : X^T X) on gr x gr, then X <- aX + b G X + c G(GX) (transpose-aware) */
    for(int i=0;i<gr*gr;i++)G[i]=0.0f;
    if(!tr){ for(int i=0;i<r;i++)for(int j=0;j<r;j++){float s=0.0f;for(int k=0;k<c;k++)s+=X[i*c+k]*X[j*c+k];G[i*r+j]=s;} }
    else { for(int i=0;i<c;i++)for(int j=0;j<c;j++){float s=0.0f;for(int k=0;k<r;k++)s+=X[k*c+i]*X[k*c+j];G[i*c+j]=s;} }
    float *GX=NSbuf1,*GX2=NSbuf2;
    if(!tr){
      for(int i=0;i<r;i++)for(int j=0;j<c;j++){float s=0.0f;for(int k=0;k<r;k++)s+=G[i*r+k]*X[k*c+j];GX[i*c+j]=s;}
      for(int i=0;i<r;i++)for(int j=0;j<c;j++){float s=0.0f;for(int k=0;k<r;k++)s+=G[i*r+k]*GX[k*c+j];GX2[i*c+j]=s;}
      for(int i=0;i<r*c;i++)X[i]=3.4445f*X[i]-4.7750f*GX[i]+2.0315f*GX2[i];
    } else {
      for(int i=0;i<r;i++)for(int j=0;j<c;j++){float s=0.0f;for(int k=0;k<c;k++)s+=X[i*c+k]*G[k*c+j];GX[i*c+j]=s;}
      for(int i=0;i<r;i++)for(int j=0;j<c;j++){float s=0.0f;for(int k=0;k<c;k++)s+=GX[i*c+k]*G[k*c+j];GX2[i*c+j]=s;}
      for(int i=0;i<r*c;i++)X[i]=3.4445f*X[i]-4.7750f*GX[i]+2.0315f*GX2[i];
    }
  }
}
static void adam_step(int step,float lr){
  float b1=0.9f,b2=0.999f;
  float bc1=1.0f-ppowf(b1,(float)step),bc2=1.0f-ppowf(b2,(float)step);
  float *arrs[6]={P.W1,P.b1,P.W2,P.b2,P.Wh,P.bh};
  float *garrs[6]={G.W1,G.b1,G.W2,G.b2,G.Wh,G.bh};
  float *marrs[6]={Mm.W1,Mm.b1,Mm.W2,Mm.b2,Mm.Wh,Mm.bh};
  float *varrs[6]={Vv.W1,Vv.b1,Vv.W2,Vv.b2,Vv.Wh,Vv.bh};
  float *egarrs[6]={Eg.W1,Eg.b1,Eg.W2,Eg.b2,Eg.Wh,Eg.bh};
  int sizes[6]={H*IN,H,S*H,S,OUT*S,OUT};
  for(int a=0;a<6;a++){
    float lrA=(a>=4)?lr*WHLRF:(a==0?lr*W1LRF:(a==2?lr*W2LRF:lr));
    if((MUONMASK&(a==0?1:(a==2?2:0)))!=0&&(MUONUNTIL==0||step<=MUONUNTIL)){
      float *mb=(a==0?MbW1:MbW2); int r=(a==0?H:S), c=(a==0?IN:H);
      float *tmp=NSbuf2; (void)tmp;
      static float hold[384*384];
      for(int i=0;i<sizes[a];i++){ mb[i]=0.95f*mb[i]+garrs[a][i]; hold[i]=mb[i]; }
      ns_orth(hold,r,c);
      float sc=lr*MUONSF*(a==0?W1LRF:W2LRF)*psqrtf((float)(r>c?r:c));
      for(int i=0;i<sizes[a];i++) arrs[a][i]-=sc*hold[i];
      continue;
    }
    for(int i=0;i<sizes[a];i++){
      float g=garrs[a][i];
      if(GROKL>0.0f){ egarrs[a][i]=0.98f*egarrs[a][i]+0.02f*g; g=g+GROKL*egarrs[a][i]; }
      if(DWDF>0.0f) arrs[a][i]-=lrA*DWDF*arrs[a][i];
      marrs[a][i]=b1*marrs[a][i]+(1-b1)*g;
      varrs[a][i]=b2*varrs[a][i]+(1-b2)*g*g;
      float mh=marrs[a][i]/bc1, vh=varrs[a][i]/bc2;
      arrs[a][i]-=lrA*mh/(psqrtf(vh)+1e-8f);
    }
  }
}
static void grad_zero(void){ params_zero(&G); }
static void grad_scale(float inv){ float *garrs[6]={G.W1,G.b1,G.W2,G.b2,G.Wh,G.bh}; int sizes[6]={H*IN,H,S*H,S,OUT*S,OUT}; for(int a=0;a<6;a++)for(int i=0;i<sizes[a];i++)garrs[a][i]*=inv; }

/* HR1087 L9 vital helpers: pr2 = tr(G)^2 / ||G||_F^2, G = W1^T W1 (116x116); rank-1 => 1. Pinned definition, l9-eval-contract.md */
static float *vitalG=NULL;
static float pr2_w1(void){
  if(!vitalG)vitalG=allocf((size_t)IN*IN);
  for(int a=0;a<IN;a++)for(int b=0;b<IN;b++){ float s=0; for(int i=0;i<H;i++)s+=P.W1[(size_t)i*IN+a]*P.W1[(size_t)i*IN+b]; vitalG[a*IN+b]=s; }
  double tr=0,fr=0; for(int a=0;a<IN;a++){ tr+=vitalG[a*IN+a]; for(int b=0;b<IN;b++){ double v=vitalG[a*IN+b]; fr+=v*v; } }
  return fr>0?(float)(tr*tr/fr):0.0f;
}
static Params prevP; static int prevInit=0;
static void snapshot_prev(void){
  if(!prevInit){ params_alloc(&prevP); prevInit=1; }
  memcpy(prevP.W1,P.W1,(size_t)H*IN*4); memcpy(prevP.b1,P.b1,H*4); memcpy(prevP.W2,P.W2,(size_t)S*H*4); memcpy(prevP.b2,P.b2,S*4); memcpy(prevP.Wh,P.Wh,(size_t)OUT*S*4); memcpy(prevP.bh,P.bh,OUT*4);
}
static float disp_prev(void){
  if(!prevInit){ snapshot_prev(); return 0.0f; }
  float *pa[6]={P.W1,P.b1,P.W2,P.b2,P.Wh,P.bh}; float *pb[6]={prevP.W1,prevP.b1,prevP.W2,prevP.b2,prevP.Wh,prevP.bh};
  int sz[6]={H*IN,H,S*H,S,OUT*S,OUT};
  double num=0,den=0;
  for(int a=0;a<6;a++)for(int i=0;i<sz[a];i++){ double d=(double)pa[a][i]-(double)pb[a][i]; num+=d*d; double v=pa[a][i]; den+=v*v; }
  snapshot_prev();
  return den>0?(float)(psqrtf((float)num)/psqrtf((float)den)):0.0f;
}

/* eval lean sync for arbitrary W (allocates per call) */
typedef struct { int W; int *a,*b,*target,*cin; int type; } ExBig; /* type 0 uniform 1 high 2 chain */
static void eval_lean(const ExBig *ex,int steps,float *outState){
  int W=ex->W,N=W+1;
  static __thread float *ev_s=NULL,*ev_sn=NULL,*ev_x=NULL,*ev_h=NULL; static __thread int evcap=0;
  float *s,*sn,*x,*h; int reused=0;
  if(REUSEBUF){
    if(evcap<N){ free(ev_s);free(ev_sn);free(ev_x);free(ev_h);
      ev_s=(float*)calloc((size_t)N*S,4); ev_sn=(float*)calloc((size_t)N*S,4); ev_x=(float*)calloc((size_t)N*IN,4); ev_h=(float*)calloc((size_t)N*H,4);
      if(!ev_s||!ev_sn||!ev_x||!ev_h){fprintf(stderr,"OOM eval\n");exit(1);}
      evcap=N; }
    s=ev_s; sn=ev_sn; x=ev_x; h=ev_h; memset(s,0,(size_t)N*S*4); reused=1;
  } else {
    s=(float*)calloc((size_t)N*S,4); sn=(float*)calloc((size_t)N*S,4); x=(float*)calloc((size_t)N*IN,4); h=(float*)calloc((size_t)N*H,4);
    if(!s||!sn||!x||!h){fprintf(stderr,"OOM eval\n");exit(1);}
  }
  for(int t=0;t<steps;t++){
    for(int p=0;p<N;p++){
      float *xo=x+(size_t)p*IN; for(int j=0;j<IN;j++)xo[j]=0.0f;
      if(p<W){xo[ex->a[p]]=1.0f;xo[10+ex->b[p]]=1.0f;}
      for(int k=0;k<S;k++){xo[DIG+k]=(p>0)?s[(p-1)*S+k]*DILUTF:0.0f; xo[DIG+S+k]=s[p*S+k]*DILUTF; xo[DIG+2*S+k]=(!CAUSAL&&p<N-1)?s[(p+1)*S+k]*DILUTF:0.0f;}
      float *ho=h+(size_t)p*H;
      for(int i=0;i<H;i++){float acc=P.b1[i];const float *row=P.W1+(size_t)i*IN; for(int j=0;j<IN;j++)acc+=row[j]*xo[j]; ho[i]=ptanhf(acc);}
      for(int k=0;k<S;k++){float acc=P.b2[k];const float *row=P.W2+(size_t)k*H; for(int i=0;i<H;i++)acc+=row[i]*ho[i]; sn[p*S+k]=ptanhf(s[p*S+k]+acc);}
    }
    float *tmp=s;s=sn;sn=tmp;
  }
  memcpy(outState,s,(size_t)N*S*4);
  if(!reused){free(s);free(sn);free(x);free(h);}
}
static void gen_tagged(int W,uint32_t *rs,ExBig *ex){
  ex->W=W; ex->a=(int*)malloc(W*4); ex->b=(int*)malloc(W*4); ex->target=(int*)malloc((W+1)*4); ex->cin=(int*)malloc((W+1)*4);
  uint32_t st=*rs;
  #define RD() ({ uint32_t z=(st+=0x6D2B79F5u); z=(z^(z>>15))*(z|1u); z^=z+(z^(z<<14))*(z|(z>>7)); z=(z^(z>>14)); z; })
  #define RDBL() ((RD()>>8)*(1.0/16777216.0))
  double u=RDBL();
  if(u<0.025){ ex->type=2; for(int p=0;p<W;p++){ex->a[p]=9;ex->b[p]=0;} ex->b[0]=1+(int)(RDBL()*3); if(RDBL()<0.4){for(int p=0;p<W;p++){int t=ex->a[p];ex->a[p]=ex->b[p];ex->b[p]=t;}} }
  else if(u<0.05){ ex->type=1; for(int p=0;p<W;p++){ex->a[p]=5+(int)(RDBL()*5);ex->b[p]=5+(int)(RDBL()*5);} }
  else { ex->type=0; for(int p=0;p<W;p++){ex->a[p]=(int)(RDBL()*10);ex->b[p]=(int)(RDBL()*10);} }
  *rs=st;
  int c=0; for(int p=0;p<W;p++){ex->cin[p]=c; int d=ex->a[p]-ex->b[p]-c; if(d<0){ex->target[p]=d+10;c=1;}else{ex->target[p]=d;c=0;}}
  ex->cin[W]=0; ex->target[W]=c;
  #undef RD
  #undef RDBL
}
typedef struct { int n,exact,errCells,cells; int un,uex,hn,hex,cn,cex; } EvalRes;
static EvalRes eval_strat(int W,int n,uint32_t seed){
  EvalRes R; memset(&R,0,sizeof(R)); R.n=n;
  uint32_t rs=seed?seed:1;
  int steps=T>4*W+10?T:4*W+10;
  ExBig *cases=(ExBig*)malloc((size_t)n*sizeof(ExBig));
  int *caseOk=(int*)malloc((size_t)n*sizeof(int));
  int *caseErr=(int*)malloc((size_t)n*sizeof(int));
  for(int i=0;i<n;i++) gen_tagged(W,&rs,&cases[i]);
  #pragma omp parallel for num_threads(NTHREADS) schedule(dynamic)
  for(int i=0;i<n;i++){
    float *state=(float*)calloc((size_t)(W+1)*S,4);
    eval_lean(&cases[i],steps,state);
    int ok=1; int err=0;
    for(int p=0;p<W+1;p++){
      int am; ce_loss_argmax(state,p,cases[i].target[p],&am);
      if(am!=cases[i].target[p]){ok=0;err++;}
    }
    caseOk[i]=ok; caseErr[i]=err;
    free(state);
  }
  for(int i=0;i<n;i++){
    int ok=caseOk[i]; R.errCells+=caseErr[i]; R.cells+=(W+1);
    if(cases[i].type==0){R.un++; if(ok)R.uex++;} else if(cases[i].type==1){R.hn++; if(ok)R.hex++;} else {R.cn++; if(ok)R.cex++;}
    if(ok)R.exact++;
    free(cases[i].a);free(cases[i].b);free(cases[i].target);free(cases[i].cin);
  }
  free(cases);free(caseOk);free(caseErr);
  return R;
}
static long eval_c999(void){
  long tot=0,err=0;
  int specs[2][2]={{100,60},{1000,20}};
  for(int si=0;si<2;si++){
    int W=specs[si][0],n=specs[si][1];
    uint32_t rs=4242;
    int steps=T>4*W+10?T:4*W+10;
    float *state=(float*)malloc((size_t)(W+1)*S*4);
    for(int i=0;i<n;i++){
      ExBig ex; gen_tagged(W,&rs,&ex);
      eval_lean(&ex,steps,state);
      for(int p=0;p<W;p++)if(ex.cin[p]==1){int am;ce_loss_argmax(state,p,ex.target[p],&am);tot++; if(am!=ex.target[p])err++;}
      free(ex.a);free(ex.b);free(ex.target);free(ex.cin);
    }
    free(state);
  }
  return tot*1000000L+err;
}
static double now_sec(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); return ts.tv_sec+ts.tv_nsec*1e-9; }

int main(int argc,char **argv){
  uint32_t seed=12345; int iters=18000; int detach=0;
  const char *outPath="nca-out.json"; const char *wPath="nca-weights.bin";
  for(int i=1;i<argc;i++){
    if(!strcmp(argv[i],"--seed")&&i+1<argc)seed=(uint32_t)strtoul(argv[++i],NULL,10);
    else if(!strcmp(argv[i],"--iters")&&i+1<argc)iters=atoi(argv[++i]);
    else if(!strcmp(argv[i],"--detach")&&i+1<argc)detach=atoi(argv[++i]);
    else if(!strcmp(argv[i],"--causal"))CAUSAL=1;
    else if(!strcmp(argv[i],"--lite"))LITE=1;
    else if(!strcmp(argv[i],"--lam")&&i+1<argc)LAM=(float)atof(argv[++i]);
    else if(!strcmp(argv[i],"--lrscale")&&i+1<argc)LRSF=(float)atof(argv[++i]);
    else if(!strcmp(argv[i],"--cool")&&i+1<argc)COOLF=(float)atof(argv[++i]);
    else if(!strcmp(argv[i],"--grok")&&i+1<argc)GROKL=(float)atof(argv[++i]);
    else if(!strcmp(argv[i],"--dwd")&&i+1<argc)DWDF=(float)atof(argv[++i]);
    else if(!strcmp(argv[i],"--batch")&&i+1<argc)BATCHF=atoi(argv[++i]);
    else if(!strcmp(argv[i],"--initw2")&&i+1<argc)INITW2F=(float)atof(argv[++i]);
    else if(!strcmp(argv[i],"--muon")){MUONF=1;MUONMASK=3;}
    else if(!strcmp(argv[i],"--muonw1")){MUONF=1;MUONMASK=1;}
    else if(!strcmp(argv[i],"--muonw2")){MUONF=1;MUONMASK=2;}
    else if(!strcmp(argv[i],"--muonscale")&&i+1<argc)MUONSF=(float)atof(argv[++i]);
    else if(!strcmp(argv[i],"--nsiters")&&i+1<argc)NSIT=atoi(argv[++i]);
    else if(!strcmp(argv[i],"--dilute")&&i+1<argc)DILUTF=(float)atof(argv[++i]);
    else if(!strcmp(argv[i],"--whlr")&&i+1<argc)WHLRF=(float)atof(argv[++i]);
    else if(!strcmp(argv[i],"--muonuntil")&&i+1<argc)MUONUNTIL=atoi(argv[++i]);
    else if(!strcmp(argv[i],"--w1lr")&&i+1<argc)W1LRF=(float)atof(argv[++i]);
    else if(!strcmp(argv[i],"--w2lr")&&i+1<argc)W2LRF=(float)atof(argv[++i]);
    else if(!strcmp(argv[i],"--threads")&&i+1<argc)NTHREADS=atoi(argv[++i]);
    else if(!strcmp(argv[i],"--batchthreads")&&i+1<argc)BTTHREADS=atoi(argv[++i]);
    else if(!strcmp(argv[i],"--tapebitwise"))TAPEB=1;
    else if(!strcmp(argv[i],"--vital"))VITAL=1;
    else if(!strcmp(argv[i],"--stop1000")&&i+1<argc)STOP1000=(float)atof(argv[++i]);
    else if(!strcmp(argv[i],"--reusebuf"))REUSEBUF=1;
    else if(!strcmp(argv[i],"--profile"))PROFILE=1;
    else if(!strcmp(argv[i],"--out")&&i+1<argc)outPath=argv[++i];
    else if(!strcmp(argv[i],"--weights")&&i+1<argc)wPath=argv[++i];
  }
  int T2=T-detach; if(T2<1){fprintf(stderr,"detach>=T\n");return 2;}
  const int BATCH=BATCHF;
  const float LR=0.003f;
  rng_seed(seed);
  params_init();
  ws_alloc();
  double t0=now_sec();
  int auxIdx=(T-6>=detach)?(T-6-detach):-1;
  /* log rows stored in temp file lines */
  char logbuf[65536]; logbuf[0]=0; size_t loglen=0;
  int firstPerfectIter=-1;
  int stopNow=0; /* HR1087 S4 prescreen-stop (default inert) */
  for(int it=1;it<=iters;it++){
    asyncP=(it>(int)(iters*0.75))?1.0f:0.5f;
    grad_zero();
    double totL=0;
    if(TAPEB&&BTTHREADS>1&&BATCH<=64){
      /* HR1083 tape-bitwise: forwards parallel (tapes parked in RAM), backward sequential in original order => bitwise identical */
      static ExSmall pd_ex[64];
      static uint8_t pd_md[64][26*7],pd_mp[64][26*7];
      static float *tapeS=NULL,*tapeX=NULL,*tapeH=NULL; static uint8_t *tapeM=NULL;
      static double *bloss=NULL;
      if(!tapeS){ tapeS=(float*)malloc((size_t)BATCH*27*7*S*4); tapeX=(float*)malloc((size_t)BATCH*26*7*IN*4); tapeH=(float*)malloc((size_t)BATCH*26*7*H*4); tapeM=(uint8_t*)malloc((size_t)BATCH*26*7); bloss=(double*)malloc((size_t)BATCH*sizeof(double)); }
      double tp0=now_sec();
      for(int b=0;b<BATCH;b++){
        int W=2+(int)(rng_dbl()*3); int N=W+1;
        rand_example(W,NULL,&pd_ex[b]);
        for(int t=0;t<detach;t++)for(int p=0;p<N;p++)pd_md[b][t*N+p]=(uint8_t)(rng_dbl()<asyncP?1:0);
        for(int t=0;t<T2;t++)for(int p=0;p<N;p++)pd_mp[b][t*N+p]=(uint8_t)(rng_dbl()<asyncP?1:0);
      }
      prof_pre+=now_sec()-tp0;
      double tc0=now_sec();
      #pragma omp parallel num_threads(BTTHREADS)
      {
        if(!ws_states)ws_alloc();
        #pragma omp for schedule(dynamic)
        for(int b=0;b<BATCH;b++){
          ExSmall *ex=&pd_ex[b]; int N=ex->W+1;
          float *initState; float zeroInit[7*32]; memset(zeroInit,0,sizeof(zeroInit));
          if(detach>0){ forward_detach(ex,detach,1,pd_md[b]); initState=lean_s; }
          else initState=zeroInit;
          forward_phase(ex,T2,1,initState,pd_mp[b]);
          float *st=curStatesPtr(T2,N); double L=0;
          for(int p=0;p<N;p++)L+=ce_loss_argmax(st,p,ex->target[p],NULL);
          bloss[b]=L/N;
          memcpy(tapeS+(size_t)b*27*7*S,ws_states,(size_t)27*7*S*4);
          memcpy(tapeX+(size_t)b*26*7*IN,ws_xs,(size_t)26*7*IN*4);
          memcpy(tapeH+(size_t)b*26*7*H,ws_hs,(size_t)26*7*H*4);
          memcpy(tapeM+(size_t)b*26*7,ws_masks,(size_t)26*7);
        }
      }
      prof_par+=now_sec()-tc0;
      for(int b=0;b<BATCH;b++){
        totL+=bloss[b];
        memcpy(ws_states,tapeS+(size_t)b*27*7*S,(size_t)27*7*S*4);
        memcpy(ws_xs,tapeX+(size_t)b*26*7*IN,(size_t)26*7*IN*4);
        memcpy(ws_hs,tapeH+(size_t)b*26*7*H,(size_t)26*7*H*4);
        memcpy(ws_masks,tapeM+(size_t)b*26*7,(size_t)26*7);
        Params *saveT=tG; tG=NULL;
        backward_phase(&pd_ex[b],T2,auxIdx,pd_ex[b].W+1);
        tG=saveT;
      }
    } else if(BTTHREADS>1&&BATCH<=64){
      /* HR1083: pre-draw examples+masks into RAM in exact sequential RNG order; parallel compute; per-example grad slots in RAM; fixed-order reduction */
      static ExSmall pd_ex[64];
      static uint8_t pd_md[64][26*7],pd_mp[64][26*7];
      static Params *slots=NULL; static double *bloss=NULL;
      if(!slots){ slots=(Params*)malloc((size_t)BATCH*sizeof(Params)); bloss=(double*)malloc((size_t)BATCH*sizeof(double)); for(int b=0;b<BATCH;b++)params_alloc(&slots[b]); }
      double tp0=now_sec();
      for(int b=0;b<BATCH;b++){
        int W=2+(int)(rng_dbl()*3); int N=W+1;
        rand_example(W,NULL,&pd_ex[b]);
        for(int t=0;t<detach;t++)for(int p=0;p<N;p++)pd_md[b][t*N+p]=(uint8_t)(rng_dbl()<asyncP?1:0);
        for(int t=0;t<T2;t++)for(int p=0;p<N;p++)pd_mp[b][t*N+p]=(uint8_t)(rng_dbl()<asyncP?1:0);
      }
      prof_pre+=now_sec()-tp0;
      double tc0=now_sec();
      #pragma omp parallel num_threads(BTTHREADS)
      {
        if(!ws_states)ws_alloc();
        if(!tG){ tG=(Params*)malloc(sizeof(Params)); params_alloc(tG); }
        #pragma omp for schedule(dynamic)
        for(int b=0;b<BATCH;b++){
          ExSmall *ex=&pd_ex[b]; int N=ex->W+1;
          params_zero(tG);
          float *initState; float zeroInit[7*32]; memset(zeroInit,0,sizeof(zeroInit));
          if(detach>0){ forward_detach(ex,detach,1,pd_md[b]); initState=lean_s; }
          else initState=zeroInit;
          forward_phase(ex,T2,1,initState,pd_mp[b]);
          float *st=curStatesPtr(T2,N); double L=0;
          for(int p=0;p<N;p++)L+=ce_loss_argmax(st,p,ex->target[p],NULL);
          bloss[b]=L/N;
          backward_phase(ex,T2,auxIdx,N);
          Params *sl=&slots[b];
          memcpy(sl->W1,tG->W1,(size_t)H*IN*4); memcpy(sl->b1,tG->b1,H*4); memcpy(sl->W2,tG->W2,(size_t)S*H*4); memcpy(sl->b2,tG->b2,S*4); memcpy(sl->Wh,tG->Wh,(size_t)OUT*S*4); memcpy(sl->bh,tG->bh,OUT*4);
        }
      }
      prof_par+=now_sec()-tc0;
      for(int b=0;b<BATCH;b++)totL+=bloss[b];
      for(int b=0;b<BATCH;b++){ Params *sl=&slots[b];
        for(int i=0;i<H*IN;i++)G.W1[i]+=sl->W1[i];
        for(int i=0;i<H;i++)G.b1[i]+=sl->b1[i];
        for(int i=0;i<S*H;i++)G.W2[i]+=sl->W2[i];
        for(int i=0;i<S;i++)G.b2[i]+=sl->b2[i];
        for(int i=0;i<OUT*S;i++)G.Wh[i]+=sl->Wh[i];
        for(int i=0;i<OUT;i++)G.bh[i]+=sl->bh[i];
      }
    } else {
    for(int b=0;b<BATCH;b++){
      double tg0=now_sec();
      int W=2+(int)(rng_dbl()*3);
      ExSmall ex; rand_example(W,NULL,&ex);
      prof_gen+=now_sec()-tg0;
      int N=W+1;
      float *initState;
      float zeroInit[7*32]; memset(zeroInit,0,sizeof(zeroInit));
      double td0=now_sec();
      if(detach>0){ forward_detach(&ex,detach,1,NULL); initState=lean_s; }
      else initState=zeroInit;
      prof_detach+=now_sec()-td0;
      double tp1=now_sec();
      forward_phase(&ex,T2,1,initState,NULL);
      prof_phase+=now_sec()-tp1;
      float *st=curStatesPtr(T2,N); double L=0;
      double tl0=now_sec();
      for(int p=0;p<N;p++)L+=ce_loss_argmax(st,p,ex.target[p],NULL);
      prof_loss+=now_sec()-tl0;
      totL+=L/N;
      double tb0=now_sec();
      backward_phase(&ex,T2,auxIdx,N);
      prof_bwd+=now_sec()-tb0;
    }
    }
    grad_scale(1.0f/BATCH);
    float lrBase=LR*LRSF;
    float lr=lrBase*(it>(int)(iters*0.7)?0.3f:1.0f);
    if(COOLF>0.0f){ int cs=(int)(iters*(1.0f-COOLF)); if(it>cs){ float fr=(float)(it-cs)/((float)iters*COOLF); if(fr>1.0f)fr=1.0f; lr=lrBase*(1.0f-fr);} else lr=lrBase; }
    adam_step(it,lr);
    if(it%1000==0||it==1){
      /* quick W4 eval n=30 tagged seed 999 fresh */
      EvalRes q=eval_strat(4,30,999);
      double el=now_sec()-t0;
      if(firstPerfectIter<0&&q.exact==q.n)firstPerfectIter=it;
      char line[256]; int ll=snprintf(line,sizeof(line),"{\"iter\":%d,\"loss\":%.4f,\"W4exact30\":%d,\"W4cell30\":%.4f,\"elapsed\":%.1f}",it,totL/BATCH,q.exact,q.n?q.cells?1.0-(double)q.errCells/(double)q.cells:0:0,el);
      if(VITAL){ float pr=pr2_w1(); float dsp=disp_prev(); ll--; ll+=snprintf(line+ll,sizeof(line)-ll,",\"pr2\":%.3f,\"disp\":%.4f}",pr,dsp); }
      if(loglen+ll+2<sizeof(logbuf)){memcpy(logbuf+loglen,line,ll);loglen+=ll;logbuf[loglen++]=',';logbuf[loglen]=0;}
      printf("iter %d loss %.4f W4exact30 %d cell %.3f elapsed %.1fs\n",it,totL/BATCH,q.exact,q.cells?1.0-(double)q.errCells/(double)q.cells:0,el); fflush(stdout);
      if(STOP1000>0.0f&&it==1000){ double c30=q.cells?1.0-(double)q.errCells/(double)q.cells:0; if(c30<(double)STOP1000){ printf("STOP1000 triggered iter1000 cell30 %.4f < %.3f\n",c30,(double)STOP1000); fflush(stdout); stopNow=1; } }
    }
    if(stopNow)break;
  }
  double trainSec=now_sec()-t0;
  /* weights out */
  {
    FILE *f=fopen(wPath,"wb");
    if(f){fwrite(P.W1,4,H*IN,f);fwrite(P.b1,4,H,f);fwrite(P.W2,4,S*H,f);fwrite(P.b2,4,S,f);fwrite(P.Wh,4,OUT*S,f);fwrite(P.bh,4,OUT,f);fclose(f);}
  }
  int widths[]={4,6,7,16,100,1000};
  int ns[]={60,60,60,60,60,20};
  char evalbuf[8192]; int eoff=0;
  for(int wi=0;wi<(LITE?5:6);wi++){
    EvalRes r=eval_strat(widths[wi],ns[wi],4242);
    double exact=r.n?(double)r.exact/r.n:0, cell=r.cells?1.0-(double)r.errCells/r.cells:0;
    int ll=snprintf(evalbuf+eoff,sizeof(evalbuf)-eoff,"%s\"%d\":{\"exact\":%.4f,\"cell\":%.4f,\"uniformExact\":\"%d/%d\",\"highExact\":\"%d/%d\",\"chainExact\":\"%d/%d\"}",wi?",":"",widths[wi],exact,cell,r.uex,r.un,r.hex,r.hn,r.cex,r.cn);
    if(ll>0)eoff+=ll;
    printf("eval W%d exact %.4f cell %.4f uniform %d/%d\n",widths[wi],exact,cell,r.uex,r.un); fflush(stdout);
  }
  long c999=LITE?0:eval_c999(); long c999tot=c999/1000000L, c999err=c999%1000000L;
  if(loglen>0&&logbuf[loglen-1]==',')logbuf[--loglen]=0;
  FILE *f=fopen(outPath,"w");
  if(!f){fprintf(stderr,"cannot open out\n");return 1;}
  fprintf(f,"{\"seed\":%u,\"iters\":%d,\"detach\":%d,\"causal\":%d,\"lam\":%.3f,\"dilute\":%.3f,\"whlr\":%.3f,\"muonuntil\":%d,\"w1lr\":%.3f,\"w2lr\":%.3f,\"threads\":%d,\"params\":%d,\"trainSec\":%.1f,\"firstPerfectIter\":%d,\"log\":[%s],\"eval\":{%s},\"census999\":{\"tot\":%ld,\"err\":%ld}}\n",
    (unsigned)seed,iters,detach,CAUSAL,LAM,DILUTF,WHLRF,MUONUNTIL,W1LRF,W2LRF,NTHREADS,param_count(),trainSec,firstPerfectIter,logbuf,evalbuf,c999tot,c999err);
  fclose(f);
  printf("DONE trainSec %.1f firstPerfectIter %d c999 err %ld/%ld lite %d\n",trainSec,firstPerfectIter,c999err,c999tot,LITE);
  printf("PROFILE gen %.3f detach %.3f phase %.3f loss %.3f bwd %.3f pre %.3f par %.3f trainSec %.1f\n",prof_gen,prof_detach,prof_phase,prof_loss,prof_bwd,prof_pre,prof_par,trainSec); fflush(stdout);
  { struct rusage ru; if(getrusage(RUSAGE_SELF,&ru)==0)printf("RSSKB maxrss %ld\n",(long)ru.ru_maxrss); fflush(stdout); }
  return 0;
}
