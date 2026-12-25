#define _POSIX_C_SOURCE 199309L
/* nca-sub-inspect.c — 1D NCA signed-subtraction trainer (cloned from nca-c-train.c v3; freeze in subtraction-design.md).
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

static const int S=12, H=64, DIG=20, IN=56, OUT=10, T=26;
static int CAUSAL=0;
static int LITE=0;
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
static Params P,G,Mm,Vv;
static float *allocf(size_t n){ float *p=(float*)calloc(n,sizeof(float)); if(!p){fprintf(stderr,"OOM\n");exit(1);} return p; }
static void params_alloc(Params *q){
  q->W1=allocf((size_t)H*IN); q->b1=allocf(H); q->W2=allocf((size_t)S*H); q->b2=allocf(S); q->Wh=allocf((size_t)OUT*S); q->bh=allocf(OUT);
}
static void params_zero(Params *q){ memset(q->W1,0,(size_t)H*IN*4); memset(q->b1,0,H*4); memset(q->W2,0,(size_t)S*H*4); memset(q->b2,0,S*4); memset(q->Wh,0,(size_t)OUT*S*4); memset(q->bh,0,OUT*4); }
static void params_init(void){
  params_alloc(&P); params_alloc(&G); params_alloc(&Mm); params_alloc(&Vv);
  float s1=psqrtf(1.0f/IN), s2=psqrtf(1.0f/H)*0.5f, s3=psqrtf(1.0f/S);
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
  int sgn=0; for(int p=W-1;p>=0;p--){if(ex->a[p]!=ex->b[p]){sgn=(ex->a[p]<ex->b[p])?1:0;break;}}
  int c=0; for(int p=0;p<W;p++){int X=sgn?ex->b[p]:ex->a[p]; int Y=sgn?ex->a[p]:ex->b[p]; ex->cin[p]=c; int d=X-Y-c; if(d<0){ex->target[p]=d+10;c=1;}else{ex->target[p]=d;c=0;}}
  ex->cin[W]=0; ex->target[W]=sgn;
}

/* training workspace, max N=7 (W<=6) */
static float *ws_states,*ws_xs,*ws_hs; static uint8_t *ws_masks;
static float *lean_s,*lean_sn,*lean_x,*lean_h;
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
    xo[DIG+k]=(p>0)?s[(p-1)*S+k]:0.0f;
    xo[DIG+S+k]=s[p*S+k];
    xo[DIG+2*S+k]=(!CAUSAL&&p<N-1)?s[(p+1)*S+k]:0.0f;
  }
}
static float *curStatesPtr(int t,int N){ return ws_states+(size_t)t*N*S; }

/* detached forward (no recording), init zero, returns final state in lean_s (swapped) */
static void forward_detach(const ExSmall *ex,int steps,int useMask){
  int W=ex->W,N=W+1;
  memset(lean_s,0,(size_t)N*S*4);
  float *s=lean_s,*sn=lean_sn;
  for(int t=0;t<steps;t++){
    for(int p=0;p<N;p++){
      int mk=(!useMask||rng_dbl()<asyncP)?1:0;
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
static void forward_phase(const ExSmall *ex,int T2,int useMask,const float *initState){
  int W=ex->W,N=W+1;
  memcpy(curStatesPtr(0,N),initState,(size_t)N*S*4);
  float *s=curStatesPtr(0,N);
  for(int t=0;t<T2;t++){
    float *sn=curStatesPtr(t+1,N);
    for(int p=0;p<N;p++){
      int mk=(!useMask||rng_dbl()<asyncP)?1:0;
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
  float *dS=allocf((size_t)N*S),*dSIn=allocf((size_t)N*S),*dh=allocf((size_t)N*H);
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
      float du[12]; float dx[IN]; for(int j=0;j<IN;j++)dx[j]=0.0f;
      float *ho=hh+(size_t)p*H; float *xo=x+(size_t)p*IN;
      for(int k=0;k<S;k++){float snv=sNext[p*S+k]; du[k]=dS[p*S+k]*(1.0f-snv*snv);}
      for(int k=0;k<S;k++){
        G.b2[k]+=du[k];
        const float *row=P.W2+(size_t)k*H;
        for(int i=0;i<H;i++){G.W2[(size_t)k*H+i]+=du[k]*ho[i]; dh[p*H+i]+=du[k]*row[i];}
      }
      for(int i=0;i<H;i++){
        float dpre=dh[p*H+i]*(1.0f-ho[i]*ho[i]);
        G.b1[i]+=dpre;
        float *grow=P.W1; (void)grow; const float *row=P.W1+(size_t)i*IN;
        for(int j=0;j<IN;j++){G.W1[(size_t)i*IN+j]+=dpre*xo[j]; dx[j]+=dpre*row[j];}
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
  float *arrs[6]={P.W1,P.b1,P.W2,P.b2,P.Wh,P.bh};
  float *garrs[6]={G.W1,G.b1,G.W2,G.b2,G.Wh,G.bh};
  float *marrs[6]={Mm.W1,Mm.b1,Mm.W2,Mm.b2,Mm.Wh,Mm.bh};
  float *varrs[6]={Vv.W1,Vv.b1,Vv.W2,Vv.b2,Vv.Wh,Vv.bh};
  int sizes[6]={H*IN,H,S*H,S,OUT*S,OUT};
  for(int a=0;a<6;a++){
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
static void grad_scale(float inv){ float *garrs[6]={G.W1,G.b1,G.W2,G.b2,G.Wh,G.bh}; int sizes[6]={H*IN,H,S*H,S,OUT*S,OUT}; for(int a=0;a<6;a++)for(int i=0;i<sizes[a];i++)garrs[a][i]*=inv; }

/* eval lean sync for arbitrary W (allocates per call) */
typedef struct { int W; int *a,*b,*target,*cin; int type; } ExBig; /* type 0 uniform 1 high 2 chain */
static void eval_lean(const ExBig *ex,int steps,float *outState){
  int W=ex->W,N=W+1;
  float *s=(float*)calloc((size_t)N*S,4),*sn=(float*)calloc((size_t)N*S,4),*x=(float*)calloc((size_t)N*IN,4),*h=(float*)calloc((size_t)N*H,4);
  if(!s||!sn||!x||!h){fprintf(stderr,"OOM eval\n");exit(1);}
  for(int t=0;t<steps;t++){
    for(int p=0;p<N;p++){
      float *xo=x+(size_t)p*IN; for(int j=0;j<IN;j++)xo[j]=0.0f;
      if(p<W){xo[ex->a[p]]=1.0f;xo[10+ex->b[p]]=1.0f;}
      for(int k=0;k<S;k++){xo[DIG+k]=(p>0)?s[(p-1)*S+k]:0.0f; xo[DIG+S+k]=s[p*S+k]; xo[DIG+2*S+k]=(!CAUSAL&&p<N-1)?s[(p+1)*S+k]:0.0f;}
      float *ho=h+(size_t)p*H;
      for(int i=0;i<H;i++){float acc=P.b1[i];const float *row=P.W1+(size_t)i*IN; for(int j=0;j<IN;j++)acc+=row[j]*xo[j]; ho[i]=ptanhf(acc);}
      for(int k=0;k<S;k++){float acc=P.b2[k];const float *row=P.W2+(size_t)k*H; for(int i=0;i<H;i++)acc+=row[i]*ho[i]; sn[p*S+k]=ptanhf(s[p*S+k]+acc);}
    }
    float *tmp=s;s=sn;sn=tmp;
  }
  memcpy(outState,s,(size_t)N*S*4);
  free(s);free(sn);free(x);free(h);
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
  int sgn=0; for(int p=W-1;p>=0;p--){if(ex->a[p]!=ex->b[p]){sgn=(ex->a[p]<ex->b[p])?1:0;break;}}
  int c=0; for(int p=0;p<W;p++){int X=sgn?ex->b[p]:ex->a[p]; int Y=sgn?ex->a[p]:ex->b[p]; ex->cin[p]=c; int d=X-Y-c; if(d<0){ex->target[p]=d+10;c=1;}else{ex->target[p]=d;c=0;}}
  ex->cin[W]=0; ex->target[W]=sgn;
  #undef RD
  #undef RDBL
}
typedef struct { int n,exact,errCells,cells; int un,uex,hn,hex,cn,cex; } EvalRes;
static EvalRes eval_strat(int W,int n,uint32_t seed){
  EvalRes R; memset(&R,0,sizeof(R)); R.n=n;
  uint32_t rs=seed?seed:1;
  int steps=T>4*W+10?T:4*W+10;
  float *state=(float*)malloc((size_t)(W+1)*S*4);
  long c999tot=0,c999err=0;
  for(int i=0;i<n;i++){
    ExBig ex; gen_tagged(W,&rs,&ex);
    eval_lean(&ex,steps,state);
    int ok=1;
    for(int p=0;p<W+1;p++){
      int am; ce_loss_argmax(state,p,ex.target[p],&am);
      if(p<W&&ex.cin[p]==1){c999tot++; if(am!=ex.target[p])c999err++;}
      if(am!=ex.target[p]){ok=0;R.errCells++;}
      R.cells++;
    }
    if(ex.type==0){R.un++; if(ok)R.uex++;} else if(ex.type==1){R.hn++; if(ok)R.hex++;} else {R.cn++; if(ok)R.cex++;}
    if(ok)R.exact++;
    free(ex.a);free(ex.b);free(ex.target);free(ex.cin);
  }
  free(state);
  (void)c999tot;(void)c999err;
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

/* READ-ONLY inspector: loads trained weights bin, regenerates W100 n60 seed4242 eval set,
   prints per-case error taxonomy. No training code path. Validation: exact counts must
   reproduce trainer receipts (55555:60 31337:58 12345:40 777:16 424242:2). */
/* nca-sub-quench-main appended after nca-sub-inspect pre-main.
   Read-only P-QUENCH discriminator: VALIDATE W100 exacts@410; Probe A late-sign W6;
   Probe B1 spatial error buckets W100 fails; B2 diff-at-p5 W100; Probe C transient poke t10/t20.
   Validation: exacts must reproduce 60/58/40/16/2. */
static void lean_resume(const ExBig *ex,int steps,float *stateIO){
  int W=ex->W,N=W+1;
  float *s=(float*)calloc((size_t)N*S,4),*sn=(float*)calloc((size_t)N*S,4),*x=(float*)calloc((size_t)N*IN,4),*h=(float*)calloc((size_t)N*H,4);
  if(!s||!sn||!x||!h){fprintf(stderr,"OOM resume\n");exit(1);}
  memcpy(s,stateIO,(size_t)N*S*4);
  for(int t=0;t<steps;t++){
    for(int p=0;p<N;p++){
      float *xo=x+(size_t)p*IN; for(int j=0;j<IN;j++)xo[j]=0.0f;
      if(p<W){xo[ex->a[p]]=1.0f;xo[10+ex->b[p]]=1.0f;}
      for(int k=0;k<S;k++){xo[DIG+k]=(p>0)?s[(p-1)*S+k]:0.0f; xo[DIG+S+k]=s[p*S+k]; xo[DIG+2*S+k]=(!CAUSAL&&p<N-1)?s[(p+1)*S+k]:0.0f;}
      float *ho=h+(size_t)p*H;
      for(int i=0;i<H;i++){float acc=P.b1[i];const float *row=P.W1+(size_t)i*IN; for(int j=0;j<IN;j++)acc+=row[j]*xo[j]; ho[i]=ptanhf(acc);}
      for(int k=0;k<S;k++){float acc=P.b2[k];const float *row=P.W2+(size_t)k*H; for(int i=0;i<H;i++)acc+=row[i]*ho[i]; sn[p*S+k]=ptanhf(s[p*S+k]+acc);}
    }
    float *tmp=s;s=sn;sn=tmp;
  }
  memcpy(stateIO,s,(size_t)N*S*4);
  free(s);free(sn);free(x);free(h);
}
static void recompute_target(ExBig *ex){
  int W=ex->W;
  int sgn=0; for(int p=W-1;p>=0;p--){if(ex->a[p]!=ex->b[p]){sgn=(ex->a[p]<ex->b[p])?1:0;break;}}
  int c=0; for(int p=0;p<W;p++){int X=sgn?ex->b[p]:ex->a[p]; int Y=sgn?ex->a[p]:ex->b[p]; ex->cin[p]=c; int d=X-Y-c; if(d<0){ex->target[p]=d+10;c=1;}else{ex->target[p]=d;c=0;}}
  ex->cin[W]=0; ex->target[W]=sgn;
}
static int read_exact(const ExBig *ex,const float *state){
  int W=ex->W,N=W+1; int ok=1;
  for(int p=0;p<N;p++){ int am; ce_loss_argmax(state,p,ex->target[p],&am); if(am!=ex->target[p])ok=0; }
  return ok;
}
static int cmp_dbl2(const void *a,const void *b){ double x=*(const double*)a,y=*(const double*)b; return (x>y)-(x<y); }
static double med_dbl(double *v,int n){ if(n<=0)return 0.0; double t[64]; for(int i=0;i<n&&i<64;i++)t[i]=v[i]; qsort(t,n<64?n:64,sizeof(double),cmp_dbl2); return t[(n<64?n:64)/2]; }
int main(int argc,char **argv){
  const char *wPath=NULL;
  for(int i=1;i<argc;i++){ if(!strcmp(argv[i],"--weights")&&i+1<argc)wPath=argv[++i]; }
  if(!wPath){fprintf(stderr,"need --weights\n");return 2;}
  params_alloc(&P); ws_alloc();
  FILE *f=fopen(wPath,"rb"); if(!f){fprintf(stderr,"open fail\n");return 2;}
  if(fread(P.W1,4,(size_t)H*IN,f)!=(size_t)(H*IN))return 2;
  if(fread(P.b1,4,H,f)!=(size_t)H)return 2;
  if(fread(P.W2,4,(size_t)S*H,f)!=(size_t)(S*H))return 2;
  if(fread(P.b2,4,S,f)!=(size_t)S)return 2;
  if(fread(P.Wh,4,(size_t)OUT*S,f)!=(size_t)(OUT*S))return 2;
  if(fread(P.bh,4,OUT,f)!=(size_t)OUT)return 2;
  fclose(f);
  int W=100,n=60; uint32_t rs=4242; int steps=T>4*W+10?T:4*W+10;
  int N=W+1;
  float *state=(float*)malloc((size_t)N*S*4);
  /* ---- VALIDATE + B1 buckets + Probe C case selection (same stream) ---- */
  int exact=0,fails=0;
  long buckErr[4]={0,0,0,0}; long buckTot[4]={0,0,0,0};
  double g10Ok[12],g20Ok[12],g10Fail[6],g20Fail[6]; int df10Ok[12],df10Fail[6];
  int nOkP=0,nFailP=0;
  float *st10=(float*)malloc((size_t)N*S*4),*stU=(float*)malloc((size_t)N*S*4),*stP=(float*)malloc((size_t)N*S*4);
  for(int i=0;i<n;i++){
    ExBig ex; gen_tagged(W,&rs,&ex);
    eval_lean(&ex,steps,state);
    int ok=1; int predErr[128]={0};
    for(int p=0;p<N;p++){ int am; ce_loss_argmax(state,p,ex.target[p],&am); if(am!=ex.target[p]){ok=0; predErr[p]=1;} }
    if(ok)exact++; else {
      fails++;
      for(int p=0;p<W;p++){ int bkt=p/25; buckTot[bkt]++; if(predErr[p])buckErr[bkt]++; }
    }
    int wantPoke=0;
    if(ok&&nOkP<12)wantPoke=1;
    if(!ok&&nFailP<6)wantPoke=1;
    if(wantPoke){
      double growths[2]; int flips10=0;
      int tPokes[2]={10,20};
      for(int tp=0;tp<2;tp++){
        int tP=tPokes[tp];
        eval_lean(&ex,tP,st10);
        memcpy(stU,st10,(size_t)N*S*4); lean_resume(&ex,60,stU);
        memcpy(stP,st10,(size_t)N*S*4);
        for(int k=0;k<S;k++)stP[5*S+k]+=1e-3f;
        lean_resume(&ex,60,stP);
        double d0=0,dF=0;
        for(int k=0;k<S;k++)d0+=1e-3*1e-3; d0=sqrt(d0);
        int flips=0;
        for(int p=0;p<N;p++){
          for(int k=0;k<S;k++){ double d=(double)stP[p*S+k]-(double)stU[p*S+k]; dF+=d*d; }
          if(tp==0){ int amU,amP; ce_loss_argmax(stU,p,ex.target[p],&amU); ce_loss_argmax(stP,p,ex.target[p],&amP); if(amU!=amP)flips++; }
        }
        growths[tp]=(sqrt(dF)/d0);
        if(tp==0)flips10=flips;
      }
      if(ok){ g10Ok[nOkP]=growths[0]; g20Ok[nOkP]=growths[1]; df10Ok[nOkP]=flips10; nOkP++; }
      else { g10Fail[nFailP]=growths[0]; g20Fail[nFailP]=growths[1]; df10Fail[nFailP]=flips10; nFailP++; }
    }
    free(ex.a);free(ex.b);free(ex.target);free(ex.cin);
  }
  /* ---- Probe A: late sign arrival W6 ---- */
  int exactA=0, okTopGt=0, totTopGt=0, okTopLt=0, totTopLt=0;
  {
    uint32_t rsA=4242;
    float *stA=(float*)malloc((size_t)7*S*4);
    for(int i=0;i<60;i++){
      ExBig ex; gen_tagged(6,&rsA,&ex);
      ex.a[5]=ex.b[5]; recompute_target(&ex);
      eval_lean(&ex,60,stA);
      ex.a[5]=(ex.b[5]+1)%10; recompute_target(&ex);
      lean_resume(&ex,60,stA);
      int ok=read_exact(&ex,stA);
      if(ok)exactA++;
      /* forced top sign after flip: compare a[5] vs b[5] (original b top) */
      if(ex.a[5]>ex.b[5]){ totTopGt++; if(ok)okTopGt++; } else { totTopLt++; if(ok)okTopLt++; }
      free(ex.a);free(ex.b);free(ex.target);free(ex.cin);
    }
    free(stA);
  }
  /* ---- Probe B2: diff only at p5, W100 ---- */
  int exactB2=0; long cell05ok=0,cell05tot=0,cellAllOk=0,cellAllTot=0;
  {
    uint32_t rsB=4242;
    for(int i=0;i<60;i++){
      ExBig ex; gen_tagged(W,&rsB,&ex);
      for(int p=0;p<W;p++)ex.a[p]=ex.b[p];
      ex.a[5]=(ex.b[5]+1)%10;
      recompute_target(&ex);
      eval_lean(&ex,steps,state);
      int ok=1;
      for(int p=0;p<N;p++){
        int am; ce_loss_argmax(state,p,ex.target[p],&am);
        int good=(am==ex.target[p]);
        if(!good)ok=0;
        if(p<W){ cellAllTot++; if(good)cellAllOk++; }
        if(p<6){ cell05tot++; if(good)cell05ok++; }
      }
      if(ok)exactB2++;
      free(ex.a);free(ex.b);free(ex.target);free(ex.cin);
    }
  }
  double medFlipsOkD=0.0, medFlipsFailD=0.0;
  { double t[12]; for(int q=0;q<nOkP;q++)t[q]=df10Ok[q]; medFlipsOkD=med_dbl(t,nOkP); }
  { double t[6]; for(int q=0;q<nFailP;q++)t[q]=df10Fail[q]; medFlipsFailD=med_dbl(t,nFailP); }
  printf("{\"bin\":\"%s\",\"exact\":%d,\"fails\":%d,\"B1\":[%.4f,%.4f,%.4f,%.4f],\"probeA_exact\":%d,\"probeA_topGt\":\"%d/%d\",\"probeA_topLt\":\"%d/%d\",\"B2_exact\":%d,\"B2_cell05\":%.4f,\"B2_cellAll\":%.4f,\"C_nOk\":%d,\"C_nFail\":%d,\"C_medG10Ok\":%.6f,\"C_medG20Ok\":%.6f,\"C_medFlips10Ok\":%.1f,\"C_medG10Fail\":%.6f,\"C_medG20Fail\":%.6f,\"C_medFlips10Fail\":%.1f}\n",
    wPath,exact,fails,
    buckTot[0]?(double)buckErr[0]/buckTot[0]:0.0, buckTot[1]?(double)buckErr[1]/buckTot[1]:0.0, buckTot[2]?(double)buckErr[2]/buckTot[2]:0.0, buckTot[3]?(double)buckErr[3]/buckTot[3]:0.0,
    exactA,okTopGt,totTopGt,okTopLt,totTopLt,
    exactB2, cell05tot?(double)cell05ok/cell05tot:0.0, cellAllTot?(double)cellAllOk/cellAllTot:0.0,
    nOkP,nFailP,
    med_dbl(g10Ok,nOkP), med_dbl(g20Ok,nOkP), medFlipsOkD,
    med_dbl(g10Fail,nFailP), med_dbl(g20Fail,nFailP), medFlipsFailD);
  fflush(stdout);
  free(state);free(st10);free(stU);free(stP);
  return 0;
}
