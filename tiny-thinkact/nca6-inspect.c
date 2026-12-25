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

static uint32_t rng_state;
static uint32_t rng_next(void){
  uint32_t z=(rng_state+=0x6D2B79F5u);
  z=(z^(z>>15))*(z|1u); z^=z+(z^(z<<14))*(z|(z>>7)); z^=(z<<31)|(z>>17);
  return (z^(z>>14));
}
static double rng_dbl(void){ return (rng_next()>>8)*(1.0/16777216.0); }
static void rng_seed(uint32_t s){ rng_state=s?s:1; }

typedef struct { float *W1,*b1,*W2,*b2,*Wg,*bg,*Wh,*bh; } Params;
typedef struct { int len; int tape[24]; int target[24]; } ExSmall;
static Params P,G,Mm,Vv;
static float *allocf(size_t n){ float *p=(float*)calloc(n,sizeof(float)); if(!p){fprintf(stderr,"OOM\n");exit(1);} return p; }
static void params_alloc(Params *q){
  q->W1=allocf((size_t)H*IN); q->b1=allocf(H); q->W2=allocf((size_t)S*H); q->b2=allocf(S); q->Wg=allocf((size_t)S*H); q->bg=allocf(S); q->Wh=allocf((size_t)OUT*S); q->bh=allocf(OUT);
}
static void params_zero(Params *q){ memset(q->W1,0,(size_t)H*IN*4); memset(q->b1,0,H*4); memset(q->W2,0,(size_t)S*H*4); memset(q->b2,0,S*4); memset(q->Wg,0,(size_t)S*H*4); memset(q->bg,0,S*4); memset(q->Wh,0,(size_t)OUT*S*4); memset(q->bh,0,OUT*4); }
static void params_init(void){
  params_alloc(&P); params_alloc(&G); params_alloc(&Mm); params_alloc(&Vv);
  float s1=psqrtf(1.0f/IN), s2=psqrtf(1.0f/H)*0.5f, s3=psqrtf(1.0f/S);
  for(int i=0;i<H*IN;i++)P.W1[i]=(float)((rng_dbl()*2-1)*s1);
  for(int i=0;i<S*H;i++)P.W2[i]=(float)((rng_dbl()*2-1)*s2);
  for(int i=0;i<S*H;i++)P.Wg[i]=(float)((rng_dbl()*2-1)*s2);
  for(int i=0;i<OUT*S;i++)P.Wh[i]=(float)((rng_dbl()*2-1)*s3);
}
static int param_count(void){ return H*IN+H+S*H+S+S*H+S+OUT*S+OUT; }

static void rand_example(int Lmax,uint32_t *rs,ExSmall *ex){
  (void)rs; (void)Lmax;
  int la=1+(int)(rng_dbl()*3), lb=1+(int)(rng_dbl()*3);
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
static float *ws_states,*ws_xs,*ws_hs; static uint8_t *ws_masks;
static float *lean_s,*lean_sn,*lean_x,*lean_h;
static void ws_alloc(void){
  ws_states=allocf((size_t)27*24*S); ws_xs=allocf((size_t)26*24*IN); ws_hs=allocf((size_t)26*24*H);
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

/* detached forward (no recording), init zero, returns final state in lean_s (swapped) */
static void forward_detach(const ExSmall *ex,int steps,int useMask){
  int N=ex->len;
  memset(lean_s,0,(size_t)N*S*4);
  float *s=lean_s,*sn=lean_sn;
  for(int t=0;t<steps;t++){
    for(int p=0;p<N;p++){
      int mk=1;
      float *xo=lean_x+(size_t)p*IN;
      fill_xo(xo,ex,p,N,s);
      float *ho=lean_h+(size_t)p*H;
      for(int i=0;i<H;i++){float acc=P.b1[i];const float *row=P.W1+(size_t)i*IN; for(int j=0;j<IN;j++)acc+=row[j]*xo[j]; ho[i]=ptanhf(acc);}
      for(int k=0;k<S;k++){
        float accC=P.b2[k];const float *rowC=P.W2+(size_t)k*H; for(int i=0;i<H;i++)accC+=rowC[i]*ho[i];
        float accG=P.bg[k];const float *rowG=P.Wg+(size_t)k*H; for(int i=0;i<H;i++)accG+=rowG[i]*ho[i];
        float cand=ptanhf(accC);
        float g=0.5f*(1.0f+ptanhf(accG*0.5f));
        sn[p*S+k]=(1.0f-g)*s[p*S+k]+g*cand;
      }
    }
    float *tmp=s;s=sn;sn=tmp;
  }
  /* copy final into lean_s buffer start for caller use via lean_final pointer */
  memcpy(lean_s,s,(size_t)N*S*4);
}
/* recorded phase starting from initState (N*S), steps T2 */
static void forward_phase(const ExSmall *ex,int T2,int useMask,const float *initState){
  int N=ex->len;
  memcpy(curStatesPtr(0,N),initState,(size_t)N*S*4);
  float *s=curStatesPtr(0,N);
  for(int t=0;t<T2;t++){
    float *sn=curStatesPtr(t+1,N);
    for(int p=0;p<N;p++){
      int mk=1;
      ws_masks[(size_t)t*N+p]=(uint8_t)mk;
      float *xo=ws_xs+((size_t)t*N+p)*IN;
      fill_xo(xo,ex,p,N,s);
      float *ho=ws_hs+((size_t)t*N+p)*H;
      for(int i=0;i<H;i++){float acc=P.b1[i];const float *row=P.W1+(size_t)i*IN; for(int j=0;j<IN;j++)acc+=row[j]*xo[j]; ho[i]=ptanhf(acc);}
      for(int k=0;k<S;k++){
        float accC=P.b2[k];const float *rowC=P.W2+(size_t)k*H; for(int i=0;i<H;i++)accC+=rowC[i]*ho[i];
        float accG=P.bg[k];const float *rowG=P.Wg+(size_t)k*H; for(int i=0;i<H;i++)accG+=rowG[i]*ho[i];
        float cand=ptanhf(accC);
        float g=0.5f*(1.0f+ptanhf(accG*0.5f));
        sn[p*S+k]=(1.0f-g)*s[p*S+k]+g*cand;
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
      for(int k=0;k<S;k++){
        float accC=P.b2[k];const float *rowC=P.W2+(size_t)k*H; for(int i=0;i<H;i++)accC+=rowC[i]*ho[i];
        float accG=P.bg[k];const float *rowG=P.Wg+(size_t)k*H; for(int i=0;i<H;i++)accG+=rowG[i]*ho[i];
        float cand=ptanhf(accC);
        float g=0.5f*(1.0f+ptanhf(accG*0.5f));
        float dsn=dS[p*S+k];
        du[k]=dsn*g*(1.0f-cand*cand);
        dv[k]=dsn*(cand-sInP[k])*g*(1.0f-g);
        dSIn[p*S+k]+=dsn*(1.0f-g);
      }
      for(int k=0;k<S;k++){
        G.b2[k]+=du[k]; G.bg[k]+=dv[k];
        const float *rowC=P.W2+(size_t)k*H; const float *rowG=P.Wg+(size_t)k*H;
        for(int i=0;i<H;i++){G.W2[(size_t)k*H+i]+=du[k]*ho[i]; G.Wg[(size_t)k*H+i]+=dv[k]*ho[i]; dh[p*H+i]+=du[k]*rowC[i]+dv[k]*rowG[i];}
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
  float *arrs[8]={P.W1,P.b1,P.W2,P.b2,P.Wg,P.bg,P.Wh,P.bh};
  float *garrs[8]={G.W1,G.b1,G.W2,G.b2,G.Wg,G.bg,G.Wh,G.bh};
  float *marrs[8]={Mm.W1,Mm.b1,Mm.W2,Mm.b2,Mm.Wg,Mm.bg,Mm.Wh,Mm.bh};
  float *varrs[8]={Vv.W1,Vv.b1,Vv.W2,Vv.b2,Vv.Wg,Vv.bg,Vv.Wh,Vv.bh};
  int sizes[8]={H*IN,H,S*H,S,S*H,S,OUT*S,OUT};
  for(int a=0;a<8;a++){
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
static void grad_scale(float inv){ float *garrs[8]={G.W1,G.b1,G.W2,G.b2,G.Wg,G.bg,G.Wh,G.bh}; int sizes[8]={H*IN,H,S*H,S,S*H,S,OUT*S,OUT}; for(int a=0;a<8;a++)for(int i=0;i<sizes[a];i++)garrs[a][i]*=inv; }

/* eval lean sync for arbitrary W (allocates per call) */
typedef struct { int W; int len; int *tape,*target; int type; } ExBig; /* type 0 uniform 1 high 2 chain */
static void eval_lean(const ExBig *ex,int steps,float *outState){
  int N=ex->len;
  float *s=(float*)calloc((size_t)N*S,4),*sn=(float*)calloc((size_t)N*S,4),*x=(float*)calloc((size_t)N*IN,4),*h=(float*)calloc((size_t)N*H,4);
  if(!s||!sn||!x||!h){fprintf(stderr,"OOM eval\n");exit(1);}
  for(int t=0;t<steps;t++){
    for(int p=0;p<N;p++){
      float *xo=x+(size_t)p*IN; for(int j=0;j<IN;j++)xo[j]=0.0f;
      xo[ex->tape[p]]=1.0f;
      for(int k=0;k<S;k++){xo[DIG+k]=(p>0)?s[(p-1)*S+k]:0.0f; xo[DIG+S+k]=s[p*S+k]; xo[DIG+2*S+k]=(!CAUSAL&&p<N-1)?s[(p+1)*S+k]:0.0f;}
      float *ho=h+(size_t)p*H;
      for(int i=0;i<H;i++){float acc=P.b1[i];const float *row=P.W1+(size_t)i*IN; for(int j=0;j<IN;j++)acc+=row[j]*xo[j]; ho[i]=ptanhf(acc);}
      for(int k=0;k<S;k++){float accC=P.b2[k];const float *rowC=P.W2+(size_t)k*H; for(int i=0;i<H;i++)accC+=rowC[i]*ho[i]; float accG=P.bg[k];const float *rowG=P.Wg+(size_t)k*H; for(int i=0;i<H;i++)accG+=rowG[i]*ho[i]; float cand=ptanhf(accC); float g=0.5f*(1.0f+ptanhf(accG*0.5f)); sn[p*S+k]=(1.0f-g)*s[p*S+k]+g*cand;}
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

/* nca6-inspect-main appended after nca6 pre-main (lines 1.. before int main).
   Read-only: loads saved weights bin, validates vs receipt exacts (W1 13/60 W2 1/60 W3 0/60 at t=14),
   tick sweep t=1..40, weight norms, g stats, train-distribution eval, FD-vs-analytic at saved weights (mean-loss). */
static EvalRes eval_steps(int W,int n,uint32_t seed,int steps){
  EvalRes R; memset(&R,0,sizeof(R)); R.n=n;
  uint32_t rs=seed?seed:1;
  float *state=(float*)malloc((size_t)(2*W+8)*S*4);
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
  return R;
}
static double vec_norm(const float *v,int n){ double s=0; for(int i=0;i<n;i++)s+=(double)v[i]*v[i]; return sqrt(s); }
int main(int argc,char **argv){
  const char *binPath=(argc>1)?argv[1]:"nca6-gate.bin";
  params_alloc(&P); params_alloc(&G);
  FILE *f=fopen(binPath,"rb");
  if(!f){fprintf(stderr,"cannot open %s\n",binPath);return 2;}
  float *arrs[8]={P.W1,P.b1,P.W2,P.b2,P.Wg,P.bg,P.Wh,P.bh};
  int sizes[8]={H*IN,H,S*H,S,S*H,S,OUT*S,OUT};
  for(int a=0;a<8;a++){ size_t want=(size_t)sizes[a]*4; size_t got=fread(arrs[a],1,want,f); if(got!=want){fprintf(stderr,"short read group %d\n",a);return 3;} }
  fclose(f);
  printf("NORMS W1 %.4f b1 %.4f W2 %.4f b2 %.4f Wg %.4f bg %.4f Wh %.4f bh %.4f\n",
    vec_norm(P.W1,H*IN),vec_norm(P.b1,H),vec_norm(P.W2,S*H),vec_norm(P.b2,S),vec_norm(P.Wg,S*H),vec_norm(P.bg,S),vec_norm(P.Wh,OUT*S),vec_norm(P.bh,OUT));
  float bgmin=P.bg[0],bgmax=P.bg[0]; double bgsum=0; for(int k=0;k<S;k++){ if(P.bg[k]<bgmin)bgmin=P.bg[k]; if(P.bg[k]>bgmax)bgmax=P.bg[k]; bgsum+=P.bg[k]; }
  printf("BG min %.4f max %.4f mean %.4f\n",bgmin,bgmax,bgsum/S);
  /* validation vs receipt at t=14 */
  EvalRes v1=eval_steps(1,60,4242,14), v2=eval_steps(2,60,4242,14), v3=eval_steps(3,60,4242,14);
  printf("VALIDATE t14 W1 %d/60 W2 %d/60 W3 %d/60 expect 13/1/0 [%s]\n",v1.exact,v2.exact,v3.exact,
    (v1.exact==13&&v2.exact==1&&v3.exact==0)?"OK":"MISMATCH");
  /* tick sweep */
  int Ws[4]={1,2,3,6};
  for(int wi=0;wi<4;wi++){
    printf("SWEEP W%d",Ws[wi]);
    for(int t=1;t<=40;t++){
      EvalRes r=eval_steps(Ws[wi],60,4242,t);
      printf(" t%d:%d/%.3f",t,r.exact,r.cells?1.0-(double)r.errCells/(double)r.cells:0.0);
    }
    printf("\n"); fflush(stdout);
  }
  /* g stats over W3 cases at t<=14 (instrumented copy of eval_lean loop) */
  {
    uint32_t rs=4242; double gmin=1e30,gmax=-1e30,gsum=0; long gc=0;
    for(int i=0;i<60;i++){
      ExBig ex; gen_tagged(3,&rs,&ex); int N=ex.len;
      float *s=(float*)calloc((size_t)N*S,4),*sn=(float*)calloc((size_t)N*S,4),*x=(float*)calloc((size_t)N*IN,4),*h=(float*)calloc((size_t)N*H,4);
      for(int t=0;t<14;t++){
        for(int p=0;p<N;p++){
          float *xo=x+(size_t)p*IN; for(int j=0;j<S*3+DIG;j++)xo[j]=0.0f;
          xo[ex.tape[p]]=1.0f;
          for(int k=0;k<S;k++){xo[DIG+k]=(p>0)?s[(p-1)*S+k]:0.0f; xo[DIG+S+k]=s[p*S+k]; xo[DIG+2*S+k]=(p<N-1)?s[(p+1)*S+k]:0.0f;}
          float *ho=h+(size_t)p*H;
          for(int ii=0;ii<H;ii++){float acc=P.b1[ii];const float *row=P.W1+(size_t)ii*IN; for(int j=0;j<IN;j++)acc+=row[j]*xo[j]; ho[ii]=ptanhf(acc);}
          for(int k=0;k<S;k++){float accC=P.b2[k];const float *rowC=P.W2+(size_t)k*H; for(int ii=0;ii<H;ii++)accC+=rowC[ii]*ho[ii]; float accG=P.bg[k];const float *rowG=P.Wg+(size_t)k*H; for(int ii=0;ii<H;ii++)accG+=rowG[ii]*ho[ii]; float cand=ptanhf(accC); float g=0.5f*(1.0f+ptanhf(accG*0.5f)); if(g<gmin)gmin=g; if(g>gmax)gmax=g; gsum+=g; gc++; sn[p*S+k]=(1.0f-g)*s[p*S+k]+g*cand;}
        }
        float *tmp=s;s=sn;sn=tmp;
      }
      free(s);free(sn);free(x);free(h); free(ex.tape);free(ex.target);
    }
    printf("GSTATS W3 t<=14 min %.4f mean %.4f max %.4f count %ld\n",gmin,gc?gsum/gc:0.0,gmax,gc); fflush(stdout);
  }
  /* train-distribution eval (rand_example stream, la/lb independent 1..3) */
  {
    ws_alloc();
    rng_seed(999331);
    long cellTot[9]={0},cellOk[9]={0}; long exTot[9]={0},exOk[9]={0};
    int NEX=900;
    float *state=(float*)malloc((size_t)32*S*4);
    for(int i=0;i<NEX;i++){
      ExSmall ex; rand_example(6,NULL,&ex);
      int la=-1,i11=-1; for(int p=0;p<ex.len;p++){ if(ex.tape[p]==10)la=p; if(ex.tape[p]==11)i11=p; }
      int lb=(la>=0&&i11>la)?i11-la-1:0;
      if(la<1||la>3||lb<1||lb>3)continue;
      ExBig xb; xb.W=la>lb?la:lb; xb.len=ex.len; xb.type=0;
      xb.tape=(int*)malloc((size_t)ex.len*4); xb.target=(int*)malloc((size_t)ex.len*4);
      for(int p=0;p<ex.len;p++){xb.tape[p]=ex.tape[p]; xb.target[p]=ex.target[p];}
      eval_lean(&xb,14,state);
      int ok=1;
      for(int p=0;p<xb.len;p++){ if(xb.target[p]<0)continue; int am; ce_loss_argmax(state,p,xb.target[p],&am); int good=(am==xb.target[p]); cellTot[(la-1)*3+(lb-1)]++; if(good)cellOk[(la-1)*3+(lb-1)]++; else ok=0; }
      exTot[(la-1)*3+(lb-1)]++; if(ok)exOk[(la-1)*3+(lb-1)]++;
      free(xb.tape);free(xb.target);
    }
    free(state);
    printf("TRAINDIST la\\\\lb cellAcc exact\n");
    long tt=0,to=0,tx=0,txo=0;
    for(int la=1;la<=3;la++)for(int lb=1;lb<=3;lb++){
      int ix=(la-1)*3+(lb-1);
      printf("TRAINDIST la%d lb%d cell %.4f (%ld/%ld) exact %ld/%ld\n",la,lb,cellTot[ix]?(double)cellOk[ix]/cellTot[ix]:0.0,cellOk[ix],cellTot[ix],exOk[ix],exTot[ix]);
      tt+=cellTot[ix];to+=cellOk[ix];tx+=exTot[ix];txo+=exOk[ix];
    }
    printf("TRAINDIST ALL cell %.4f exact %ld/%ld\n",tt?(double)to/tt:0.0,txo,tx); fflush(stdout);
  }
  /* FD vs analytic at saved weights, mean-loss (/N), one W3 tagged example */
  {
    uint32_t rs=4242; ExBig xb; gen_tagged(3,&rs,&xb);
    ExSmall ex; memset(&ex,0,sizeof(ex)); ex.len=xb.len;
    for(int p=0;p<xb.len;p++){ex.tape[p]=xb.tape[p]; ex.target[p]=xb.target[p];}
    int N=ex.len;
    float *z=allocf((size_t)N*S);
    /* lambda-like inline loss via macro-free helper block: use a small static via goto-free loop function through pointer trick not available; compute inline each time */
    float *groups[8]={P.W1,P.b1,P.W2,P.b2,P.Wg,P.bg,P.Wh,P.bh};
    float *ggr[8]={G.W1,G.b1,G.W2,G.b2,G.Wg,G.bg,G.Wh,G.bh};
    const char *gnm[8]={"W1","b1","W2","b2","Wg","bg","Wh","bh"};
    int gsz[8]={H*IN,H,S*H,S,S*H,S,OUT*S,OUT};
    double (*lossfn)(void) = NULL; (void)lossfn;
    /* compute analytic */
    grad_zero(); forward_phase(&ex,14,1,z); backward_phase(&ex,14,-1,N);
    double ana[8][24]; int ansz[8];
    for(int a=0;a<8;a++){ ansz[a]=gsz[a]<12?gsz[a]:12; for(int s2=0;s2<ansz[a];s2++){ int idx=(int)(((long long)(s2+1)*2654435761LL)>>8)%gsz[a]; ana[a][s2]=ggr[a][idx]; } }
    /* FD with mean loss: recompute loss inline */
    for(int a=5;a<8;a++){ /* bg(5), Wh(6), bh(7) first: gate group + sanity */
      for(int s2=0;s2<ansz[a];s2++){
        int idx=(int)(((long long)(s2+1)*2654435761LL)>>8)%gsz[a];
        float orig=groups[a][idx]; double lps[2];
        for(int sgn=0;sgn<2;sgn++){
          groups[a][idx]=orig+(sgn==0?1e-3f:-1e-3f);
          forward_phase(&ex,14,1,z); float *stp=curStatesPtr(14,N); double lp=0; for(int p=0;p<N;p++)if(ex.target[p]>=0)lp+=ce_loss_argmax(stp,p,ex.target[p],NULL);
          lps[sgn]=lp/(double)N;
        }
        groups[a][idx]=orig;
        double fd=(lps[0]-lps[1])/(2.0*1e-3);
        printf("FD %s idx %d ana %.8f fd %.8f ratio %.3f\n",gnm[a],idx,ana[a][s2],fd,fd!=0.0?ana[a][s2]/fd:0.0);
      }
      fflush(stdout);
    }
    for(int a=3;a<5;a++){ /* b2(3), Wg(4) */
      for(int s2=0;s2<ansz[a];s2++){
        int idx=(int)(((long long)(s2+1)*2654435761LL)>>8)%gsz[a];
        float orig=groups[a][idx]; double lps[2];
        for(int sgn=0;sgn<2;sgn++){
          groups[a][idx]=orig+(sgn==0?1e-3f:-1e-3f);
          forward_phase(&ex,14,1,z); float *stp=curStatesPtr(14,N); double lp=0; for(int p=0;p<N;p++)if(ex.target[p]>=0)lp+=ce_loss_argmax(stp,p,ex.target[p],NULL);
          lps[sgn]=lp/(double)N;
        }
        groups[a][idx]=orig;
        double fd=(lps[0]-lps[1])/(2.0*1e-3);
        printf("FD %s idx %d ana %.8f fd %.8f ratio %.3f\n",gnm[a],idx,ana[a][s2],fd,fd!=0.0?ana[a][s2]/fd:0.0);
      }
      fflush(stdout);
    }
    free(xb.tape);free(xb.target);
  }
  printf("INSPECT-DONE\n"); fflush(stdout);
  return 0;
}
