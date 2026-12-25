#define _POSIX_C_SOURCE 199309L
/* nca-c-train.c — BossFightB 2D multiplication trainer (cloned from nca2-c-train.c; freeze in bossfightB-freeze.md).
   Architecture: S=12 state, H=64 hidden, IN=13 tokens + 9*S neighbours (N,NE,E,SE,S,SW,W,NW,self) = 121, OUT=13.
   Train widths 4-6 only. --detach K: run K steps forward-only (no grad tape), backprop last T-K (phantom/truncated BPTT). K=0 = full BPTT.
   Build: cc -O3 -march=native -ffast-math -std=c11 -Wall -o nca nca-c-train.c -lm
*/
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <time.h>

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
static const int S=12, H=64, DIG=13, IN=121, OUT=13, T=40;
static int CAUSAL=0;
static float LAM=0.01f;
static const int LASTK=4;
static const float AUXW=0.5f;
static float asyncP=0.5f;

static uint32_t rng_state;
static uint32_t rng_next(void){
  uint32_t z=(rng_state+=0x6D2B79F5u);
  z=(z^(z>>15))*(z|1u); z^=z+(z^(z<<14))*(z|(z>>7)); z^=(z<<31)|(z>>17);
  return (z^(z>>14));
}
static double rng_dbl(void){ return (rng_next()>>8)*(1.0/16777216.0); }
static void rng_seed(uint32_t s){ rng_state=s?s:1; }

typedef struct { float *W1,*b1,*W2,*b2,*Wh,*bh; } Params;
typedef struct { int GW; int len; int tape[484]; int target[484]; } ExSmall;
static const int DOFF[9][2]={{-1,-1},{0,-1},{1,-1},{-1,0},{0,0},{1,0},{-1,1},{0,1},{1,1}};
static Params P,G,Mm,Vv;
static float *allocf(size_t n){ float *p=(float*)calloc(n,sizeof(float)); if(!p){fprintf(stderr,"OOM\n");exit(1);} return p; }
static void params_alloc(Params *q){
  q->W1=allocf((size_t)H*IN); q->b1=allocf(H); q->W2=allocf((size_t)S*H); q->b2=allocf(S); q->Wh=allocf((size_t)OUT*S); q->bh=allocf(OUT);
}
static void params_zero(Params *q){ memset(q->W1,0,(size_t)H*IN*4); memset(q->b1,0,H*4); memset(q->W2,0,(size_t)S*H*4); memset(q->b2,0,S*4); memset(q->Wh,0,(size_t)OUT*S*4); memset(q->bh,0,OUT*4); }
static void params_init(void){
  params_alloc(&P); params_alloc(&G); params_alloc(&Mm); params_alloc(&Vv);
  float s1=sqrtf(1.0f/IN), s2=sqrtf(1.0f/H)*0.5f, s3=sqrtf(1.0f/S);
  for(int i=0;i<H*IN;i++)P.W1[i]=(float)((rng_dbl()*2-1)*s1);
  for(int i=0;i<S*H;i++)P.W2[i]=(float)((rng_dbl()*2-1)*s2);
  for(int i=0;i<OUT*S;i++)P.Wh[i]=(float)((rng_dbl()*2-1)*s3);
}
static int param_count(void){ return H*IN+H+S*H+S+OUT*S+OUT; }

static void rand_example(int Lmax,uint32_t *rs,ExSmall *ex){
  (void)rs; (void)Lmax;
  int la=2+(int)(rng_dbl()*3), lb=2+(int)(rng_dbl()*3);
  int A[4]={0},B[4]={0};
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
  int GW=(la>lb?la:lb)+2; ex->GW=GW;
  int NC=GW*GW; ex->len=NC;
  for(int p=0;p<NC;p++){ex->tape[p]=12; ex->target[p]=12;}
  ex->tape[0]=10;
  for(int k=0;k<la;k++)ex->tape[k+1]=A[k];
  for(int k=0;k<lb;k++)ex->tape[(k+1)*GW]=B[k];
  for(int p=0;p<NC;p++)ex->target[p]=ex->tape[p];
  int acc[16]={0}; int res[16]={0}; int c=0;
  for(int i=0;i<la;i++)for(int j=0;j<lb;j++)acc[i+j]+=A[i]*B[j];
  int nd=la+lb;
  for(int k=0;k<nd;k++){int t=acc[k]+c; res[k]=t%10; c=t/10;}
  while(c>0&&nd<16){res[nd]=c%10; c/=10; nd++;}
  while(nd>1&&res[nd-1]==0)nd--;
  for(int t=0;t<nd;t++){
    int pp;
    if(t<GW-1) pp=(GW-1)*GW+(1+t);
    else pp=(GW-2-(t-(GW-1)))*GW+(GW-1);
    ex->target[pp]=res[t];
  }
}

/* training workspace, max N=24 (tape len <=18 for train len<=6) */
static float *ws_states,*ws_xs,*ws_hs; static uint8_t *ws_masks;
static float *lean_s,*lean_sn,*lean_x,*lean_h;
static void ws_alloc(void){
  ws_states=allocf((size_t)41*64*S); ws_xs=allocf((size_t)40*64*IN); ws_hs=allocf((size_t)40*64*H);
  ws_masks=(uint8_t*)calloc((size_t)40*64,1);
  lean_s=allocf((size_t)64*S); lean_sn=allocf((size_t)64*S); lean_x=allocf((size_t)64*IN); lean_h=allocf((size_t)64*H);
  if(!ws_masks){fprintf(stderr,"OOM\n");exit(1);}
}
static void fill_xo(float *xo,const ExSmall *ex,int p,int N,const float *s){
  (void)N;
  for(int j=0;j<IN;j++)xo[j]=0.0f;
  if(p<ex->len){ xo[ex->tape[p]]=1.0f; }
  int GW=ex->GW; int x=p%GW, y=p/GW;
  for(int b=0;b<9;b++){
    int qx=x+DOFF[b][0], qy=y+DOFF[b][1];
    if(qx<0||qy<0||qx>=GW||qy>=GW) continue;
    int q=qy*GW+qx;
    for(int k=0;k<S;k++) xo[DIG+b*S+k]=s[q*S+k];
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
      int mk=(!useMask||rng_dbl()<asyncP)?1:0;
      float *xo=lean_x+(size_t)p*IN;
      fill_xo(xo,ex,p,N,s);
      float *ho=lean_h+(size_t)p*H;
      for(int i=0;i<H;i++){float acc=P.b1[i];const float *row=P.W1+(size_t)i*IN; if(p<ex->len)acc+=row[ex->tape[p]]; {int GWs=ex->GW; int xx=p%GWs, yy=p/GWs; for(int b=0;b<9;b++){int qx=xx+DOFF[b][0], qy=yy+DOFF[b][1]; if(qx<0||qy<0||qx>=GWs||qy>=GWs)continue; int q=qy*GWs+qx; const float *xr=row+DIG+b*S; const float *sr=s+(size_t)q*S; for(int k=0;k<S;k++)acc+=xr[k]*sr[k];}} ho[i]=ptanhf(acc);}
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
  int N=ex->len;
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
      for(int i=0;i<H;i++){float acc=P.b1[i];const float *row=P.W1+(size_t)i*IN; if(p<ex->len)acc+=row[ex->tape[p]]; {int GWs=ex->GW; int xx=p%GWs, yy=p/GWs; for(int b=0;b<9;b++){int qx=xx+DOFF[b][0], qy=yy+DOFF[b][1]; if(qx<0||qy<0||qx>=GWs||qy>=GWs)continue; int q=qy*GWs+qx; const float *xr=row+DIG+b*S; const float *sr=s+(size_t)q*S; for(int k=0;k<S;k++)acc+=xr[k]*sr[k];}} ho[i]=ptanhf(acc);}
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
  for(int o=0;o<OUT;o++){pr[o]=expf(lg[o]-mx);sum+=pr[o];}
  int best=0; for(int o=1;o<OUT;o++)if(lg[o]>lg[best])best=o;
  if(am)*am=best;
  return -logf(fmaxf(pr[tgt]/sum,1e-30f));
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
      float sum=0,pr[OUT]; for(int o=0;o<OUT;o++){pr[o]=expf(lg[o]-mx);sum+=pr[o];}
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
      {
        int GW=ex->GW; int x=p%GW, y=p/GW;
        for(int k=0;k<S;k++) dSIn[p*S+k]+=du[k];
        for(int b=0;b<9;b++){
          int qx=x+DOFF[b][0], qy=y+DOFF[b][1];
          if(qx<0||qy<0||qx>=GW||qy>=GW) continue;
          int q=qy*GW+qx;
          for(int k=0;k<S;k++) dSIn[q*S+k]+=dx[DIG+b*S+k];
        }
      }
    }
    if(contracted){float cf=2.0f*LAM/(float)N; for(int q=0;q<N*S;q++)dSIn[q]-=cf*(sNext[q]-sIn[q]);}
    float *tmp=dS;dS=dSIn;dSIn=tmp;
    if(t==auxIdx){
      float *st=curStatesPtr(t,N);
      for(int p=0;p<N;p++){
        float lg[OUT]; head_logits(st,p,lg);
        float mx=-1e30f; for(int o=0;o<OUT;o++)if(lg[o]>mx)mx=lg[o];
        float sum=0,pr[OUT]; for(int o=0;o<OUT;o++){pr[o]=expf(lg[o]-mx);sum+=pr[o];}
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
  float bc1=1.0f-powf(b1,(float)step),bc2=1.0f-powf(b2,(float)step);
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
      arrs[a][i]-=lr*mh/(sqrtf(vh)+1e-8f);
    }
  }
}
static void grad_zero(void){ params_zero(&G); }
static void grad_scale(float inv){ float *garrs[6]={G.W1,G.b1,G.W2,G.b2,G.Wh,G.bh}; int sizes[6]={H*IN,H,S*H,S,OUT*S,OUT}; for(int a=0;a<6;a++)for(int i=0;i<sizes[a];i++)garrs[a][i]*=inv; }

/* eval lean sync for arbitrary W (allocates per call) */
typedef struct { int W; int GW; int len; int *tape,*target; int type; } ExBig; /* type 0 uniform 1 high 2 chain */
static void eval_lean(const ExBig *ex,int steps,float *outState){
  int N=ex->len;
  float *s=(float*)calloc((size_t)N*S,4),*sn=(float*)calloc((size_t)N*S,4),*x=(float*)calloc((size_t)N*IN,4),*h=(float*)calloc((size_t)N*H,4);
  if(!s||!sn||!x||!h){fprintf(stderr,"OOM eval\n");exit(1);}
  int GW=ex->GW;
  for(int t=0;t<steps;t++){
    for(int p=0;p<N;p++){
      float *xo=x+(size_t)p*IN; for(int j=0;j<IN;j++)xo[j]=0.0f;
      xo[ex->tape[p]]=1.0f;
      int x=p%GW, y=p/GW;
      for(int b=0;b<9;b++){
        int qx=x+DOFF[b][0], qy=y+DOFF[b][1];
        if(qx<0||qy<0||qx>=GW||qy>=GW) continue;
        int q=qy*GW+qx;
        for(int k=0;k<S;k++) xo[DIG+b*S+k]=s[q*S+k];
      }
      float *ho=h+(size_t)p*H;
      for(int i=0;i<H;i++){float acc=P.b1[i];const float *row=P.W1+(size_t)i*IN; if(p<ex->len)acc+=row[ex->tape[p]]; {int GWs=ex->GW; int xx=p%GWs, yy=p/GWs; for(int b=0;b<9;b++){int qx=xx+DOFF[b][0], qy=yy+DOFF[b][1]; if(qx<0||qy<0||qx>=GWs||qy>=GWs)continue; int q=qy*GWs+qx; const float *xr=row+DIG+b*S; const float *sr=s+(size_t)q*S; for(int k=0;k<S;k++)acc+=xr[k]*sr[k];}} ho[i]=ptanhf(acc);}
      for(int k=0;k<S;k++){float acc=P.b2[k];const float *row=P.W2+(size_t)k*H; for(int i=0;i<H;i++)acc+=row[i]*ho[i]; sn[p*S+k]=ptanhf(s[p*S+k]+acc);}
    }
    float *tmp=s;s=sn;sn=tmp;
  }
  memcpy(outState,s,(size_t)N*S*4);
  free(s);free(sn);free(x);free(h);
}
static void gen_tagged(int W,uint32_t *rs,ExBig *ex){
  ex->W=W;
  uint32_t st=*rs;
  #define RD() ({ uint32_t z=(st+=0x6D2B79F5u); z=(z^(z>>15))*(z|1u); z^=z+(z^(z<<14))*(z|(z>>7)); z=(z^(z>>14)); z; })
  #define RDBL() ((RD()>>8)*(1.0/16777216.0))
  double u=RDBL();
  int la=W, lb=W; ex->type=0;
  static int A[64],B[64];
  for(int k=0;k<64;k++){A[k]=0;B[k]=0;}
  if(u<0.025){ ex->type=2; int d=(int)(RDBL()*3); lb=W-d; if(lb<1)lb=1; int ml=la>lb?la:lb;
    for(int k=0;k<ml;k++){A[k]=9;B[k]=0;} B[0]=1+(int)(RDBL()*3);
    if(RDBL()<0.4){for(int k=0;k<ml;k++){int t=A[k];A[k]=B[k];B[k]=t;}}
  } else if(u<0.05){ ex->type=1; int d=(int)(RDBL()*2); lb=W-d; if(lb<1)lb=1; int ml=la>lb?la:lb;
    for(int k=0;k<ml;k++){A[k]=5+(int)(RDBL()*5);B[k]=5+(int)(RDBL()*5);}
  } else { int d=(int)(RDBL()*3); lb=W-d; if(lb<1)lb=1; int ml=la>lb?la:lb;
    for(int k=0;k<ml;k++){A[k]=(int)(RDBL()*10);B[k]=(int)(RDBL()*10);}
  }
  *rs=st;
  int GW=(la>lb?la:lb)+2; ex->GW=GW;
  int NC=GW*GW; ex->len=NC;
  ex->tape=(int*)malloc(NC*4); ex->target=(int*)malloc(NC*4);
  for(int p=0;p<NC;p++){ex->tape[p]=12;ex->target[p]=12;}
  ex->tape[0]=10;
  for(int k=0;k<la;k++)ex->tape[k+1]=A[k];
  for(int k=0;k<lb;k++)ex->tape[(k+1)*GW]=B[k];
  for(int p=0;p<NC;p++)ex->target[p]=ex->tape[p];
  static int acc[128]; static int res[128];
  for(int k=0;k<128;k++){acc[k]=0;res[k]=0;}
  for(int i=0;i<la;i++)for(int j=0;j<lb;j++)acc[i+j]+=A[i]*B[j];
  int nd=la+lb; int c=0;
  for(int k=0;k<nd;k++){int t=acc[k]+c; res[k]=t%10; c=t/10;}
  while(c>0&&nd<128){res[nd]=c%10; c/=10; nd++;}
  while(nd>1&&res[nd-1]==0)nd--;
  for(int t=0;t<nd;t++){
    int pp;
    if(t<GW-1) pp=(GW-1)*GW+(1+t);
    else pp=(GW-2-(t-(GW-1)))*GW+(GW-1);
    ex->target[pp]=res[t];
  }
  #undef RD
  #undef RDBL
}
typedef struct { int n,exact,errCells,cells; int un,uex,hn,hex,cn,cex; } EvalRes;
static EvalRes eval_strat(int W,int n,uint32_t seed){
  EvalRes R; memset(&R,0,sizeof(R)); R.n=n;
  uint32_t rs=seed?seed:1;
  int steps=T>6*(W+2)+10?T:6*(W+2)+10;
  float *state=(float*)malloc((size_t)(W+2)*(W+2)*S*4);
  long c999tot=0,c999err=0;
  for(int i=0;i<n;i++){
    ExBig ex; gen_tagged(W,&rs,&ex);
    eval_lean(&ex,steps,state);
    int ok=1;
    for(int p=0;p<ex.len;p++){
      int am; ce_loss_argmax(state,p,ex.target[p],&am);
      /* BossFightA v1: census999 dropped (aligned-pair definition only) */
      int yy=p/ex.GW, xx=p%ex.GW; int border=((yy==ex.GW-1&&xx>=1)||(xx==ex.GW-1&&yy>=1));
      if(am!=ex.target[p]){if(border)ok=0;R.errCells++;}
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

int main(int argc,char **argv){
  uint32_t seed=12345; int iters=18000; int detach=0;
  const char *outPath="nca-out.json"; const char *wPath="nca-weights.bin";
  for(int i=1;i<argc;i++){
    if(!strcmp(argv[i],"--seed")&&i+1<argc)seed=(uint32_t)strtoul(argv[++i],NULL,10);
    else if(!strcmp(argv[i],"--iters")&&i+1<argc)iters=atoi(argv[++i]);
    else if(!strcmp(argv[i],"--detach")&&i+1<argc)detach=atoi(argv[++i]);
    else if(!strcmp(argv[i],"--causal"))CAUSAL=1;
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
  double t0=now_sec();
  int auxIdx=(T-6>=detach)?(T-6-detach):-1;
  /* log rows stored in temp file lines */
  char logbuf[65536]; logbuf[0]=0; size_t loglen=0;
  int firstPerfectIter=-1;
  for(int it=1;it<=iters;it++){
    asyncP=(it>(int)(iters*0.75))?1.0f:0.5f;
    grad_zero();
    double totL=0;
    for(int b=0;b<BATCH;b++){
      ExSmall ex; rand_example(4,NULL,&ex);
      int N=ex.len;
      float *initState;
      float zeroInit[64*12]; memset(zeroInit,0,sizeof(zeroInit));
      if(detach>0){ forward_detach(&ex,detach,1); initState=lean_s; }
      else initState=zeroInit;
      forward_phase(&ex,T2,1,initState);
      /* final loss */
      float *st=curStatesPtr(T2,N); double L=0;
      for(int p=0;p<N;p++)L+=ce_loss_argmax(st,p,ex.target[p],NULL);
      totL+=L/N;
      backward_phase(&ex,T2,auxIdx,N);
    }
    grad_scale(1.0f/BATCH);
    float lr=LR*(it>(int)(iters*0.7)?0.3f:1.0f);
    adam_step(it,lr);
    if(it%1000==0||it==1){
      /* quick W6 eval n=30 tagged seed 999 fresh */
      EvalRes q=eval_strat(4,30,999);
      double el=now_sec()-t0;
      if(firstPerfectIter<0&&q.exact==q.n)firstPerfectIter=it;
      char line[256]; int ll=snprintf(line,sizeof(line),"{\"iter\":%d,\"loss\":%.4f,\"W6exact30\":%d,\"W6cell30\":%.4f,\"elapsed\":%.1f}",it,totL/BATCH,q.exact,q.n?q.cells?1.0-(double)q.errCells/(double)q.cells:0:0,el);
      if(loglen+ll+2<sizeof(logbuf)){memcpy(logbuf+loglen,line,ll);loglen+=ll;logbuf[loglen++]=',';logbuf[loglen]=0;}
      printf("iter %d loss %.4f W6exact30 %d cell %.3f elapsed %.1fs\n",it,totL/BATCH,q.exact,q.cells?1.0-(double)q.errCells/(double)q.cells:0,el); fflush(stdout);
    }
  }
  double trainSec=now_sec()-t0;
  /* weights out */
  {
    FILE *f=fopen(wPath,"wb");
    if(f){fwrite(P.W1,4,H*IN,f);fwrite(P.b1,4,H,f);fwrite(P.W2,4,S*H,f);fwrite(P.b2,4,S,f);fwrite(P.Wh,4,OUT*S,f);fwrite(P.bh,4,OUT,f);fclose(f);}
  }
  int widths[]={2,3,4,6,8,10,14,20};
  int ns[]={60,60,60,60,60,60,60,60};
  char evalbuf[8192]; int eoff=0;
  for(int wi=0;wi<8;wi++){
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
