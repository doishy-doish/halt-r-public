#define _POSIX_C_SOURCE 199309L
/* nca-c-train.c — 1D NCA adder trainer (C port of JS prototype nca-train.js retrain2).
   Architecture: S=12 state, H=64 hidden, IN=20 one-hot digits + 3*S neighbours = 56, OUT=10.
   Train widths 4-6 only. --detach K: run K steps forward-only (no grad tape), backprop last T-K (phantom/truncated BPTT). K=0 = full BPTT.
   Build: cc -O3 -march=native -ffast-math -std=c11 -Wall -o nca nca-c-train.c -lm
*/
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <time.h>

static const int S=12, H=64, DIG=20, IN=56, OUT=10, T=26;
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
typedef struct { int W; int a[8],b[8],target[9],cin[9]; } ExSmall;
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
  int c=0; for(int p=0;p<W;p++){ex->cin[p]=c; int s=ex->a[p]+ex->b[p]+c; ex->target[p]=s%10; c=(s>=10)?1:0;}
  ex->cin[W]=c; ex->target[W]=c;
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
      for(int i=0;i<H;i++){float acc=P.b1[i];const float *row=P.W1+(size_t)i*IN; for(int j=0;j<IN;j++)acc+=row[j]*xo[j]; ho[i]=tanhf(acc);}
      for(int k=0;k<S;k++){
        float acc=P.b2[k];const float *row=P.W2+(size_t)k*H; for(int i=0;i<H;i++)acc+=row[i]*ho[i];
        sn[p*S+k]=mk?tanhf(s[p*S+k]+acc):s[p*S+k];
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
      for(int i=0;i<H;i++){float acc=P.b1[i];const float *row=P.W1+(size_t)i*IN; for(int j=0;j<IN;j++)acc+=row[j]*xo[j]; ho[i]=tanhf(acc);}
      for(int k=0;k<S;k++){
        float acc=P.b2[k];const float *row=P.W2+(size_t)k*H; for(int i=0;i<H;i++)acc+=row[i]*ho[i];
        sn[p*S+k]=mk?tanhf(s[p*S+k]+acc):s[p*S+k];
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
      for(int i=0;i<H;i++){float acc=P.b1[i];const float *row=P.W1+(size_t)i*IN; for(int j=0;j<IN;j++)acc+=row[j]*xo[j]; ho[i]=tanhf(acc);}
      for(int k=0;k<S;k++){float acc=P.b2[k];const float *row=P.W2+(size_t)k*H; for(int i=0;i<H;i++)acc+=row[i]*ho[i]; sn[p*S+k]=tanhf(s[p*S+k]+acc);}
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
  int c=0; for(int p=0;p<W;p++){ex->cin[p]=c;int s=ex->a[p]+ex->b[p]+c;ex->target[p]=s%10;c=(s>=10)?1:0;}
  ex->cin[W]=c; ex->target[W]=c;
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
      if(p<W&&ex.a[p]==9&&ex.b[p]==9&&ex.cin[p]==1){c999tot++; if(am!=ex.target[p])c999err++;}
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
      for(int p=0;p<W;p++)if(ex.a[p]==9&&ex.b[p]==9&&ex.cin[p]==1){int am;ce_loss_argmax(state,p,ex.target[p],&am);tot++; if(am!=ex.target[p])err++;}
      free(ex.a);free(ex.b);free(ex.target);free(ex.cin);
    }
    free(state);
  }
  return tot*1000000L+err;
}
static double now_sec(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); return ts.tv_sec+ts.tv_nsec*1e-9; }

/* ---- trend inspector (read-only; eval path cloned from nca-c-train.c, main replaced) ---- */
static int load_params(const char *path){
  params_alloc(&P);
  FILE *f=fopen(path,"rb"); if(!f){fprintf(stderr,"LOAD-OPEN-FAIL %s\n",path); return 0;}
  int ok=1;
  ok = ok && (fread(P.W1,4,H*IN,f)==(size_t)(H*IN));
  ok = ok && (fread(P.b1,4,H,f)==(size_t)H);
  ok = ok && (fread(P.W2,4,S*H,f)==(size_t)(S*H));
  ok = ok && (fread(P.b2,4,S,f)==(size_t)S);
  ok = ok && (fread(P.Wh,4,OUT*S,f)==(size_t)(OUT*S));
  ok = ok && (fread(P.bh,4,OUT,f)==(size_t)OUT);
  fclose(f);
  if(!ok)fprintf(stderr,"LOAD-SHORT %s\n",path);
  return ok;
}
static void run_fam(const char *label,int W,int la,int lb,int mode,int n,int tickMul,int det){
  double t0=now_sec();
  int steps0 = T>4*W+10 ? T : 4*W+10;
  int steps = steps0*tickMul;
  float *state=(float*)malloc((size_t)(W+1)*S*4);
  if(!state){fprintf(stderr,"OOM\n");exit(1);}
  int exact=0; long errCells=0;
  int feList[64]; int feN=0;
  for(int idx=0;idx<n;idx++){
    ExBig ex; ex.W=W; ex.type=mode;
    ex.a=(int*)malloc((size_t)(W>0?W:1)*4); ex.b=(int*)malloc((size_t)(W>0?W:1)*4);
    ex.target=(int*)malloc((size_t)(W+1)*4); ex.cin=(int*)malloc((size_t)(W+1)*4);
    for(int p=0;p<W;p++){
      int av=0,bv=0;
      if(mode==2){ av=9; bv=0; if(p==0)bv=1+(idx%3); }
      else if(mode==1){ av=(p<la)?(int)(rng_dbl()*10):0; bv=(p<lb)?(int)(rng_dbl()*(double)(10-av)):0; }
      else { av=(p<la)?(int)(rng_dbl()*10):0; bv=(p<lb)?(int)(rng_dbl()*10):0; }
      ex.a[p]=av; ex.b[p]=bv;
    }
    if(mode==2&&idx>=3){ for(int p=0;p<W;p++){int t=ex.a[p];ex.a[p]=ex.b[p];ex.b[p]=t;} }
    int c=0; for(int p=0;p<W;p++){ex.cin[p]=c; int s=ex.a[p]+ex.b[p]+c; ex.target[p]=s%10; c=(s>=10)?1:0;}
    ex.cin[W]=c; ex.target[W]=c;
    eval_lean(&ex,steps,state);
    int firstErr=-1; long ec=0;
    for(int p=0;p<W+1;p++){ int am; ce_loss_argmax(state,p,ex.target[p],&am); if(am!=ex.target[p]){ if(firstErr<0)firstErr=p; ec++; } }
    if(ec==0)exact++; else if(feN<64)feList[feN++]=firstErr;
    errCells+=ec;
    if(det)printf("CASE %s idx=%d exact=%d firstErr=%d errCells=%ld\n",label,idx,ec==0,firstErr,ec);
    free(ex.a);free(ex.b);free(ex.target);free(ex.cin);
  }
  free(state);
  int feMin=-1,feMed=-1;
  if(feN>0){ for(int i=0;i<feN;i++)for(int j=i+1;j<feN;j++)if(feList[j]<feList[i]){int t=feList[i];feList[i]=feList[j];feList[j]=t;} feMin=feList[0]; feMed=feList[feN/2]; }
  printf("FAM %s W=%d la=%d lb=%d mode=%d tickmul=%d steps=%d exact=%d/%d errCells=%ld cells=%ld firstErrMin=%d firstErrMed=%d nErrCases=%d t=%.1f\n",label,W,la,lb,mode,tickMul,steps,exact,n,errCells,(long)(W+1)*n,feMin,feMed,feN,now_sec()-t0);
  fflush(stdout);
}
/* ---- libchain inspector (HR996 cheap chain test): eval path cloned from trend inspector.
   Tests: (1) W100 validate vs HR980 protocol; (2) asymmetric la/lb families at W100/W1000
   (steps=W+26 causal settling; failures re-run at 4W+10 to separate settle-vs-bin);
   (3) flat-string parse chain "A+B=" -> LSD arrays -> bin -> digits vs independent string-add oracle.
   Reference chain here is a labelled harness smoke test, NOT discovery (no BFS). ---- */
static int run_case_arr(const int *a,const int *b,int W,int steps,int *outDig){
  ExBig ex; ex.W=W; ex.type=0;
  ex.a=(int*)malloc((size_t)W*4); ex.b=(int*)malloc((size_t)W*4);
  ex.target=(int*)malloc((size_t)(W+1)*4); ex.cin=(int*)malloc((size_t)(W+1)*4);
  for(int p=0;p<W;p++){ex.a[p]=a[p];ex.b[p]=b[p];}
  int c=0; for(int p=0;p<W;p++){ex.cin[p]=c;int sm=a[p]+b[p]+c;ex.target[p]=sm%10;c=(sm>=10)?1:0;}
  ex.cin[W]=c;ex.target[W]=c;
  float *state=(float*)malloc((size_t)(W+1)*S*4);
  if(!state){fprintf(stderr,"OOM\n");exit(1);}
  eval_lean(&ex,steps,state);
  int ec=0;
  for(int p=0;p<W+1;p++){int am;ce_loss_argmax(state,p,ex.target[p],&am);outDig[p]=am;if(am!=ex.target[p])ec++;}
  free(state);free(ex.a);free(ex.b);free(ex.target);free(ex.cin);
  return ec;
}
static void run_fam2(const char *label,int W,int la,int lb,int n){
  double t0=now_sec();
  int steps=W+26;
  int exact=0; long errCells=0;
  int *fa=NULL,*fb=NULL; int nf=0,fcap=0;
  int *outDig=(int*)malloc((size_t)(W+1)*4);
  int *a=(int*)malloc((size_t)W*4),*b=(int*)malloc((size_t)W*4);
  for(int idx=0;idx<n;idx++){
    for(int p=0;p<W;p++){ a[p]=(p<la)?(int)(rng_dbl()*10):0; b[p]=(p<lb)?(int)(rng_dbl()*10):0; }
    int ec=run_case_arr(a,b,W,steps,outDig);
    if(ec==0)exact++; else { errCells+=ec;
      if(nf==fcap){fcap=fcap?fcap*2:8; fa=(int*)realloc(fa,(size_t)fcap*W*4); fb=(int*)realloc(fb,(size_t)fcap*W*4);}
      memcpy(fa+(size_t)nf*W,a,(size_t)W*4); memcpy(fb+(size_t)nf*W,b,(size_t)W*4); nf++;
    }
  }
  int confPass=0;
  for(int i=0;i<nf;i++){ int ec=run_case_arr(fa+(size_t)i*W,fb+(size_t)i*W,W,4*W+10,outDig); if(ec==0)confPass++; }
  printf("FAM %s W=%d la=%d lb=%d steps=%d exact=%d/%d errCells=%ld failConfirm4W=%d/%d t=%.1f\n",label,W,la,lb,steps,exact,n,errCells,confPass,nf,now_sec()-t0);
  fflush(stdout);
  free(outDig);free(a);free(b);free(fa);free(fb);
}
static void str_add(const char *A,const char *B,char *out){
  int la=(int)strlen(A),lb=(int)strlen(B); int W=la>lb?la:lb; int c=0;
  for(int p=0;p<=W;p++){ int av=p<la?A[la-1-p]-'0':0, bv=p<lb?B[lb-1-p]-'0':0; int sm=av+bv+c; out[W-p]=(char)('0'+sm%10); c=sm>=10?1:0; }
  out[W+1]=0;
  int i=0; while(out[i]=='0'&&out[i+1])i++;
  if(i)memmove(out,out+i,strlen(out+i)+1);
}
static int parse_flat(const char *flat,int *a,int *b){
  const char *plus=strchr(flat,'+'); if(!plus)return -1;
  int la=(int)(plus-flat); int lb=0; while(flat[la+1+lb]&&flat[la+1+lb]!='=')lb++;
  int W=la>lb?la:lb;
  for(int p=0;p<W;p++){ a[p]=(p<la)?flat[la-1-p]-'0':0; b[p]=(p<lb)?flat[la+1+(lb-1-p)]-'0':0; }
  return W;
}
static void run_strchain(void){
  const char *edges[]={"0+42=","99+1=","999+9=","1+999=","5+5=","999+1=","1000+1=","1+1000=","0+0=","129+871="};
  int tot=0,exact=0;
  for(int pass=0;pass<2;pass++){
    int nedge=pass==0?(int)(sizeof(edges)/sizeof(edges[0])):30;
    for(int i=0;i<nedge;i++){
      char flat[64]; char Astr[32],Bstr[32];
      if(pass==0){ const char *e=edges[i]; const char *pl=strchr(e,'+'); int la=(int)(pl-e); int lb=0; while(e[la+1+lb]&&e[la+1+lb]!='=')lb++;
        memcpy(Astr,e,la);Astr[la]=0; memcpy(Bstr,e+la+1,lb);Bstr[lb]=0; snprintf(flat,sizeof(flat),"%s",e);
      } else {
        int la=1+(int)(rng_dbl()*20), lb=1+(int)(rng_dbl()*20);
        for(int k=0;k<la;k++)Astr[k]=(char)('0'+(int)(rng_dbl()*10)); Astr[la]=0; if(Astr[0]=='0'&&la>1)Astr[0]='1';
        for(int k=0;k<lb;k++)Bstr[k]=(char)('0'+(int)(rng_dbl()*10)); Bstr[lb]=0; if(Bstr[0]=='0'&&lb>1)Bstr[0]='1';
        snprintf(flat,sizeof(flat),"%s+%s=",Astr,Bstr);
      }
      int *a=(int*)calloc(64,4),*b=(int*)calloc(64,4);
      int W=parse_flat(flat,a,b);
      char expect[80]; str_add(Astr,Bstr,expect);
      int steps=2*W+26;
      int *outDig=(int*)malloc((size_t)(W+1)*4);
      int ec=run_case_arr(a,b,W,steps,outDig);
      char got[80]; int hi=W; while(hi>0&&outDig[hi]==0)hi--;
      for(int p=hi;p>=0;p--)got[hi-p]=(char)('0'+outDig[p]); got[hi+1]=0;
      int ok=(ec==0)&&!strcmp(got,expect);
      if(ok)exact++;
      printf("STR %s expect=%s got=%s exact=%d ec=%d\n",flat,expect,got,ok,ec); fflush(stdout);
      tot++; free(a);free(b);free(outDig);
    }
  }
  printf("STRCHAIN exact=%d/%d\n",exact,tot); fflush(stdout);
}
int main(int argc,char **argv){
  const char *binPath=NULL;
  for(int i=1;i<argc;i++){
    if(!strcmp(argv[i],"--bin")&&i+1<argc)binPath=argv[++i];
    else if(!strcmp(argv[i],"--causal"))CAUSAL=1;
  }
  if(!binPath){fprintf(stderr,"need --bin\n");return 2;}
  if(!load_params(binPath))return 3;
  printf("LIBCHAIN bin=%s causal=%d params=%d\n",binPath,CAUSAL,param_count()); fflush(stdout);
  double tv0=now_sec();
  EvalRes v1=eval_strat(100,60,4242);
  printf("VALIDATE W100 exact=%d/%d errCells=%d t=%.1f\n",v1.exact,v1.n,v1.errCells,now_sec()-tv0); fflush(stdout);
  if(v1.exact!=v1.n){printf("VALIDATE-FAIL abort\n");return 4;}
  rng_seed(20261226);
  double t0=now_sec();
  run_fam2("eq100",100,100,100,10);
  run_fam2("asym100",100,1,100,10);
  run_fam2("asym100",100,100,1,10);
  run_fam2("asym100",100,50,100,10);
  run_fam2("asym100",100,100,50,10);
  run_fam2("eq1000",1000,1000,1000,3);
  run_fam2("asym1000",1000,1,1000,2);
  run_fam2("asym1000",1000,1000,1,2);
  run_fam2("asym1000",1000,500,1000,2);
  run_strchain();
  printf("DONE total=%.1f\n",now_sec()-t0);
  return 0;
}
