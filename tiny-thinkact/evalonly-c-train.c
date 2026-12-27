#define _POSIX_C_SOURCE 199309L
/* evalonly-c-train.c HR1087 — eval-only harness sliced verbatim from ncabig4-c-train.c (eval path identical); loads a weights bin, runs eval_strat + optional settle probe (tolerance PINNED 1e-9 maxdiff, in-code). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <time.h>
static const int S=32, H=384, DIG=20, IN=116, OUT=10, T=26;
static int CAUSAL=0;
static float DILUTF=1.0f;
static int REUSEBUF=0;
static int FREEZE=0; /* HR1087 S3: settle-frozen rollout (stop ticking when maxdiff<1e-9) */
static int NTHREADS=1;
typedef struct { float *W1,*b1,*W2,*b2,*Wh,*bh; } Params;
typedef struct { int W; int a[8],b[8],target[9],cin[9]; } ExSmall;
typedef struct { int W; int *a,*b,*target,*cin; int type; } ExBig;
static Params P;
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
static float *allocf(size_t n){ float *p=(float*)calloc(n,sizeof(float)); if(!p){fprintf(stderr,"OOM\n");exit(1);} return p; }
static void params_alloc(Params *q){
  q->W1=allocf((size_t)H*IN); q->b1=allocf(H); q->W2=allocf((size_t)S*H); q->b2=allocf(S); q->Wh=allocf((size_t)OUT*S); q->bh=allocf(OUT);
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

/* HR1087 S3 settle-frozen rollout: identical per-tick ops to eval_lean; stops ticking once maxdiff<1e-9 (pinned L9 tol) */
static void eval_lean_fz(const ExBig *ex,int steps,float *outState){
  int W=ex->W,N=W+1;
  float *s=(float*)calloc((size_t)N*S,4),*sn=(float*)calloc((size_t)N*S,4),*x=(float*)calloc((size_t)N*IN,4),*h=(float*)calloc((size_t)N*H,4);
  if(!s||!sn||!x||!h){fprintf(stderr,"OOM evalfz\n");exit(1);}
  for(int t=0;t<steps;t++){
    for(int p=0;p<N;p++){
      float *xo=x+(size_t)p*IN; for(int j=0;j<IN;j++)xo[j]=0.0f;
      if(p<W){xo[ex->a[p]]=1.0f;xo[10+ex->b[p]]=1.0f;}
      for(int k=0;k<S;k++){xo[DIG+k]=(p>0)?s[(p-1)*S+k]*DILUTF:0.0f; xo[DIG+S+k]=s[p*S+k]*DILUTF; xo[DIG+2*S+k]=(!CAUSAL&&p<N-1)?s[(p+1)*S+k]*DILUTF:0.0f;}
      float *ho=h+(size_t)p*H;
      for(int i=0;i<H;i++){float acc=P.b1[i];const float *row=P.W1+(size_t)i*IN; for(int j=0;j<IN;j++)acc+=row[j]*xo[j]; ho[i]=ptanhf(acc);}
      for(int k=0;k<S;k++){float acc=P.b2[k];const float *row=P.W2+(size_t)k*H; for(int i=0;i<H;i++)acc+=row[i]*ho[i]; sn[p*S+k]=ptanhf(s[p*S+k]+acc);}
    }
    double md=0; for(int i=0;i<N*S;i++){double d=fabs((double)sn[i]-(double)s[i]); if(d>md)md=d;}
    float *tmp=s;s=sn;sn=tmp;
    if(t>=1&&md<1e-9)break;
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
    if(FREEZE)eval_lean_fz(&cases[i],steps,state);else eval_lean(&cases[i],steps,state);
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

static double now_sec(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); return ts.tv_sec+ts.tv_nsec*1e-9; }


static double settle_probe(const ExBig *ex,int maxSteps,double tol,int *outSettle,double *diffAt,int nDiff){
  /* sync rollout identical ops to eval_lean; track max|ds| per tick; settle = first tick maxdiff < tol */
  int W=ex->W,N=W+1;
  float *s=(float*)calloc((size_t)N*S,4),*sn=(float*)calloc((size_t)N*S,4),*x=(float*)calloc((size_t)N*IN,4),*h=(float*)calloc((size_t)N*H,4);
  if(!s||!sn||!x||!h){fprintf(stderr,"OOM settle\n");exit(1);}
  int di=0; *outSettle=-1;
  for(int t=1;t<=maxSteps;t++){
    for(int p=0;p<N;p++){
      float *xo=x+(size_t)p*IN; for(int j=0;j<IN;j++)xo[j]=0.0f;
      if(p<W){xo[ex->a[p]]=1.0f;xo[10+ex->b[p]]=1.0f;}
      for(int k=0;k<S;k++){xo[DIG+k]=(p>0)?s[(p-1)*S+k]*DILUTF:0.0f; xo[DIG+S+k]=s[p*S+k]*DILUTF; xo[DIG+2*S+k]=(!CAUSAL&&p<N-1)?s[(p+1)*S+k]*DILUTF:0.0f;}
      float *ho=h+(size_t)p*H;
      for(int i=0;i<H;i++){float acc=P.b1[i];const float *row=P.W1+(size_t)i*IN; for(int j=0;j<IN;j++)acc+=row[j]*xo[j]; ho[i]=ptanhf(acc);}
      for(int k=0;k<S;k++){float acc=P.b2[k];const float *row=P.W2+(size_t)k*H; for(int i=0;i<H;i++)acc+=row[i]*ho[i]; sn[p*S+k]=ptanhf(s[p*S+k]+acc);}
    }
    double md=0; for(int i=0;i<N*S;i++){double d=fabs((double)sn[i]-(double)s[i]); if(d>md)md=d;}
    if(di<nDiff)diffAt[di++]=md;
    float *tmp=s;s=sn;sn=tmp;
    if(*outSettle<0 && md<tol) *outSettle=t;
    if(*outSettle>0 && t>=*outSettle+2) break;
  }
  free(s);free(sn);free(x);free(h);
  return di>0?diffAt[di-1]:0;
}
int main(int argc,char **argv){
  const char *binPath="lp-a4full.bin"; const char *outPath="eval-out.json";
  char widthsSpec[256]="1000:20"; char settleSpec[128]="";
  for(int i=1;i<argc;i++){
    if(!strcmp(argv[i],"--bin")&&i+1<argc)binPath=argv[++i];
    else if(!strcmp(argv[i],"--out")&&i+1<argc)outPath=argv[++i];
    else if(!strcmp(argv[i],"--widths")&&i+1<argc)strncpy(widthsSpec,argv[++i],255);
    else if(!strcmp(argv[i],"--settle")&&i+1<argc)strncpy(settleSpec,argv[++i],127);
    else if(!strcmp(argv[i],"--threads")&&i+1<argc)NTHREADS=atoi(argv[++i]);
    else if(!strcmp(argv[i],"--freeze"))FREEZE=1;
  }
  params_alloc(&P);
  FILE *bf=fopen(binPath,"rb"); if(!bf){fprintf(stderr,"cannot open bin %s\n",binPath);return 2;}
  float *arrs[6]={P.W1,P.b1,P.W2,P.b2,P.Wh,P.bh}; int sizes[6]={H*IN,H,S*H,S,OUT*S,OUT};
  for(int a=0;a<6;a++){ if(fread(arrs[a],4,(size_t)sizes[a],bf)!=(size_t)sizes[a]){fprintf(stderr,"short bin\n");return 3;} }
  fclose(bf);
  double t0=now_sec();
  char evalbuf[8192]; int eoff=0; int first=1;
  char *save=NULL; char *tok=strtok_r(widthsSpec,",",&save);
  while(tok){
    int W=0,n=0; if(sscanf(tok,"%d:%d",&W,&n)==2&&W>0&&n>0){
      EvalRes r=eval_strat(W,n,4242);
      double exact=r.n?(double)r.exact/r.n:0, cell=r.cells?1.0-(double)r.errCells/r.cells:0;
      int ll=snprintf(evalbuf+eoff,sizeof(evalbuf)-eoff,"%s\"%d\": {\"exact\":%.4f,\"cell\":%.4f,\"uniformExact\":\"%d/%d\",\"highExact\":\"%d/%d\",\"chainExact\":\"%d/%d\"}",first?"":",",W,exact,cell,r.uex,r.un,r.hex,r.hn,r.cex,r.cn);
      if(ll>0)eoff+=ll; first=0;
      printf("eval W%d exact %.4f cell %.4f uniform %d/%d elapsed %.1fs\n",W,exact,cell,r.uex,r.un,now_sec()-t0); fflush(stdout);
    }
    tok=strtok_r(NULL,",",&save);
  }
  char settlebuf[4096]; settlebuf[0]=0; int soff=0;
  if(settleSpec[0]){
    int W=0,n=0; if(sscanf(settleSpec,"%d:%d",&W,&n)==2&&W>0&&n>0){
      uint32_t rs=4242; int steps=T>4*W+10?T:4*W+10; if(steps>600)steps=600;
      soff+=snprintf(settlebuf+soff,sizeof(settlebuf)-soff,"\"%d\":{\"tol\":1e-9,\"capTicks\":%d,\"cases\":[",W,steps);
      for(int ci=0;ci<n;ci++){
        ExBig ex; gen_tagged(W,&rs,&ex);
        int st=-1; double diffs[8]={0,0,0,0,0,0,0,0}; int ticksAt[8]={10,26,50,100,200,300,450,599};
        /* probe records first 8 tick diffs only via early ticks; recompute cheap: run probe, diffs sampled in order */
        settle_probe(&ex,steps,1e-9,&st,diffs,8);
        /* NOTE diffs[] holds ticks1..8 (sampled early); full curve via tick100 floor check alternative below */
        int ll=snprintf(settlebuf+soff,sizeof(settlebuf)-soff,"%s{\"settleTick\":%d,\"diffT1\":%.3e,\"diffT2\":%.3e,\"diffT3\":%.3e,\"diffT4\":%.3e}",ci?",":"",st,diffs[0],diffs[1],diffs[2],diffs[3]);
        if(ll>0)soff+=ll;
        printf("settle W%d case%d settleTick %d (tol1e-9 cap%d) elapsed %.1fs\n",W,ci,st,steps,now_sec()-t0); fflush(stdout);
        free(ex.a);free(ex.b);free(ex.target);free(ex.cin);
      }
      soff+=snprintf(settlebuf+soff,sizeof(settlebuf)-soff,"]}");
    }
  }
  FILE *f=fopen(outPath,"w"); if(!f){fprintf(stderr,"cannot open out\n");return 1;}
  fprintf(f,"{\"bin\":\"%s\",\"threads\":%d,\"elapsed\":%.1f,\"eval\":{%s},\"settle\":{%s}}\n",binPath,NTHREADS,now_sec()-t0,evalbuf,settlebuf);
  fclose(f);
  printf("DONE evalonly elapsed %.1fs\n",now_sec()-t0);
  return 0;
}
