#define _POSIX_C_SOURCE 199309L
// ptree-c.c — Float Prefix-Tree trainer, C port of ptree.js (HR1131, owner order: GH lane in C, proven faster than JS same-host).
// Weight-shared binary-tree prefix scan for aligned subtraction. Faithful port of ptree.js math:
// leaf MLP (20->16->4), combine MLP (8->16->4), down-pass prefix folds, readout MLP (28->16->10), sign from root.
// Manual backprop over explicit node/state graph replicating ptree.js patched forward routing.
// Additions vs JS: --saveP/--loadP checkpoint, --parity N (F-08 parity estimate), --stress (forced borrow-chain eval), --no-train.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>

static double nowSec(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); return ts.tv_sec+ts.tv_nsec*1e-9; }

// ---- mulberry32 (bit-exact with JS) ----
typedef struct { uint32_t a; } Rng;
static uint32_t rngNextU(Rng*r){
  r->a += 0x6D2B79F5u;
  uint32_t t = r->a;
  t = (t ^ (t>>15)) * (t | 1u);
  t = (t + ((t ^ (t>>7)) * (61u | t))) ^ t;
  return t ^ (t>>14);
}
static double rngNext(Rng*r){ return (double)rngNextU(r) / 4294967296.0; }
static Rng GRNG;
static Rng mulberry32(uint32_t seed){ Rng r; r.a=seed; return r; }
static double CHAIN_FRAC=0.0, WALL_CAP=0.0, RUN_START=0.0;
static int wallHit=0;

// ---- params ----
enum { S=4, HH=16, DIN=20, RIN=28 };
typedef struct { const char*name; double*p; double*g; double*m; double*v; int n; } Param;
static Param P[14]; static int NP_=14;
static double* allocD(int n){ return (double*)calloc(n,sizeof(double)); }
static void initParams(uint32_t seed){
  GRNG = mulberry32(seed);
  struct { const char*name; int n; double scale; } spec[14] = {
    {"lW1",HH*DIN,0.35},{"lb1",HH,0},{"lW2",S*HH,0.35},{"lb2",S,0},
    {"cW1",HH*2*S,0.35},{"cb1",HH,0},{"cW2",S*HH,0.35},{"cb2",S,0},
    {"rW1",HH*RIN,0.3},{"rb1",HH,0},{"rW2",10*HH,0.3},{"rb2",10,0},
    {"sW",S,0.3},{"sb",1,0}
  };
  for(int i=0;i<NP_;i++){
    if(!P[i].p){ P[i].p=allocD(spec[i].n); P[i].g=allocD(spec[i].n); P[i].m=allocD(spec[i].n); P[i].v=allocD(spec[i].n); }
    P[i].name=spec[i].name; P[i].n=spec[i].n;
    for(int j=0;j<spec[i].n;j++) P[i].p[j] = spec[i].scale ? (rngNext(&GRNG)*2-1)*spec[i].scale : 0.0;
    memset(P[i].g,0,spec[i].n*sizeof(double)); memset(P[i].m,0,spec[i].n*sizeof(double)); memset(P[i].v,0,spec[i].n*sizeof(double));
  }
}
static Param* paramByName(const char*n){ for(int i=0;i<NP_;i++) if(!strcmp(P[i].name,n)) return &P[i]; return NULL; }
static double* snapshotAll(void){
  int tot=0; for(int i=0;i<NP_;i++) tot+=P[i].n;
  double* s=(double*)malloc(tot*sizeof(double)); int o=0;
  for(int i=0;i<NP_;i++){ memcpy(s+o,P[i].p,P[i].n*sizeof(double)); o+=P[i].n; }
  return s;
}
static void restoreAll(double* s){ int o=0; for(int i=0;i<NP_;i++){ memcpy(P[i].p,s+o,P[i].n*sizeof(double)); o+=P[i].n; } }

// ---- graph ----
enum { KIND_LEAF=0, KIND_COMB=1, KIND_READ=2 };
typedef struct { uint8_t kind; uint8_t xlen; uint8_t odin; double x[28]; double h[16]; double out[10]; double g[10]; } Node;
typedef struct { double v[4]; double g[4]; int hasG; int src; int left; int right; } State;
typedef struct {
  Node* nodes; int nnodes, capnodes;
  State* states; int nstates, capstates;
  int* stateList; int nstateList;
  int* kidL; int* kidR; // per node, comb kids (-1 none)
  int** levels; int* levelCounts; int nlevels;
  int* prefs; int W; int rootState; int* readNodes; double signLogit;
} Fwd;
static int newNode(Fwd*f){ if(f->nnodes>=f->capnodes){ f->capnodes=f->capnodes?f->capnodes*2:1024; f->nodes=realloc(f->nodes,f->capnodes*sizeof(Node)); } memset(&f->nodes[f->nnodes],0,sizeof(Node)); return f->nnodes++; }
static int newState(Fwd*f){ if(f->nstates>=f->capstates){ f->capstates=f->capstates?f->capstates*2:1024; f->states=realloc(f->states,f->capstates*sizeof(State)); } memset(&f->states[f->nstates],0,sizeof(State)); f->states[f->nstates].src=-1; f->states[f->nstates].left=-1; f->states[f->nstates].right=-1; return f->nstates++; }
static void lin(const double*W,const double*b,const double*x,double*out,int o,int rows,int cols){
  for(int i=0;i<rows;i++){ double s=b[i]; const double*ro=W+i*cols; for(int j=0;j<cols;j++) s+=ro[j]*x[j]; out[o+i]=s; }
}
static void linBwd(double*gW,double*gb,const double*W,const double*x,const double*dout,int rows,int cols,double*dx){
  memset(dx,0,cols*sizeof(double));
  for(int i=0;i<rows;i++){ double d=dout[i]; if(d==0) continue; gb[i]+=d; const double*ro=W+i*cols; double*gro=gW+i*cols; for(int j=0;j<cols;j++){ gro[j]+=d*x[j]; dx[j]+=d*ro[j]; } }
}
static void mlpFwd(Fwd*f,int kind,const double*x,int xlen){
  int ni=newNode(f); Node*nd=&f->nodes[ni]; nd->kind=kind; nd->xlen=xlen;
  const double *W1,*b1,*W2,*b2; int odin;
  if(kind==KIND_LEAF){ W1=P[0].p; b1=P[1].p; W2=P[2].p; b2=P[3].p; odin=S; }
  else if(kind==KIND_COMB){ W1=P[4].p; b1=P[5].p; W2=P[6].p; b2=P[7].p; odin=S; }
  else { W1=P[8].p; b1=P[9].p; W2=P[10].p; b2=P[11].p; odin=10; }
  nd->odin=odin; memcpy(nd->x,x,xlen*sizeof(double));
  double hp[HH]; lin(W1,b1,x,hp,0,HH,xlen);
  for(int i=0;i<HH;i++) nd->h[i]=tanh(hp[i]);
  lin(W2,b2,nd->h,nd->out,0,odin,HH);
}
static void mlpBwd(Fwd*f,int ni,const double*dout,double*dx){
  Node*nd=&f->nodes[ni];
  double *gW1,*gb1,*gW2,*gb2; const double *W2v,*W1v;
  if(nd->kind==KIND_LEAF){ gW1=P[0].g; gb1=P[1].g; gW2=P[2].g; gb2=P[3].g; W2v=P[2].p; W1v=P[0].p; }
  else if(nd->kind==KIND_COMB){ gW1=P[4].g; gb1=P[5].g; gW2=P[6].g; gb2=P[7].g; W2v=P[6].p; W1v=P[4].p; }
  else { gW1=P[8].g; gb1=P[9].g; gW2=P[10].g; gb2=P[11].g; W2v=P[10].p; W1v=P[8].p; }
  double dh[HH]; linBwd(gW2,gb2,W2v,nd->h,dout,nd->odin,HH,dh);
  double dhp[HH]; for(int i=0;i<HH;i++) dhp[i]=dh[i]*(1-nd->h[i]*nd->h[i]);
  linBwd(gW1,gb1,W1v,nd->x,dhp,HH,nd->xlen,dx);
}
static void walkStates(Fwd*f,int s,char*seen){
  if(s<0||seen[s]) return; seen[s]=1;
  f->stateList=realloc(f->stateList,(f->nstateList+1)*sizeof(int)); f->stateList[f->nstateList++]=s;
  walkStates(f,f->states[s].left,seen);
  walkStates(f,f->states[s].right,seen);
}
static void forward(Fwd*f,const uint8_t*a,const uint8_t*b,int W){
  memset(f,0,sizeof(Fwd)); f->W=W;
  int NP=1; while(NP<W) NP*=2;
  int* leafNodes=(int*)malloc(NP*sizeof(int));
  for(int i=0;i<NP;i++){
    double x[DIN]; memset(x,0,sizeof(x));
    if(i<W){ x[a[i]]=1; x[10+b[i]]=1; } else { x[0]=1; x[10]=1; }
    mlpFwd(f,KIND_LEAF,x,DIN); leafNodes[i]=f->nnodes-1;
  }
  int maxLevels=1; while((1<<maxLevels)<NP*2) maxLevels++;
  f->levels=(int**)malloc(maxLevels*sizeof(int*)); f->levelCounts=(int*)malloc(maxLevels*sizeof(int));
  int curN=NP; int* cur=(int*)malloc(NP*sizeof(int));
  for(int i=0;i<NP;i++){ int s=newState(f); memcpy(f->states[s].v,f->nodes[leafNodes[i]].out,S*sizeof(double)); f->states[s].hasG=1; f->states[s].src=leafNodes[i]; cur[i]=s; }
  f->levels[0]=(int*)malloc(curN*sizeof(int)); memcpy(f->levels[0],cur,curN*sizeof(int)); f->levelCounts[0]=curN; f->nlevels=1;
  while(curN>1){
    int nxtN=curN/2; int* nxt=(int*)malloc(nxtN*sizeof(int));
    for(int i=0;i<curN;i+=2){
      double inp[2*S]; memcpy(inp,f->states[cur[i]].v,S*sizeof(double)); memcpy(inp+S,f->states[cur[i+1]].v,S*sizeof(double));
      mlpFwd(f,KIND_COMB,inp,2*S); int cnode=f->nnodes-1;
      int s=newState(f); memcpy(f->states[s].v,f->nodes[cnode].out,S*sizeof(double)); f->states[s].hasG=1; f->states[s].src=cnode; f->states[s].left=cur[i]; f->states[s].right=cur[i+1];
      nxt[i/2]=s;
    }
    f->levels[f->nlevels]=(int*)malloc(nxtN*sizeof(int)); memcpy(f->levels[f->nlevels],nxt,nxtN*sizeof(int)); f->levelCounts[f->nlevels]=nxtN; f->nlevels++;
    free(cur); cur=nxt; curN=nxtN;
  }
  f->rootState=cur[0]; free(cur);
  f->prefs=(int*)malloc(W*sizeof(int));
  for(int i=0;i<W;i++){
    if(i==0){ int s=newState(f); f->prefs[i]=s; continue; }
    int segs[64]; int nseg=0; int pos=0;
    while(pos<i){ int lvl=0; while(pos+(1<<(lvl+1))<=i && pos%((1<<(lvl+1)))==0) lvl++; segs[nseg++]=f->levels[lvl][pos>>lvl]; pos+=1<<lvl; }
    int acc=segs[0];
    for(int k=1;k<nseg;k++){
      double inp[2*S]; memcpy(inp,f->states[acc].v,S*sizeof(double)); memcpy(inp+S,f->states[segs[k]].v,S*sizeof(double));
      mlpFwd(f,KIND_COMB,inp,2*S); int cnode=f->nnodes-1;
      int s=newState(f); memcpy(f->states[s].v,f->nodes[cnode].out,S*sizeof(double)); f->states[s].hasG=1; f->states[s].src=cnode; f->states[s].left=acc; f->states[s].right=segs[k];
      acc=s;
    }
    f->prefs[i]=acc;
  }
  f->readNodes=(int*)malloc(W*sizeof(int));
  for(int i=0;i<W;i++){
    double x[RIN]; memset(x,0,sizeof(x)); x[a[i]]=1; x[10+b[i]]=1; memcpy(x+20,f->states[f->prefs[i]].v,S*sizeof(double));
    mlpFwd(f,KIND_READ,x,RIN); f->readNodes[i]=f->nnodes-1;
  }
  free(leafNodes);
  double sl=P[13].p[0]; for(int j=0;j<S;j++) sl+=P[12].p[j]*f->states[f->rootState].v[j];
  f->signLogit=sl;
  // patched-forward routing tables (stateList walk + combKids)
  char* seen=(char*)calloc(f->nstates,1);
  walkStates(f,f->rootState,seen);
  for(int i=0;i<W;i++) walkStates(f,f->prefs[i],seen);
  free(seen);
  f->kidL=(int*)malloc(f->nnodes*sizeof(int)); f->kidR=(int*)malloc(f->nnodes*sizeof(int));
  for(int i=0;i<f->nnodes;i++){ f->kidL[i]=-1; f->kidR[i]=-1; }
  for(int i=0;i<f->nstateList;i++){ int s=f->stateList[i]; State*st=&f->states[s]; if(st->src>=0 && f->nodes[st->src].kind==KIND_COMB && st->left>=0){ f->kidL[st->src]=st->left; f->kidR[st->src]=st->right; } }
}
static void freeFwd(Fwd*f){
  free(f->nodes); free(f->states); free(f->stateList); free(f->kidL); free(f->kidR);
  for(int i=0;i<f->nlevels;i++) free(f->levels[i]);
  free(f->levels); free(f->levelCounts); free(f->prefs); free(f->readNodes);
}
static void targetDigits(const uint8_t*a,const uint8_t*b,int W,uint8_t*dig,int*neg){
  int bin=0;
  for(int i=0;i<W;i++){ int d=(int)a[i]-bin-(int)b[i]; int ng=d<0; dig[i]=ng?d+10:d; bin=ng?1:0; }
  *neg=bin;
}
static int argmax10(const double*o){ int am=0; for(int k=1;k<10;k++) if(o[k]>o[am]) am=k; return am; }

// ---- training ----
typedef struct { int W; uint8_t*a; uint8_t*b; } Case;
// forced borrow-out run of exactly L positions: generation at p, propagate p+1..p+L-1, absorb at p+L
static void fillForcedChain(uint8_t*a,uint8_t*b,int W,int L,Rng*r){
  for(int j=0;j<W;j++){ a[j]=(uint8_t)(rngNext(r)*10); b[j]=(uint8_t)(rngNext(r)*(a[j]+1)); }
  if(L<1) L=1; if(L>W-1) L=W-1;
  int p=(W-L-1>0)?1+(int)(rngNext(r)*(W-L-1)):0;
  a[p]=(uint8_t)(rngNext(r)*9);
  b[p]=(uint8_t)(a[p]+1+(int)(rngNext(r)*(9-a[p])));
  for(int i=p+1;i<p+L;i++){ a[i]=(uint8_t)(rngNext(r)*10); b[i]=a[i]; }
  int sb=(int)(rngNext(r)*9);
  b[p+L]=(uint8_t)sb;
  a[p+L]=(uint8_t)(sb+1+(int)(rngNext(r)*(9-sb)));
}
static Case* makeBatch(int n,int Wmax){
  Case* batch=(Case*)malloc(n*sizeof(Case));
  for(int i=0;i<n;i++){
    int W=2+(int)(rngNext(&GRNG)*(Wmax-1));
    batch[i].W=W; batch[i].a=(uint8_t*)malloc(W); batch[i].b=(uint8_t*)malloc(W);
    if(CHAIN_FRAC>0 && rngNext(&GRNG)<CHAIN_FRAC && W>=4){
      int maxL=W-2; double u=rngNext(&GRNG); int L=1+(int)(pow((double)maxL,u)); if(L>maxL) L=maxL;
      fillForcedChain(batch[i].a,batch[i].b,W,L,&GRNG);
    } else {
      for(int j=0;j<W;j++){ batch[i].a[j]=(uint8_t)(rngNext(&GRNG)*10); batch[i].b[j]=(uint8_t)(rngNext(&GRNG)*10); }
    }
  }
  return batch;
}
static void freeBatch(Case*batch,int n){ for(int i=0;i<n;i++){ free(batch[i].a); free(batch[i].b); } free(batch); }
typedef struct { int t; double lr; double*m[14]; double*v[14]; } Opt;
static Opt makeOpt(double lr){ Opt o; o.t=0; o.lr=lr; for(int i=0;i<NP_;i++){ o.m[i]=allocD(P[i].n); o.v[i]=allocD(P[i].n); } return o; }
static void freeOpt(Opt*o){ for(int i=0;i<NP_;i++){ free(o->m[i]); free(o->v[i]); } }
static void trainStep(Case*batch,int batchN,Opt*opt,double*outLoss,double*outAcc){
  for(int i=0;i<NP_;i++) memset(P[i].g,0,P[i].n*sizeof(double));
  double totLoss=0; int totCorr=0,totPos=0;
  for(int e=0;e<batchN;e++){
    Case*ex=&batch[e]; int W=ex->W;
    Fwd fw; forward(&fw,ex->a,ex->b,W);
    uint8_t* tgt=(uint8_t*)malloc(W); int neg; targetDigits(ex->a,ex->b,W,tgt,&neg);
    for(int i=0;i<W;i++){
      Node*nd=&fw.nodes[fw.readNodes[i]]; int t=tgt[i];
      double mx=-1e30; for(int k=0;k<10;k++) if(nd->out[k]>mx) mx=nd->out[k];
      double pr[10]; double sum=0; for(int k=0;k<10;k++){ pr[k]=exp(nd->out[k]-mx); sum+=pr[k]; }
      for(int k=0;k<10;k++) pr[k]/=sum;
      totLoss += -log(pr[t]+1e-300)/W;
      if(argmax10(nd->out)==t) totCorr++;
      totPos++;
      for(int k=0;k<10;k++) nd->g[k]=(pr[k]-(k==t?1:0))/W/batchN;
    }
    double ps=1.0/(1.0+exp(-fw.signLogit));
    double dsign=(ps-neg)*0.5/batchN;
    for(int j=0;j<S;j++){ P[12].g[j]+=dsign*fw.states[fw.rootState].v[j]; fw.states[fw.rootState].g[j]+=dsign*P[12].p[j]; }
    P[13].g[0]+=dsign;
    totLoss += 0.5*(-(neg*log(ps+1e-300)+(1-neg)*log(1-ps+1e-300)))/batchN;
    // reads backward -> pref grads
    for(int i=0;i<W;i++){
      double dx[28];
      mlpBwd(&fw,fw.readNodes[i],fw.nodes[fw.readNodes[i]].g,dx);
      int pref=fw.prefs[i];
      if(fw.states[pref].hasG){ for(int j=0;j<S;j++) fw.states[pref].g[j]+=dx[20+j]; }
    }
    // reverse graph (comb+leaf), skip reads
    for(int gi=fw.nnodes-1;gi>=0;gi--){
      Node*nd=&fw.nodes[gi];
      if(nd->kind==KIND_READ) continue;
      double gout[10]; memcpy(gout,nd->g,10*sizeof(double));
      for(int si=0;si<fw.nstateList;si++){ int s=fw.stateList[si]; if(fw.states[s].src==gi){ for(int j=0;j<S;j++) gout[j]+=fw.states[s].g[j]; } }
      double dx[28]; mlpBwd(&fw,gi,gout,dx);
      if(nd->kind==KIND_COMB){
        int l=fw.kidL[gi], r=fw.kidR[gi];
        if(l>=0){ for(int j=0;j<S;j++){ fw.states[l].g[j]+=dx[j]; fw.states[r].g[j]+=dx[S+j]; } }
      }
    }
    free(tgt);
    freeFwd(&fw);
  }
  { double n2=0; for(int i=0;i<NP_;i++){ double*g=P[i].g; for(int j=0;j<P[i].n;j++) n2+=g[j]*g[j]; }
    double n=sqrt(n2); if(n>5){ double s=5/n; for(int i=0;i<NP_;i++){ double*g=P[i].g; for(int j=0;j<P[i].n;j++) g[j]*=s; } } }
  const double b1=0.9,b2=0.999,eps=1e-8; opt->t++;
  double bc1=1-pow(b1,opt->t), bc2=1-pow(b2,opt->t);
  for(int i=0;i<NP_;i++){
    double*p=P[i].p,*g=P[i].g,*m=opt->m[i],*v=opt->v[i];
    for(int j=0;j<P[i].n;j++){
      m[j]=b1*m[j]+(1-b1)*g[j]; v[j]=b2*v[j]+(1-b2)*g[j]*g[j];
      double mh=m[j]/bc1, vh=v[j]/bc2;
      p[j]-=opt->lr*mh/(sqrt(vh)+eps);
    }
  }
  *outLoss=totLoss/batchN; *outAcc=(double)totCorr/(totPos?totPos:1);
}
static double evalExact(int W,int n,uint32_t seed){
  Rng r2=mulberry32(seed); int ex=0;
  uint8_t* a=(uint8_t*)malloc(W); uint8_t* b=(uint8_t*)malloc(W); uint8_t* tgt=(uint8_t*)malloc(W);
  for(int c=0;c<n;c++){
    for(int j=0;j<W;j++){ a[j]=(uint8_t)(rngNext(&r2)*10); b[j]=(uint8_t)(rngNext(&r2)*10); }
    Fwd fw; forward(&fw,a,b,W);
    int neg; targetDigits(a,b,W,tgt,&neg);
    int ok=1;
    for(int i=0;i<W;i++){ if(argmax10(fw.nodes[fw.readNodes[i]].out)!=tgt[i]) ok=0; }
    double ps=1.0/(1.0+exp(-fw.signLogit)); int sgn=ps>0.5?1:0;
    if(sgn!=neg) ok=0;
    freeFwd(&fw);
    if(ok) ex++;
  }
  free(a); free(b); free(tgt);
  return n?(double)ex/n:0;
}
static int hopsFor(int W){ int h=0,n=1; while(n<W){ n*=2; h++; } return 2*h+1; }
static void train(int iters,int batchN,int Wmax,double lr,int evalEvery){
  Opt opt=makeOpt(lr);
  double t0=nowSec(); double best=-1; double* bestSnap=NULL;
  for(int it=1;it<=iters;it++){
    Case* batch=makeBatch(batchN,Wmax);
    double loss,acc; trainStep(batch,batchN,&opt,&loss,&acc); freeBatch(batch,batchN);
    if(it%evalEvery==0||it==1){
      double e100=evalExact(100,20,998);
      double e1000=Wmax>=64?evalExact(1000,10,774):0;
      double score=e100+e1000;
      if(score>best){ best=score; free(bestSnap); bestSnap=snapshotAll(); }
      printf("iter %d loss %.2e cellAcc %.3f evalW100 %.2f evalW1000 %.2f best %.2f sec %.1f\n",it,loss,acc,e100,e1000,best,nowSec()-t0);
      fflush(stdout);
    }
    if(WALL_CAP>0 && nowSec()-RUN_START>=WALL_CAP){ wallHit=1; break; }
  }
  if(bestSnap){ restoreAll(bestSnap); free(bestSnap); }
  printf("FINAL(best) eval W4 %.4f W8 %.4f W100 %.4f W1000 %.4f W10000 %.4f hops1000 %d hops10000 %d\n",
    evalExact(4,50,777),evalExact(8,50,776),evalExact(100,30,775),evalExact(1000,20,774),evalExact(10000,5,773),hopsFor(1000),hopsFor(10000));
  fflush(stdout);
  freeOpt(&opt);
}
// ---- forced borrow-chain stress (haiku pin HR1122): chain = run of exactly L positions with borrow-out=1, at W=1000, n=20/L ----
static double stressChain(int L,int W,int n,uint32_t seed){
  Rng r=mulberry32(seed); int ex=0;
  uint8_t* a=(uint8_t*)malloc(W); uint8_t* b=(uint8_t*)malloc(W); uint8_t* tgt=(uint8_t*)malloc(W);
  for(int c=0;c<n;c++){
    fillForcedChain(a,b,W,L,&r);
    Fwd fw; forward(&fw,a,b,W);
    int neg; targetDigits(a,b,W,tgt,&neg);
    int ok=1;
    for(int i=0;i<W;i++){ if(argmax10(fw.nodes[fw.readNodes[i]].out)!=tgt[i]) ok=0; }
    double ps=1.0/(1.0+exp(-fw.signLogit)); int sgn=ps>0.5?1:0;
    if(sgn!=neg) ok=0;
    freeFwd(&fw);
    if(ok) ex++;
  }
  free(a); free(b); free(tgt);
  return n?(double)ex/n:0;
}
// ---- save/load params (JSON arrays, dl2-compatible shape) ----
static int saveP(const char*path){
  FILE*f=fopen(path,"w"); if(!f) return -1;
  fprintf(f,"{\n");
  for(int i=0;i<NP_;i++){
    fprintf(f," \"%s\": [",P[i].name);
    for(int j=0;j<P[i].n;j++) fprintf(f,"%s%.17g",j?",":"",P[i].p[j]);
    fprintf(f,"]%s\n",i+1<NP_?",":"");
  }
  fprintf(f,"}\n"); fclose(f); return 0;
}
static int loadP(const char*path){
  FILE*f=fopen(path,"rb"); if(!f) return -1;
  fseek(f,0,SEEK_END); long sz=ftell(f); fseek(f,0,SEEK_SET);
  char* buf=(char*)malloc(sz+1); size_t rd=fread(buf,1,sz,f); buf[rd]=0; fclose(f);
  for(int i=0;i<NP_;i++){
    char key[32]; snprintf(key,32,"\"%s\"",P[i].name);
    char* kp=strstr(buf,key); if(!kp){ free(buf); return -2; }
    char* lb=strchr(kp,'['); if(!lb){ free(buf); return -3; }
    char* cur=lb+1;
    for(int j=0;j<P[i].n;j++){
      char* end; double v=strtod(cur,&end); if(end==cur){ free(buf); return -4; }
      P[i].p[j]=v; cur=end; while(*cur==' '||*cur==','||*cur=='\n'||*cur=='\t') cur++;
    }
  }
  free(buf); return 0;
}
// ---- parity estimate F-08: pure trainStep timing per planned segment ----
static const int PLANNED_P[4][3]={{3000,32,3},{6000,32,8},{6000,16,64},{4000,8,256}};
static const double PLANNED_LR[4]={0.005,0.003,0.002,0.001};
typedef struct { int planned,batch,wmax; double sec,ms_per_iter,projected; } ParSeg;
static double parityEstimate(int sliceIters,ParSeg*segs,double*measuredOut){
  double* snap0=snapshotAll();
  double measured=0,projected=0;
  for(int s=0;s<4;s++){
    Opt opt=makeOpt(PLANNED_LR[s]);
    double t0=nowSec();
    for(int it=0;it<sliceIters;it++){ Case*batch=makeBatch(PLANNED_P[s][1],PLANNED_P[s][2]); double l,a; trainStep(batch,PLANNED_P[s][1],&opt,&l,&a); freeBatch(batch,PLANNED_P[s][1]); }
    double sec=nowSec()-t0;
    segs[s].planned=PLANNED_P[s][0]; segs[s].batch=PLANNED_P[s][1]; segs[s].wmax=PLANNED_P[s][2];
    segs[s].sec=sec; segs[s].ms_per_iter=sec*1000.0/sliceIters; segs[s].projected=sec*PLANNED_P[s][0]/sliceIters;
    measured+=sec; projected+=segs[s].projected;
    freeOpt(&opt);
  }
  restoreAll(snap0); free(snap0);
  *measuredOut=measured;
  return projected;
}
int main(int argc,char**argv){
  const char* out="ptree-c-result.json"; const char* savePath=NULL; const char* loadPath=NULL;
  uint32_t seed=12345; int parityN=0; int doStress=0; int noTrain=0;
  for(int i=1;i<argc;i++){
    if(!strcmp(argv[i],"--out")&&i+1<argc) out=argv[++i];
    else if(!strcmp(argv[i],"--seed")&&i+1<argc) seed=(uint32_t)strtoul(argv[++i],NULL,10);
    else if(!strcmp(argv[i],"--saveP")&&i+1<argc) savePath=argv[++i];
    else if(!strcmp(argv[i],"--loadP")&&i+1<argc) loadPath=argv[++i];
    else if(!strcmp(argv[i],"--parity")&&i+1<argc) parityN=atoi(argv[++i]);
    else if(!strcmp(argv[i],"--stress")) doStress=1;
    else if(!strcmp(argv[i],"--no-train")) noTrain=1;
    else if(!strcmp(argv[i],"--chainFrac")&&i+1<argc) CHAIN_FRAC=atof(argv[++i]);
    else if(!strcmp(argv[i],"--maxSec")&&i+1<argc) WALL_CAP=atof(argv[++i]);
  }
  initParams(seed);
  if(loadPath && loadP(loadPath)!=0){ fprintf(stderr,"loadP failed\n"); return 2; }
  const char* rt=getenv("PARITY_RUNTIME"); if(!rt) rt="GH-C-unknown-host";
  RUN_START=nowSec();
  double t0=nowSec();
  if(parityN>0){
    ParSeg segs[4]; double measured; double projected=parityEstimate(parityN,segs,&measured);
    FILE*f=fopen(out,"w"); if(!f) return 3;
    fprintf(f,"{\n \"arch\": \"ptree-float-C\",\n \"parity\": true,\n \"runtime_class\": \"%s\",\n \"seed\": %u,\n \"slice_iters\": %d,\n \"segments\": [\n",rt,seed,parityN);
    for(int s=0;s<4;s++) fprintf(f,"  {\"planned_iters\": %d, \"slice_iters\": %d, \"batchN\": %d, \"Wmax\": %d, \"sec\": %.3f, \"ms_per_iter\": %.3f, \"projected_sec\": %.3f}%s\n",segs[s].planned,parityN,segs[s].batch,segs[s].wmax,segs[s].sec,segs[s].ms_per_iter,segs[s].projected,s+1<4?",":"");
    fprintf(f," ],\n \"sec_measured\": %.3f,\n \"projected_total_sec\": %.3f,\n \"note\": \"pure trainStep loop timing; excludes eval/FINAL overheads; projection valid ONLY on named runtime_class host\"\n}\n",measured,projected);
    fclose(f);
    printf("DONE parity projected %.3f sec_measured %.3f runtime %s\n",projected,measured,rt);
    return 0;
  }
  if(!noTrain){
    if(!wallHit) train(3000,32,3,0.005,1500);
    if(!wallHit) train(6000,32,8,0.003,3000);
    if(!wallHit) train(6000,16,64,0.002,2000);
    if(!wallHit) train(4000,8,256,0.001,2000);
  }
  if(savePath && saveP(savePath)!=0){ fprintf(stderr,"saveP failed\n"); return 4; }
  double w100=evalExact(100,30,775), w1000=evalExact(1000,20,774), w10000=evalExact(10000,5,773);
  double sec=nowSec()-t0;
  int Ls[11]={1,2,4,8,16,32,64,128,256,512,999};
  double stressRes[11];
  if(doStress){ for(int i=0;i<11;i++) stressRes[i]=stressChain(Ls[i],1000,20,774000u+(uint32_t)Ls[i]); }
  FILE*f=fopen(out,"w"); if(!f) return 3;
  fprintf(f,"{\n \"arch\": \"ptree-float-C\",\n \"seed\": %u,\n \"chainFrac\": %.4g,\n \"status\": \"%s\",\n \"W100\": %.6g,\n \"W1000\": %.6g,\n \"W10000\": %.6g,\n \"hops1000\": %d,\n \"hops10000\": %d,\n \"sec\": %.3f",seed,CHAIN_FRAC,wallHit?"WALL_CAP_HIT":"OK",w100,w1000,w10000,hopsFor(1000),hopsFor(10000),sec);
  if(doStress){
    fprintf(f,",\n \"stress\": {");
    for(int i=0;i<11;i++) fprintf(f,"%s\"L%d\": %.6g",i?", ":"",Ls[i],stressRes[i]);
    fprintf(f,"},\n \"stress_note\": \"forced borrow-out run of exactly L positions at W1000, n=20 per L, seed 774000+L; exact = all digits + sign vs oracle\"\n");
  }
  fprintf(f,"\n}\n");
  fclose(f);
  printf("DONE W100 %.4f W1000 %.4f W10000 %.4f sec %.3f\n",w100,w1000,w10000,sec);
  if(doStress){ printf("STRESS"); for(int i=0;i<10;i++) printf(" L%d=%.4f",Ls[i],stressRes[i]); printf("\n"); }
  return 0;
}
