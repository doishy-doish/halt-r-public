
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
// ---- HR1142: linear leaf snap + finite-algebra alignment + EXHAUSTIVE_W_INF closure ----
// Semantic algebra: G=0 (borrow-out), P=1 (identity), K=2 (kill/absent).
// C_TABLE[u][v] = f(u,v): f(x,G)=G, f(x,K)=K, f(x,P)=x (Krohn-Rhodes / Kogge-Stone).
static const int C_TABLE[3][3] = {{0,0,2},{0,1,2},{0,2,2}};
static double CEN[3][S];
static int clsOf(int a,int b){ return b>a?0:(b==a?1:2); }
static int argmaxS(const double*o){ int am=0; for(int k=1;k<S;k++) if(o[k]>o[am]) am=k; return am; }

static void mlpEval(int kind,const double*x,int xlen,double*out){
  const double*W1,*b1,*W2,*b2; int odin;
  if(kind==KIND_LEAF){ W1=P[0].p; b1=P[1].p; W2=P[2].p; b2=P[3].p; odin=S; }
  else if(kind==KIND_COMB){ W1=P[4].p; b1=P[5].p; W2=P[6].p; b2=P[7].p; odin=S; }
  else { W1=P[8].p; b1=P[9].p; W2=P[10].p; b2=P[11].p; odin=10; }
  double h[HH]; lin(W1,b1,x,h,0,HH,xlen);
  for(int i=0;i<HH;i++) h[i]=tanh(h[i]);
  lin(W2,b2,h,out,0,odin,HH);
}
static void leafOut(int a,int b,double out[S]){
  double x[DIN]; memset(x,0,sizeof(x)); x[a]=1; x[10+b]=1;
  mlpEval(KIND_LEAF,x,DIN,out);
}
static void combOut(const double u[S],const double v[S],double out[S]){
  double x[2*S]; memcpy(x,u,S*sizeof(double)); memcpy(x+S,v,S*sizeof(double));
  mlpEval(KIND_COMB,x,2*S,out);
}
static void readOut(int a,int b,const double p[S],double out[10]){
  double x[RIN]; memset(x,0,sizeof(x)); x[a]=1; x[10+b]=1; memcpy(x+20,p,S*sizeof(double));
  mlpEval(KIND_READ,x,RIN,out);
}
static double signLogitOf(const double root[S]){
  double s=P[13].p[0]; for(int j=0;j<S;j++) s+=P[12].p[j]*root[j]; return s;
}
// Linear 3-class hyperplanes on 100 4D leaf vectors (deterministic full-batch softmax, 3000 iters lr 0.1).
static void linearLeafProbe(double LW[3][S],double LB[3]){
  double X[100][S]; int Y[100];
  memset(LW,0,3*S*sizeof(double)); memset(LB,0,3*sizeof(double));
  for(int a=0;a<10;a++) for(int b=0;b<10;b++){
    int k=a*10+b; leafOut(a,b,X[k]); Y[k]=clsOf(a,b);
  }
  for(int it=0;it<3000;it++){
    double gW[3][S],gb[3]; memset(gW,0,sizeof(gW)); memset(gb,0,sizeof(gb));
    for(int k=0;k<100;k++){
      double sc[3],mx=-1e30;
      for(int c=0;c<3;c++){ double v=LB[c]; for(int j=0;j<S;j++) v+=LW[c][j]*X[k][j]; sc[c]=v; if(v>mx) mx=v; }
      double ex[3],z=0;
      for(int c=0;c<3;c++){ ex[c]=exp(sc[c]-mx); z+=ex[c]; }
      for(int c=0;c<3;c++){ double d=ex[c]/z-(Y[k]==c?1:0); gb[c]+=d; for(int j=0;j<S;j++) gW[c][j]+=d*X[k][j]; }
    }
    for(int c=0;c<3;c++){ LB[c]-=0.1*gb[c]/100; for(int j=0;j<S;j++) LW[c][j]-=0.1*gW[c][j]/100; }
  }
}
// Fold linear hyperplanes into leaf output layer so argmax4(leafOut) = exact semantic class.
static void foldLinearLeaf(void){
  double LW[3][S],LB[3]; linearLeafProbe(LW,LB);
  double oldW[S*HH],oldB[S];
  memcpy(oldW,P[2].p,sizeof(oldW)); memcpy(oldB,P[3].p,sizeof(oldB));
  for(int c=0;c<3;c++){
    for(int j=0;j<HH;j++){ double s=0; for(int m=0;m<S;m++) s+=LW[c][m]*oldW[m*HH+j]; P[2].p[c*HH+j]=s; }
    double s=LB[c]; for(int m=0;m<S;m++) s+=LW[c][m]*oldB[m]; P[3].p[c]=s;
  }
  for(int j=0;j<HH;j++) P[2].p[3*HH+j]=0;
  P[3].p[3]=-1.0; // 4th leaf coordinate inert so argmaxS picks G/P/K
  for(int j=0;j<HH;j++) P[6].p[3*HH+j]=0;
  P[7].p[3]=-1.0; // 4th combine coordinate inert
}
static void initReadoutSnap(uint32_t seed){
  GRNG=mulberry32(seed);
  for(int j=0;j<P[8].n;j++) P[8].p[j]=(rngNext(&GRNG)*2-1)*0.02;
  for(int j=0;j<P[9].n;j++) P[9].p[j]=0;
  for(int j=0;j<P[10].n;j++) P[10].p[j]=(rngNext(&GRNG)*2-1)*0.1;
  for(int j=0;j<P[11].n;j++) P[11].p[j]=0;
}
static void computeCentroids(void){
  double sum[3][S]; memset(sum,0,sizeof(sum)); int cnt[3]={0,0,0};
  for(int a=0;a<10;a++) for(int b=0;b<10;b++){
    double v[S]; leafOut(a,b,v); int g=clsOf(a,b); cnt[g]++;
    for(int j=0;j<S;j++) sum[g][j]+=v[j];
  }
  for(int g=0;g<3;g++) for(int j=0;j<S;j++) CEN[g][j]=sum[g][j]/cnt[g];
}
// Manual gradient accumulation for one MLP (kind=COMB or READ).
static void mlpAccumGrad(int kind,const double*x,int xlen,const double*dout){
  double*gW1,*gb1,*gW2,*gb2; int odin;
  if(kind==KIND_COMB){ gW1=P[4].g; gb1=P[5].g; gW2=P[6].g; gb2=P[7].g; odin=S; }
  else { gW1=P[8].g; gb1=P[9].g; gW2=P[10].g; gb2=P[11].g; odin=10; }
  const double*W1,*W2,*b1,*b2;
  if(kind==KIND_COMB){ W1=P[4].p; b1=P[5].p; W2=P[6].p; b2=P[7].p; }
  else { W1=P[8].p; b1=P[9].p; W2=P[10].p; b2=P[11].p; }
  double h[HH]; lin(W1,b1,x,h,0,HH,xlen); for(int i=0;i<HH;i++) h[i]=tanh(h[i]);
  double dh[HH]; linBwd(gW2,gb2,W2,h,dout,odin,HH,dh);
  double dhp[HH]; for(int i=0;i<HH;i++) dhp[i]=dh[i]*(1-h[i]*h[i]);
  double dx[28]; linBwd(gW1,gb1,W1,x,dhp,HH,xlen,dx);
}
static void softmaxGrad(const double*o,int K,int t,double*g){
  double mx=-1e30; for(int k=0;k<K;k++) if(o[k]>mx) mx=o[k];
  double ex[10],z=0; for(int k=0;k<K;k++){ ex[k]=exp(o[k]-mx); z+=ex[k]; }
  for(int k=0;k<K;k++) g[k]=ex[k]/z-(k==t?1:0);
}
typedef struct { double*m[14]; double*v[14]; int t; } SnapOpt;
static SnapOpt makeSnapOpt(void){ SnapOpt o; o.t=0; for(int i=0;i<NP_;i++){ o.m[i]=allocD(P[i].n); o.v[i]=allocD(P[i].n); } return o; }
static void freeSnapOpt(SnapOpt*o){ for(int i=0;i<NP_;i++){ free(o->m[i]); free(o->v[i]); } }
static void snapOptStep(SnapOpt*o,double lr){
  const double b1=0.9,b2=0.999,eps=1e-8; o->t++;
  double bc1=1-pow(b1,o->t),bc2=1-pow(b2,o->t);
  for(int i=0;i<NP_;i++){
    double*p=P[i].p,*g=P[i].g,*m=o->m[i],*v=o->v[i];
    for(int j=0;j<P[i].n;j++){
      m[j]=b1*m[j]+(1-b1)*g[j]; v[j]=b2*v[j]+(1-b2)*g[j]*g[j];
      p[j]-=lr*(m[j]/bc1)/(sqrt(v[j]/bc2)+eps);
    }
  }
}
// One pass over the finite cases: 9 combine + 300 readout + 3 sign.
static void snapTrainStep(SnapOpt*o,double lr){
  for(int i=0;i<NP_;i++) memset(P[i].g,0,P[i].n*sizeof(double));
  for(int u=0;u<3;u++) for(int v=0;v<3;v++){
    double x[2*S],o[S],g[S];
    memcpy(x,CEN[u],S*sizeof(double)); memcpy(x+S,CEN[v],S*sizeof(double));
    mlpEval(KIND_COMB,x,2*S,o); softmaxGrad(o,3,C_TABLE[u][v],g); g[3]=0;
    mlpAccumGrad(KIND_COMB,x,2*S,g);
  }
  for(int a=0;a<10;a++) for(int b=0;b<10;b++) for(int s=0;s<3;s++){
    double x[RIN],o[10],g[10]; memset(x,0,sizeof(x)); x[a]=1; x[10+b]=1; memcpy(x+20,CEN[s],S*sizeof(double));
    mlpEval(KIND_READ,x,RIN,o);
    int borrow=(s==0)?1:0; int d=a-b-borrow; if(d<0) d+=10;
    softmaxGrad(o,10,d,g);
    mlpAccumGrad(KIND_READ,x,RIN,g);
  }
  for(int s=0;s<3;s++){
    double ps=1.0/(1.0+exp(-signLogitOf(CEN[s]))); double d=(ps-(s==0?1.0:0.0));
    for(int j=0;j<S;j++) P[12].g[j]+=d*CEN[s][j];
    P[13].g[0]+=d;
  }
  snapOptStep(o,lr);
}
static void snapTrain(int iters,double lr){
  SnapOpt o=makeSnapOpt();
  for(int it=1;it<=iters;it++){ snapTrainStep(&o,lr); if(WALL_CAP>0 && nowSec()-RUN_START>=WALL_CAP){ wallHit=1; break; } }
  freeSnapOpt(&o);
}
static double snapParityEstimate(int sliceIters,double*measuredOut){
  double* snap0=snapshotAll();
  SnapOpt o=makeSnapOpt(); double t0=nowSec();
  for(int it=0;it<sliceIters;it++) snapTrainStep(&o,0.03);
  double sec=nowSec()-t0; freeSnapOpt(&o);
  restoreAll(snap0); free(snap0);
  *measuredOut=sec;
  return sec*(double)2000/sliceIters;
}
typedef struct { int leafOk,combOk,assocOk,identOk,readOk,signOk; } Closure;
static Closure verifyClosure(void){
  Closure c; memset(&c,0,sizeof(c));
  for(int a=0;a<10;a++) for(int b=0;b<10;b++){ double v[S]; leafOut(a,b,v); if(argmaxS(v)==clsOf(a,b)) c.leafOk++; }
  for(int u=0;u<3;u++) for(int v=0;v<3;v++){ double o[S]; combOut(CEN[u],CEN[v],o); if(argmaxS(o)==C_TABLE[u][v]) c.combOk++; }
  for(int u=0;u<3;u++) for(int v=0;v<3;v++) for(int w=0;w<3;w++)
    if(C_TABLE[C_TABLE[u][v]][w]==C_TABLE[u][C_TABLE[v][w]]) c.assocOk++;
  for(int u=0;u<3;u++) if(C_TABLE[u][1]==u && C_TABLE[1][u]==u) c.identOk++;
  for(int a=0;a<10;a++) for(int b=0;b<10;b++) for(int s=0;s<3;s++){
    double o[10]; readOut(a,b,CEN[s],o);
    int borrow=(s==0)?1:0; int d=a-b-borrow; if(d<0) d+=10;
    if(argmax10(o)==d) c.readOk++;
  }
  for(int s=0;s<3;s++) if((signLogitOf(CEN[s])>0?1:0)==(s==0?1:0)) c.signOk++;
  return c;
}
// Snapped arbitrary-width forward: argmaxS leaf/comb, CEN state embedding, argmax10 read, sign from root.
static void snapCaseEval(const uint8_t*a,const uint8_t*b,int W,int*digitWrong,int*signOk,int*firstWrong,int*predsOut){
  int NP=1; while(NP<W) NP*=2;
  int** levels=(int**)malloc(32*sizeof(int*)); int nl=0;
  levels[0]=(int*)malloc(NP*sizeof(int));
  for(int i=0;i<NP;i++){ if(i<W){ double v[S]; leafOut(a[i],b[i],v); levels[0][i]=argmaxS(v); } else levels[0][i]=1; }
  nl=1; int curN=NP;
  while(curN>1){ int nxtN=curN/2; int*nxt=(int*)malloc(nxtN*sizeof(int));
    for(int i=0;i<nxtN;i++){ double o[S]; combOut(CEN[levels[nl-1][2*i]],CEN[levels[nl-1][2*i+1]],o); nxt[i]=argmaxS(o); }
    levels[nl++]=nxt; curN=nxtN;
  }
  int root=levels[nl-1][0];
  int* prefs=(int*)malloc(W*sizeof(int));
  for(int i=0;i<W;i++){
    if(i==0){ prefs[i]=1; continue; }
    int acc=-1,pos=0;
    while(pos<i){ int lvl=0; while(pos+(1<<(lvl+1))<=i && pos%((1<<(lvl+1)))==0) lvl++;
      int seg=levels[lvl][pos>>lvl];
      if(acc<0) acc=seg; else { double o[S]; combOut(CEN[acc],CEN[seg],o); acc=argmaxS(o); }
      pos+=1<<lvl;
    }
    prefs[i]=acc;
  }
  uint8_t* tgt=(uint8_t*)malloc(W); int neg; targetDigits(a,b,W,tgt,&neg);
  int dw=0,fw=-1;
  for(int i=0;i<W;i++){
    double o[10]; readOut(a[i],b[i],CEN[prefs[i]],o); int p=argmax10(o);
    if(predsOut) predsOut[i]=p;
    if(p!=tgt[i]){ dw++; if(fw<0) fw=i; }
  }
  *digitWrong=dw; *firstWrong=fw; *signOk=((signLogitOf(CEN[root])>0?1:0)==neg);
  free(tgt); free(prefs); for(int k=0;k<nl;k++) free(levels[k]); free(levels);
}
static double snapEvalExact(int W,int n,uint32_t seed,int emitPreds,FILE*pf){
  Rng r2=mulberry32(seed); int ex=0;
  uint8_t* a=(uint8_t*)malloc(W); uint8_t* b=(uint8_t*)malloc(W); int* pr=(int*)malloc(W*sizeof(int));
  for(int c=0;c<n;c++){
    for(int j=0;j<W;j++){ a[j]=(uint8_t)(rngNext(&r2)*10); b[j]=(uint8_t)(rngNext(&r2)*10); }
    int dw,sok,fw; snapCaseEval(a,b,W,&dw,&sok,&fw,emitPreds?pr:NULL);
    if(dw==0&&sok) ex++;
    if(emitPreds&&pf){ fprintf(pf,"["); for(int j=0;j<W;j++) fprintf(pf,"%s%d",j?",":"",pr[j]); fprintf(pf,"]%s",c+1<n?",":""); }
  }
  free(a); free(b); free(pr);
  return n?(double)ex/n:0;
}
static double snapStressChain(int L,int W,int n,uint32_t seed){
  Rng r=mulberry32(seed); int ex=0;
  uint8_t* a=(uint8_t*)malloc(W); uint8_t* b=(uint8_t*)malloc(W);
  for(int c=0;c<n;c++){ fillForcedChain(a,b,W,L,&r); int dw,sok,fw; snapCaseEval(a,b,W,&dw,&sok,&fw,NULL); if(dw==0&&sok) ex++; }
  free(a); free(b); return n?(double)ex/n:0;
}
int main(int argc,char**argv){
  const char* out="ptree-snap-c-result.json"; const char* savePath=NULL; const char* loadPath=NULL; const char* predsPath=NULL;
  uint32_t seed=12345; int parityN=0; int snapLinear=0; int doStress=0; int iters=2000; double lr=0.03;
  for(int i=1;i<argc;i++){
    if(!strcmp(argv[i],"--out")&&i+1<argc) out=argv[++i];
    else if(!strcmp(argv[i],"--saveP")&&i+1<argc) savePath=argv[++i];
    else if(!strcmp(argv[i],"--loadP")&&i+1<argc) loadPath=argv[++i];
    else if(!strcmp(argv[i],"--preds")&&i+1<argc) predsPath=argv[++i];
    else if(!strcmp(argv[i],"--parity")&&i+1<argc) parityN=atoi(argv[++i]);
    else if(!strcmp(argv[i],"--snapLinear")) snapLinear=1;
    else if(!strcmp(argv[i],"--stress")) doStress=1;
    else if(!strcmp(argv[i],"--iters")&&i+1<argc) iters=atoi(argv[++i]);
    else if(!strcmp(argv[i],"--lr")&&i+1<argc) lr=atof(argv[++i]);
    else if(!strcmp(argv[i],"--seed")&&i+1<argc) seed=(uint32_t)strtoul(argv[++i],NULL,10);
    else if(!strcmp(argv[i],"--maxSec")&&i+1<argc) WALL_CAP=atof(argv[++i]);
  }
  initParams(seed);
  if(loadPath && loadP(loadPath)!=0){ fprintf(stderr,"loadP failed\n"); return 2; }
  const char* rt=getenv("PARITY_RUNTIME"); if(!rt) rt="GH-C-unknown-host";
  RUN_START=nowSec(); double t0=nowSec();
  if(parityN>0){
    double measured; double projected=snapParityEstimate(parityN,&measured);
    FILE*f=fopen(out,"w"); if(!f) return 3;
    fprintf(f,"{\"arch\": \"ptree-snap-C\", \"parity\": true, \"runtime_class\": \"%s\", \"slice_iters\": %d, \"planned_iters\": %d, \"sec_measured\": %.3f, \"projected_total_sec\": %.3f, \"note\": \"pure snapTrainStep loop timing; finite cases 9+300+3\"}\n",rt,parityN,iters,measured,projected);
    fclose(f); printf("DONE parity projected %.3f sec_measured %.3f runtime %s\n",projected,measured,rt); return 0;
  }
  if(snapLinear){ foldLinearLeaf(); initReadoutSnap(seed); computeCentroids(); snapTrain(iters,lr); }
  Closure c=verifyClosure();
  if(savePath && saveP(savePath)!=0){ fprintf(stderr,"saveP failed\n"); return 4; }
  FILE*pf=predsPath?fopen(predsPath,"w"):NULL;
  if(pf) fprintf(pf,"{\"arch\":\"ptree-snap-C\", \"W100\":[");
  double w100=snapEvalExact(100,30,775,pf!=NULL,pf);
  if(pf) fprintf(pf,"], \"W1000\":[");
  double w1000=snapEvalExact(1000,20,774,pf!=NULL,pf);
  if(pf) fprintf(pf,"], \"W10000\":[");
  double w10000=snapEvalExact(10000,5,773,pf!=NULL,pf);
  if(pf){ fprintf(pf,"]}\n"); fclose(pf); }
  int Ls[11]={1,2,4,8,16,32,64,128,256,512,999}; double sr[11];
  if(doStress){ for(int i=0;i<11;i++) sr[i]=snapStressChain(Ls[i],1000,20,774000u+(uint32_t)Ls[i]); }
  double sec=nowSec()-t0; int pass=(c.leafOk==100&&c.combOk==9&&c.assocOk==27&&c.identOk==3&&c.readOk==300&&c.signOk==3);
  FILE*f=fopen(out,"w"); if(!f) return 3;
  fprintf(f,"{\"arch\": \"ptree-snap-C\", \"loadP\": \"%s\", \"snapLinear\": %d, \"iters\": %d, \"lr\": %.4g, \"status\": \"%s\", \"sec\": %.3f,\n"
    " \"closure\": {\"leaf\": \"%d/100\", \"combine\": \"%d/9\", \"associativity\": \"%d/27\", \"identity_P\": \"%d/3\", \"readout_conflict\": \"%d/300\", \"sign_head\": \"%d/3\"},\n"
    " \"EXHAUSTIVE_W_INF\": \"%s\", \"hops1000\": %d, \"hops10000\": %d, \"W100\": %.4f, \"W1000\": %.4f, \"W10000\": %.4f",
    loadPath?loadPath:"",snapLinear,iters,lr,wallHit?"WALL_CAP_HIT":"OK",sec,
    c.leafOk,c.combOk,c.assocOk,c.identOk,300-c.readOk,c.signOk,pass?"PASS":"FAIL",hopsFor(1000),hopsFor(10000),w100,w1000,w10000);
  if(doStress){ fprintf(f,",\n \"stress\": {"); for(int i=0;i<11;i++) fprintf(f,"%s\"L%d\": %.4f",i?", ":"",Ls[i],sr[i]); fprintf(f,"}"); }
  fprintf(f,"}\n"); fclose(f);
  printf("DONE closure leaf %d/100 comb %d/9 assoc %d/27 ident %d/3 readout %d/300 sign %d/3 W100 %.4f W1000 %.4f W10000 %.4f sec %.3f\n",c.leafOk,c.combOk,c.assocOk,c.identOk,c.readOk,c.signOk,w100,w1000,w10000,sec);
  if(doStress){ printf("STRESS"); for(int i=0;i<11;i++) printf(" L%d=%.4f",Ls[i],sr[i]); printf("\n"); }
  return 0;
}
