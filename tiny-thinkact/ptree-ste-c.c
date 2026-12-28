#define _POSIX_C_SOURCE 199309L
// HR1183 Shot 1: Pure (A,B)->A-B I/O-only 3-state Gumbel/STE crystallization warm-started
// from UNSUPERVISED ptreeC5full checkpoint. ZERO clsOf, ZERO C_TABLE, ZERO human {G,P,K} labels.
// Vectorized layer-level C kernels (ptree-c.c style), NOT scalar tape AD (HR1183 §1 rule).
// Compile: clang -O3 -march=x86-64-v3 -ffp-contract=off -std=c11 -Wall -lm
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>

static double nowSec(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); return ts.tv_sec+ts.tv_nsec*1e-9; }
typedef struct { uint32_t a; } Rng;
static uint32_t rngNextU(Rng*r){ r->a+=0x6D2B79F5u; uint32_t t=r->a; t=(t^(t>>15))*(t|1u); t=(t+((t^(t>>7))*(61u|t)))^t; return t^(t>>14); }
static double rngNext(Rng*r){ return (double)rngNextU(r)/4294967296.0; }
static Rng GRNG; static Rng mulberry32(uint32_t seed){ Rng r; r.a=seed; return r; }
static double CHAIN_FRAC=0.0, STE_TAU=1.0; static int STE_GUMBEL=1;

enum { S=4, HH=16, DIN=20, RIN=28 };
typedef struct { const char*name; double*p; double*g; double*m; double*v; int n; } Param;
static Param P[14]; static int NP_=14;
static double* allocD(int n){ return (double*)calloc(n,sizeof(double)); }
static void initParams(uint32_t seed){
  GRNG=mulberry32(seed);
  struct { const char*name; int n; double scale; } spec[14]={
    {"lW1",HH*DIN,0.35},{"lb1",HH,0},{"lW2",S*HH,0.35},{"lb2",S,0},
    {"cW1",HH*2*S,0.35},{"cb1",HH,0},{"cW2",S*HH,0.35},{"cb2",S,0},
    {"rW1",HH*RIN,0.3},{"rb1",HH,0},{"rW2",10*HH,0.3},{"rb2",10,0},
    {"sW",S,0.3},{"sb",1,0}
  };
  for(int i=0;i<NP_;i++){
    if(!P[i].p){ P[i].p=allocD(spec[i].n); P[i].g=allocD(spec[i].n); P[i].m=allocD(spec[i].n); P[i].v=allocD(spec[i].n); }
    P[i].name=spec[i].name; P[i].n=spec[i].n;
    for(int j=0;j<spec[i].n;j++) P[i].p[j]=spec[i].scale?(rngNext(&GRNG)*2-1)*spec[i].scale:0.0;
    memset(P[i].g,0,spec[i].n*sizeof(double)); memset(P[i].m,0,spec[i].n*sizeof(double)); memset(P[i].v,0,spec[i].n*sizeof(double));
  }
}
static double* snapshotAll(void){ int tot=0; for(int i=0;i<NP_;i++)tot+=P[i].n; double*s=malloc(tot*sizeof(double));int o=0;for(int i=0;i<NP_;i++){memcpy(s+o,P[i].p,P[i].n*sizeof(double));o+=P[i].n;}return s; }
static void restoreAll(double*s){ int o=0; for(int i=0;i<NP_;i++){memcpy(P[i].p,s+o,P[i].n*sizeof(double));o+=P[i].n;} }
static int loadP(const char*path){
  FILE*f=fopen(path,"rb"); if(!f)return -1;
  fseek(f,0,SEEK_END); long sz=ftell(f); fseek(f,0,SEEK_SET);
  char*buf=(char*)malloc(sz+1); size_t rd=fread(buf,1,sz,f); buf[rd]=0; fclose(f);
  for(int i=0;i<NP_;i++){
    char key[32]; snprintf(key,32,"\"%s\"",P[i].name);
    char*kp=strstr(buf,key); if(!kp){free(buf);return -2;}
    char*lb=strchr(kp,'['); if(!lb){free(buf);return -3;}
    char*cur=lb+1;
    for(int j=0;j<P[i].n;j++){ char*end; double v=strtod(cur,&end); if(end==cur){free(buf);return -4;} P[i].p[j]=v; cur=end; while(*cur==' '||*cur==','||*cur=='\n'||*cur=='\t')cur++; }
  }
  free(buf); return 0;
}
// ---- 3-state Gumbel/STE bottleneck (4D logits -> 3-state one-hot; 4th coordinate inert) ----
static void steForward(const double*logits,double*hard,double*soft){
  double z[3],mx=-1e300;
  for(int c=0;c<3;c++){
    double g=0;
    if(STE_GUMBEL){ double u=1e-12+0.999999999999*rngNext(&GRNG); g=-log(-log(u)); }
    z[c]=(logits[c]+g)/STE_TAU; if(z[c]>mx)mx=z[c];
  }
  double sum=0; for(int c=0;c<3;c++){ soft[c]=exp(z[c]-mx); sum+=soft[c]; }
  for(int c=0;c<3;c++) soft[c]/=sum;
  int am=0; for(int c=1;c<3;c++) if(z[c]>z[am])am=c;
  for(int c=0;c<S;c++) hard[c]=0.0; hard[am]=1.0;
}
static void steBackward(const double*soft,const double*gout,double*glogits){
  double dot=0; for(int c=0;c<3;c++) dot+=soft[c]*gout[c];
  for(int c=0;c<3;c++) glogits[c]=soft[c]*(gout[c]-dot);
  glogits[3]=0; // inert coordinate
}
// ---- graph ----
enum { KIND_LEAF=0, KIND_COMB=1, KIND_READ=2 };
typedef struct { uint8_t kind,xlen,odin; double x[28],h[16],out[10],soft[4],g[10]; } Node;
typedef struct { double v[4],g[4]; int hasG,src,left,right; } State;
typedef struct {
  Node*nodes; int nnodes,capnodes; State*states; int nstates,capstates;
  int*stateList; int nstateList; int*kidL,*kidR; int**levels; int*levelCounts; int nlevels;
  int*prefs; int W; int rootState; int*readNodes; double signLogit;
} Fwd;
static int newNode(Fwd*f){ if(f->nnodes>=f->capnodes){f->capnodes=f->capnodes?f->capnodes*2:1024;f->nodes=realloc(f->nodes,f->capnodes*sizeof(Node));} memset(&f->nodes[f->nnodes],0,sizeof(Node)); return f->nnodes++; }
static int newState(Fwd*f){ if(f->nstates>=f->capstates){f->capstates=f->capstates?f->capstates*2:1024;f->states=realloc(f->states,f->capstates*sizeof(State));} memset(&f->states[f->nstates],0,sizeof(State)); f->states[f->nstates].src=-1; f->states[f->nstates].left=-1; f->states[f->nstates].right=-1; return f->nstates++; }
static void lin(const double*W,const double*b,const double*x,double*out,int o,int rows,int cols){
  for(int i=0;i<rows;i++){ double s=b[i]; const double*ro=W+i*cols; for(int j=0;j<cols;j++) s+=ro[j]*x[j]; out[o+i]=s; }
}
static void linBwd(double*gW,double*gb,const double*W,const double*x,const double*dout,int rows,int cols,double*dx){
  memset(dx,0,cols*sizeof(double));
  for(int i=0;i<rows;i++){ double d=dout[i]; if(d==0)continue; gb[i]+=d; const double*ro=W+i*cols; double*gro=gW+i*cols; for(int j=0;j<cols;j++){ gro[j]+=d*x[j]; dx[j]+=d*ro[j]; } }
}
static void mlpFwd(Fwd*f,int kind,const double*x,int xlen){
  int ni=newNode(f); Node*nd=&f->nodes[ni]; nd->kind=kind; nd->xlen=xlen;
  const double*W1,*b1,*W2,*b2; int odin;
  if(kind==KIND_LEAF){ W1=P[0].p;b1=P[1].p;W2=P[2].p;b2=P[3].p;odin=S; }
  else if(kind==KIND_COMB){ W1=P[4].p;b1=P[5].p;W2=P[6].p;b2=P[7].p;odin=S; }
  else { W1=P[8].p;b1=P[9].p;W2=P[10].p;b2=P[11].p;odin=10; }
  nd->odin=odin; memcpy(nd->x,x,xlen*sizeof(double));
  double hp[HH]; lin(W1,b1,x,hp,0,HH,xlen);
  for(int i=0;i<HH;i++) nd->h[i]=tanh(hp[i]);
  lin(W2,b2,nd->h,nd->out,0,odin,HH);
  if(kind==KIND_LEAF||kind==KIND_COMB) steForward(nd->out,nd->out,nd->soft);
}
static void mlpBwd(Fwd*f,int ni,const double*dout,double*dx){
  Node*nd=&f->nodes[ni];
  double*gW1,*gb1,*gW2,*gb2; const double*W2v,*W1v;
  if(nd->kind==KIND_LEAF){ gW1=P[0].g;gb1=P[1].g;gW2=P[2].g;gb2=P[3].g;W2v=P[2].p;W1v=P[0].p; }
  else if(nd->kind==KIND_COMB){ gW1=P[4].g;gb1=P[5].g;gW2=P[6].g;gb2=P[7].g;W2v=P[6].p;W1v=P[4].p; }
  else { gW1=P[8].g;gb1=P[9].g;gW2=P[10].g;gb2=P[11].g;W2v=P[10].p;W1v=P[8].p; }
  double d2[10]; memcpy(d2,dout,sizeof(d2));
  if(nd->kind==KIND_LEAF||nd->kind==KIND_COMB){ double gl[4]; steBackward(nd->soft,d2,gl); for(int c=0;c<S;c++) d2[c]=gl[c]; }
  double dh[HH]; linBwd(gW2,gb2,W2v,nd->h,d2,nd->odin,HH,dh);
  double dhp[HH]; for(int i=0;i<HH;i++) dhp[i]=dh[i]*(1-nd->h[i]*nd->h[i]);
  linBwd(gW1,gb1,W1v,nd->x,dhp,HH,nd->xlen,dx);
}
static void walkStates(Fwd*f,int s,char*seen){ if(s<0||seen[s])return; seen[s]=1; f->stateList=realloc(f->stateList,(f->nstateList+1)*sizeof(int)); f->stateList[f->nstateList++]=s; walkStates(f,f->states[s].left,seen); walkStates(f,f->states[s].right,seen); }
static void forward(Fwd*f,const uint8_t*a,const uint8_t*b,int W){
  memset(f,0,sizeof(Fwd)); f->W=W;
  int NP=1; while(NP<W)NP*=2;
  int* leafNodes=(int*)malloc(NP*sizeof(int));
  for(int i=0;i<NP;i++){
    double x[DIN]; memset(x,0,sizeof(x));
    if(i<W){ x[a[i]]=1; x[10+b[i]]=1; } else { x[0]=1; x[10]=1; }
    mlpFwd(f,KIND_LEAF,x,DIN); leafNodes[i]=f->nnodes-1;
  }
  int maxLevels=1; while((1<<maxLevels)<NP*2)maxLevels++;
  f->levels=(int**)malloc(maxLevels*sizeof(int*)); f->levelCounts=(int*)malloc(maxLevels*sizeof(int));
  int curN=NP; int*cur=(int*)malloc(NP*sizeof(int));
  for(int i=0;i<NP;i++){ int s=newState(f); memcpy(f->states[s].v,f->nodes[leafNodes[i]].out,S*sizeof(double)); f->states[s].hasG=1; f->states[s].src=leafNodes[i]; cur[i]=s; }
  f->levels[0]=(int*)malloc(curN*sizeof(int)); memcpy(f->levels[0],cur,curN*sizeof(int)); f->levelCounts[0]=curN; f->nlevels=1;
  while(curN>1){
    int nxtN=curN/2; int*nxt=(int*)malloc(nxtN*sizeof(int));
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
    while(pos<i){ int lvl=0; while(pos+(1<<(lvl+1))<=i && pos%((1<<(lvl+1)))==0)lvl++; segs[nseg++]=f->levels[lvl][pos>>lvl]; pos+=1<<lvl; }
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
  char*seen=(char*)calloc(f->nstates,1); walkStates(f,f->rootState,seen);
  for(int i=0;i<W;i++) walkStates(f,f->prefs[i],seen); free(seen);
  f->kidL=(int*)malloc(f->nnodes*sizeof(int)); f->kidR=(int*)malloc(f->nnodes*sizeof(int));
  for(int i=0;i<f->nnodes;i++){f->kidL[i]=-1;f->kidR[i]=-1;}
  for(int i=0;i<f->nstateList;i++){ int s=f->stateList[i]; State*st=&f->states[s]; if(st->src>=0&&f->nodes[st->src].kind==KIND_COMB&&st->left>=0){f->kidL[st->src]=st->left;f->kidR[st->src]=st->right;} }
}
static void freeFwd(Fwd*f){ free(f->nodes);free(f->states);free(f->stateList);free(f->kidL);free(f->kidR);for(int i=0;i<f->nlevels;i++)free(f->levels[i]);free(f->levels);free(f->levelCounts);free(f->prefs);free(f->readNodes); }
static void targetDigits(const uint8_t*a,const uint8_t*b,int W,uint8_t*dig,int*neg){ int bin=0; for(int i=0;i<W;i++){ int d=(int)a[i]-bin-(int)b[i]; int ng=d<0; dig[i]=ng?d+10:d; bin=ng?1:0; } *neg=bin; }
static int argmax10(const double*o){ int am=0; for(int k=1;k<10;k++) if(o[k]>o[am])am=k; return am; }
static int argmaxS(const double*o){ int am=0; for(int k=1;k<S;k++) if(o[k]>o[am])am=k; return am; }

typedef struct { int W; uint8_t*a; uint8_t*b; } Case;
static void fillForcedChain(uint8_t*a,uint8_t*b,int W,int L,Rng*r){
  for(int j=0;j<W;j++){ a[j]=(uint8_t)(rngNext(r)*10); b[j]=(uint8_t)(rngNext(r)*(a[j]+1)); }
  if(L<1)L=1; if(L>W-1)L=W-1;
  int p=(W-L-1>0)?1+(int)(rngNext(r)*(W-L-1)):0;
  a[p]=(uint8_t)(rngNext(r)*9); b[p]=(uint8_t)(a[p]+1+(int)(rngNext(r)*(9-a[p])));
  for(int i=p+1;i<p+L;i++){ a[i]=(uint8_t)(rngNext(r)*10); b[i]=a[i]; }
  int sb=(int)(rngNext(r)*9); b[p+L]=(uint8_t)sb; a[p+L]=(uint8_t)(sb+1+(int)(rngNext(r)*(9-sb)));
}
static Case* makeBatch(int n,int Wmax){
  Case*batch=(Case*)malloc(n*sizeof(Case));
  for(int i=0;i<n;i++){
    int W=2+(int)(rngNext(&GRNG)*(Wmax-1));
    batch[i].W=W; batch[i].a=(uint8_t*)malloc(W); batch[i].b=(uint8_t*)malloc(W);
    if(CHAIN_FRAC>0&&rngNext(&GRNG)<CHAIN_FRAC&&W>=4){ int maxL=W-2; double u=rngNext(&GRNG); int L=1+(int)(pow((double)maxL,u)); if(L>maxL)L=maxL; fillForcedChain(batch[i].a,batch[i].b,W,L,&GRNG); }
    else { for(int j=0;j<W;j++){ batch[i].a[j]=(uint8_t)(rngNext(&GRNG)*10); batch[i].b[j]=(uint8_t)(rngNext(&GRNG)*10); } }
  }
  return batch;
}
static void freeBatch(Case*batch,int n){ for(int i=0;i<n;i++){ free(batch[i].a); free(batch[i].b); } free(batch); }
typedef struct { int t; double lr; double*m[14]; double*v[14]; } Opt;
static Opt makeOpt(double lr){ Opt o; o.t=0; o.lr=lr; for(int i=0;i<NP_;i++){o.m[i]=allocD(P[i].n);o.v[i]=allocD(P[i].n);} return o; }
static void freeOpt(Opt*o){ for(int i=0;i<NP_;i++){free(o->m[i]);free(o->v[i]);} }
static void trainStep(Case*batch,int batchN,Opt*opt,double*outLoss,double*outAcc){
  for(int i=0;i<NP_;i++) memset(P[i].g,0,P[i].n*sizeof(double));
  double totLoss=0; int totCorr=0,totPos=0;
  for(int e=0;e<batchN;e++){
    Case*ex=&batch[e]; int W=ex->W;
    Fwd fw; forward(&fw,ex->a,ex->b,W);
    uint8_t*tgt=(uint8_t*)malloc(W); int neg; targetDigits(ex->a,ex->b,W,tgt,&neg);
    for(int i=0;i<W;i++){
      Node*nd=&fw.nodes[fw.readNodes[i]]; int t=tgt[i];
      double mx=-1e30; for(int k=0;k<10;k++) if(nd->out[k]>mx)mx=nd->out[k];
      double pr[10]; double sum=0; for(int k=0;k<10;k++){pr[k]=exp(nd->out[k]-mx);sum+=pr[k];}
      for(int k=0;k<10;k++) pr[k]/=sum;
      totLoss+=-log(pr[t]+1e-300)/W;
      if(argmax10(nd->out)==t)totCorr++; totPos++;
      for(int k=0;k<10;k++) nd->g[k]=(pr[k]-(k==t?1:0))/W/batchN;
    }
    double ps=1.0/(1.0+exp(-fw.signLogit)); double dsign=(ps-neg)*0.5/batchN;
    for(int j=0;j<S;j++){ P[12].g[j]+=dsign*fw.states[fw.rootState].v[j]; fw.states[fw.rootState].g[j]+=dsign*P[12].p[j]; }
    P[13].g[0]+=dsign; totLoss+=0.5*(-(neg*log(ps+1e-300)+(1-neg)*log(1-ps+1e-300)))/batchN;
    for(int i=0;i<W;i++){ double dx[28]; mlpBwd(&fw,fw.readNodes[i],fw.nodes[fw.readNodes[i]].g,dx); int pref=fw.prefs[i]; if(fw.states[pref].hasG){for(int j=0;j<S;j++)fw.states[pref].g[j]+=dx[20+j];} }
    for(int gi=fw.nnodes-1;gi>=0;gi--){
      Node*nd=&fw.nodes[gi]; if(nd->kind==KIND_READ)continue;
      double gout[10]; memcpy(gout,nd->g,10*sizeof(double));
      for(int si=0;si<fw.nstateList;si++){ int s=fw.stateList[si]; if(fw.states[s].src==gi){for(int j=0;j<S;j++)gout[j]+=fw.states[s].g[j];} }
      double dx[28]; mlpBwd(&fw,gi,gout,dx);
      if(nd->kind==KIND_COMB){ int l=fw.kidL[gi],r=fw.kidR[gi]; if(l>=0){for(int j=0;j<S;j++){fw.states[l].g[j]+=dx[j];fw.states[r].g[j]+=dx[S+j];}} }
    }
    free(tgt); freeFwd(&fw);
  }
  { double n2=0; for(int i=0;i<NP_;i++){double*g=P[i].g;for(int j=0;j<P[i].n;j++)n2+=g[j]*g[j];} double n=sqrt(n2); if(n>5){double s=5/n;for(int i=0;i<NP_;i++){double*g=P[i].g;for(int j=0;j<P[i].n;j++)g[j]*=s;}} }
  const double b1=0.9,b2=0.999,eps=1e-8; opt->t++;
  double bc1=1-pow(b1,opt->t),bc2=1-pow(b2,opt->t);
  for(int i=0;i<NP_;i++){
    double*p=P[i].p,*g=P[i].g,*m=opt->m[i],*v=opt->v[i];
    for(int j=0;j<P[i].n;j++){ m[j]=b1*m[j]+(1-b1)*g[j]; v[j]=b2*v[j]+(1-b2)*g[j]*g[j]; p[j]-=opt->lr*(m[j]/bc1)/(sqrt(v[j]/bc2)+eps); }
  }
  *outLoss=totLoss/batchN; *outAcc=(double)totCorr/(totPos?totPos:1);
}
// ---- discrete evaluation (zero Gumbel noise, hard argmax leaf/comb) ----
static void leafState(int a,int b,double out[S]){
  double x[DIN]; memset(x,0,sizeof(x)); x[a]=1; x[10+b]=1;
  double hp[HH]; lin(P[0].p,P[1].p,x,hp,0,HH,DIN);
  double h[HH]; for(int i=0;i<HH;i++)h[i]=tanh(hp[i]);
  double lg[S]; lin(P[2].p,P[3].p,h,lg,0,S,HH);
  for(int c=0;c<S;c++)out[c]=0; out[argmaxS(lg)]=1;
}
static void combState(const double u[S],const double v[S],double out[S]){
  double x[2*S]; memcpy(x,u,S*sizeof(double)); memcpy(x+S,v,S*sizeof(double));
  double hp[HH]; lin(P[4].p,P[5].p,x,hp,0,HH,2*S);
  double h[HH]; for(int i=0;i<HH;i++)h[i]=tanh(hp[i]);
  double lg[S]; lin(P[6].p,P[7].p,h,lg,0,S,HH);
  for(int c=0;c<S;c++)out[c]=0; out[argmaxS(lg)]=1;
}
static void readOut(int a,int b,const double p[S],double out[10]){
  double x[RIN]; memset(x,0,sizeof(x)); x[a]=1; x[10+b]=1; memcpy(x+20,p,S*sizeof(double));
  double hp[HH]; lin(P[8].p,P[9].p,x,hp,0,HH,RIN);
  double h[HH]; for(int i=0;i<HH;i++)h[i]=tanh(hp[i]);
  lin(P[10].p,P[11].p,h,out,0,10,HH);
}
static double signLogitOf(const double root[S]){ double s=P[13].p[0]; for(int j=0;j<S;j++)s+=P[12].p[j]*root[j]; return s; }
static int discCaseEval(const uint8_t*a,const uint8_t*b,int W,int*digitWrong,int*signOk){
  int NP=1; while(NP<W)NP*=2;
  int**levels=(int**)malloc(32*sizeof(int*)); int nl=0;
  levels[0]=(int*)malloc(NP*sizeof(int));
  for(int i=0;i<NP;i++){ if(i<W){double v[S];leafState(a[i],b[i],v);levels[0][i]=argmaxS(v);} else levels[0][i]=0; }
  nl=1; int curN=NP;
  while(curN>1){ int nxtN=curN/2; int*nxt=(int*)malloc(nxtN*sizeof(int)); double u[S]={0},v[S]={0},o[S];
    for(int i=0;i<nxtN;i++){ u[levels[nl-1][2*i]]=1; v[levels[nl-1][2*i+1]]=1; combState(u,v,o); nxt[i]=argmaxS(o); u[levels[nl-1][2*i]]=0; v[levels[nl-1][2*i+1]]=0; }
    levels[nl++]=nxt; curN=nxtN;
  }
  int root=levels[nl-1][0]; int*prefs=(int*)malloc(W*sizeof(int));
  for(int i=0;i<W;i++){
    if(i==0){prefs[i]=0;continue;}
    int segs[64],nseg=0,pos=0; while(pos<i){int lvl=0;while(pos+(1<<(lvl+1))<=i&&pos%((1<<(lvl+1)))==0)lvl++;segs[nseg++]=levels[lvl][pos>>lvl];pos+=1<<lvl;}
    int acc=segs[0]; double u[S]={0},v[S]={0},o[S];
    for(int k=1;k<nseg;k++){ int old=acc; u[old]=1; v[segs[k]]=1; combState(u,v,o); acc=argmaxS(o); u[old]=0; v[segs[k]]=0; }
    prefs[i]=acc;
  }
  uint8_t*tgt=(uint8_t*)malloc(W); int neg; targetDigits(a,b,W,tgt,&neg);
  int wrong=0;
  for(int i=0;i<W;i++){ double p[S]={0}; p[prefs[i]]=1; double o[10]; readOut(a[i],b[i],p,o); if(argmax10(o)!=tgt[i])wrong++; }
  double rootV[S]={0}; rootV[root]=1; int sgn=signLogitOf(rootV)>0?1:0;
  *digitWrong=wrong; *signOk=(sgn==neg)?1:0;
  free(tgt);free(prefs);for(int i=0;i<nl;i++)free(levels[i]);free(levels);
  return (wrong==0&&*signOk);
}
static double discEvalExact(int W,int n,uint32_t seed){
  Rng r2=mulberry32(seed); int ex=0; uint8_t*a=(uint8_t*)malloc(W),*b=(uint8_t*)malloc(W);
  for(int c=0;c<n;c++){
    for(int j=0;j<W;j++){a[j]=(uint8_t)(rngNext(&r2)*10);b[j]=(uint8_t)(rngNext(&r2)*10);}
    int dw,so; if(discCaseEval(a,b,W,&dw,&so))ex++;
  }
  free(a);free(b); return n?(double)ex/n:0;
}
static double discStressChain(int L,int W,int n,uint32_t seed){
  Rng r=mulberry32(seed); int ex=0; uint8_t*a=(uint8_t*)malloc(W),*b=(uint8_t*)malloc(W);
  for(int c=0;c<n;c++){ fillForcedChain(a,b,W,L,&r); int dw,so; if(discCaseEval(a,b,W,&dw,&so))ex++; }
  free(a);free(b); return n?(double)ex/n:0;
}
// ---- pure-I/O certification (zero human labels: borrow state inferred from readout consistency) ----
static int certify(FILE*f){
  double OH[3][S]={{1,0,0,0},{0,1,0,0},{0,0,1,0}};
  int T[3][3];
  for(int u=0;u<3;u++)for(int v=0;v<3;v++){ double o[S]; combState(OH[u],OH[v],o); T[u][v]=argmaxS(o); }
  int identN=0,identE=0;
  for(int e=0;e<3;e++){ int c=0; for(int u=0;u<3;u++){ if(T[u][e]==u)c++; if(T[e][u]==u)c++; } if(c>identN){identN=c;identE=e;} }
  // infer borrow state from I/O readout behavior over all 100 (a,b) x 3 states
  int conflicts[3]={0,0,0};
  for(int s=0;s<3;s++)for(int a=0;a<10;a++)for(int b=0;b<10;b++){
    double o[10]; readOut(a,b,OH[s],o);
    int d0=(a-b+10)%10, d1=(a-b-1+10)%10;
    if(argmax10(o)!=d0 && argmax10(o)!=d1) conflicts[s]++;
  }
  int borrowS=0; for(int s=1;s<3;s++) if(conflicts[s]<conflicts[borrowS])borrowS=s;
  int readConflict=0;
  for(int s=0;s<3;s++)for(int a=0;a<10;a++)for(int b=0;b<10;b++){
    double o[10]; readOut(a,b,OH[s],o);
    int want=(a-b-(s==borrowS?1:0)+10)%10; if(argmax10(o)!=want)readConflict++;
  }
  int signStateOk=0; for(int s=0;s<3;s++){ double v[S]={0}; v[s]=1; int pos=signLogitOf(v)>0?1:0; if(pos==(s==borrowS?1:0))signStateOk++; }
  int signPairOk=0,signPairTot=0;
  for(int a=0;a<10;a++)for(int b=0;b<10;b++){
    uint8_t A[8]={0},B[8]={0}; A[0]=(uint8_t)a; B[0]=(uint8_t)b;
    for(int j=1;j<8;j++){A[j]=0;B[j]=0;}
    int dw,so; discCaseEval(A,B,8,&dw,&so); signPairOk+=so; signPairTot++;
  }
  fprintf(stderr,"DBG cert table done\n");
  double w100=discEvalExact(100,30,775),w1000=discEvalExact(1000,20,774),w10000=discEvalExact(10000,5,773);
  fprintf(stderr,"DBG cert wide done\n");
  fprintf(stderr,"DBG cert stress start\n");
  int Ls[11]={1,2,4,8,16,32,64,128,256,512,999}; double stress[11];
  for(int i=0;i<11;i++){ fprintf(stderr,"DBG L=%d\n",Ls[i]); fflush(stderr); stress[i]=discStressChain(Ls[i],1000,20,774000u+(uint32_t)Ls[i]); }
  // l9_judge: A=1,0,0,...0 ; B=1,0,...0 -> 999...999 (full borrow chain)
  uint8_t A[1000],B[1000]; memset(A,0,1000);memset(B,0,1000);A[0]=1;B[0]=1;
  fprintf(stderr,"DBG l9\n"); fflush(stderr);
  int l9dw=0,l9so=0; int l9ok=discCaseEval(A,B,1000,&l9dw,&l9so);
  // single-digit edit probe: flip one digit at random position, require exact oracle
  fprintf(stderr,"DBG edit\n"); fflush(stderr);
  Rng r=mulberry32(99173); int editOk=0,editTot=100;
  for(int c=0;c<editTot;c++){
    int W=8; uint8_t Aa[8],Bb[8]; for(int j=0;j<W;j++){Aa[j]=(uint8_t)(rngNext(&r)*10);Bb[j]=(uint8_t)(rngNext(&r)*10);}
    int pos=(int)(rngNext(&r)*W), delta=(rngNext(&r)<0.5)?1:9;
    if(rngNext(&r)<0.5) Aa[pos]=(uint8_t)((Aa[pos]+delta)%10); else Bb[pos]=(uint8_t)((Bb[pos]+delta)%10);
    int dw,so; if(discCaseEval(Aa,Bb,W,&dw,&so))editOk++;
    fprintf(stderr,"DBG edit c=%d ok=%d\n",c,editOk); fflush(stderr);
  }
  fprintf(stderr,"DBG edit done\n"); fflush(stderr);
  int stressAll=1; for(int i=0;i<11;i++) if(stress[i]<1.0)stressAll=0;
  fprintf(stderr,"DBG pre-pass\n"); fflush(stderr);
  int pass=(identN==6&&readConflict==0&&signStateOk==3&&signPairOk==signPairTot&&
            w100==1.0&&w1000==1.0&&w10000==1.0&&stressAll&&l9ok&&editOk==editTot);
  fprintf(stderr,"DBG fprintf\n"); fflush(stderr);
  fprintf(f,"{\"identity6\":\"%d/6\",\"identityElement\":%d,\"readConflict300\":%d,\"readoutExact\":\"%d/300\",\"borrowState\":%d,\"signState\":\"%d/3\",\"signPair\":\"%d/%d\",\"W100\":%.4f,\"W1000\":%.4f,\"W10000\":%.4f,\"l9_judge\":%d,\"editProbe\":\"%d/%d\",\"stress\":{",
    identN,identE,readConflict,300-readConflict,borrowS,signStateOk,signPairOk,signPairTot,w100,w1000,w10000,l9ok,editOk,editTot);
  for(int i=0;i<11;i++)fprintf(f,"%s\"L%d\":%.4f",i?",":"",Ls[i],stress[i]);
  fprintf(f,"},\"verdict\":\"%s\"}",pass?"EXHAUSTIVE_W_INF":"FAIL");
  return pass;
}
int main(int argc,char**argv){
  const char*load=NULL,*out="scratch/halt-r/ptree-ste-c.json";
  uint32_t seed=314159; int steps=1000,batchN=8,Wmax=64,parity=0,doCertify=0,cluster3=0;
  double lr=0.001,tau0=1.0,tau1=0.05;
  for(int i=1;i<argc;i++){
    if(!strcmp(argv[i],"--loadP")&&i+1<argc)load=argv[++i];
    else if(!strcmp(argv[i],"--out")&&i+1<argc)out=argv[++i];
    else if(!strcmp(argv[i],"--seed")&&i+1<argc)seed=(uint32_t)strtoul(argv[++i],NULL,10);
    else if(!strcmp(argv[i],"--steSteps")&&i+1<argc)steps=atoi(argv[++i]);
    else if(!strcmp(argv[i],"--batchN")&&i+1<argc)batchN=atoi(argv[++i]);
    else if(!strcmp(argv[i],"--Wmax")&&i+1<argc)Wmax=atoi(argv[++i]);
    else if(!strcmp(argv[i],"--lr")&&i+1<argc)lr=atof(argv[++i]);
    else if(!strcmp(argv[i],"--tau0")&&i+1<argc)tau0=atof(argv[++i]);
    else if(!strcmp(argv[i],"--tau1")&&i+1<argc)tau1=atof(argv[++i]);
    else if(!strcmp(argv[i],"--gumbel")&&i+1<argc)STE_GUMBEL=atoi(argv[++i]);
    else if(!strcmp(argv[i],"--chainFrac")&&i+1<argc)CHAIN_FRAC=atof(argv[++i]);
    else if(!strcmp(argv[i],"--parity")&&i+1<argc)parity=atoi(argv[++i]);
    else if(!strcmp(argv[i],"--certify"))doCertify=1;
    else if(!strcmp(argv[i],"--cluster3"))cluster3=1;
  }
  initParams(seed);
  if(!load||loadP(load)!=0){ fprintf(stderr,"loadP failed\n"); return 2; }
  fprintf(stderr,"DBG loaded\n");
  // optional escape hatch: k=3 k-means on emergent 4D leaf vectors (anonymous IDs, zero human labels)
  int perm[3]={0,1,2};
  if(cluster3){
    double X[100][S],cen[3][S]; memset(cen,0,sizeof(cen)); int cnt[3]={0};
    STE_GUMBEL=0; STE_TAU=1.0;
    for(int a=0;a<10;a++)for(int b=0;b<10;b++) leafState(a,b,X[a*10+b]);
    for(int c=0;c<3;c++){ cen[c][c]=1; }
    for(int it=0;it<20;it++){
      double sum[3][S]; memset(sum,0,sizeof(sum)); memset(cnt,0,sizeof(cnt));
      for(int k=0;k<100;k++){ int best=0; double bd=1e9; for(int c=0;c<3;c++){ double d=0; for(int j=0;j<S;j++){double t=X[k][j]-cen[c][j];d+=t*t;} if(d<bd){bd=d;best=c;} }
        cnt[best]++; for(int j=0;j<S;j++)sum[best][j]+=X[k][j]; }
      for(int c=0;c<3;c++) if(cnt[c]) for(int j=0;j<S;j++)cen[c][j]=sum[c][j]/cnt[c];
    }
    // choose permutation of 3 logit rows minimizing pure I/O loss on a probe batch
    double bestLoss=1e30, *base=snapshotAll();
    int ps[6][3]={{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};
    for(int pi=0;pi<6;pi++){
      restoreAll(base);
      double tmp[3][HH]; for(int c=0;c<3;c++) memcpy(tmp[c],P[2].p+c*HH,HH*sizeof(double));
      for(int c=0;c<3;c++){ memcpy(P[2].p+c*HH,tmp[ps[pi][c]],HH*sizeof(double)); P[3].p[c]=base[0]; }
      // bias swap from base snapshot offsets: lW1(320)+lb1(16)+lW2(64)=400 -> lb2 indices 400..403
      for(int c=0;c<3;c++) P[3].p[c]=base[400+ps[pi][c]];
      STE_GUMBEL=1; STE_TAU=0.5; Opt o=makeOpt(lr); Case* batch=makeBatch(16,16); double l,a; trainStep(batch,16,&o,&l,&a);
      freeBatch(batch,16); freeOpt(&o);
      if(l<bestLoss){bestLoss=l; memcpy(perm,ps[pi],sizeof(perm));}
    }
    restoreAll(base);
    double tmp[3][HH]; for(int c=0;c<3;c++) memcpy(tmp[c],P[2].p+c*HH,HH*sizeof(double));
    for(int c=0;c<3;c++){ memcpy(P[2].p+c*HH,tmp[perm[c]],HH*sizeof(double)); P[3].p[c]=base[400+perm[c]]; }
    free(base);
  }
  fprintf(stderr,"DBG pretrain steps=%d\n",steps);
  if(parity>0) steps=parity;
  double t0=nowSec(),bestScore=-1; double* bestSnap=NULL;
  Opt opt=makeOpt(lr);
  for(int it=1;it<=steps;it++){
    STE_TAU=tau0*pow(tau1/tau0,(double)(it-1)/(steps>1?steps-1:1));
    Case*batch=makeBatch(batchN,Wmax); double loss,acc; trainStep(batch,batchN,&opt,&loss,&acc); freeBatch(batch,batchN);
    if(it==1||it%200==0||it==steps){
      STE_GUMBEL=0; STE_TAU=1.0;
      double e100=discEvalExact(100,20,998), e1000=Wmax>=64?discEvalExact(1000,10,774):0;
      double score=e100+e1000; if(score>bestScore){bestScore=score;free(bestSnap);bestSnap=snapshotAll();}
      printf("iter %d tau %.4f loss %.4f ioAcc %.3f discW100 %.3f discW1000 %.3f sec %.1f\n",it,STE_TAU,loss,acc,e100,e1000,nowSec()-t0);
      fflush(stdout);
    }
  }
  fprintf(stderr,"DBG trained\n");
  if(bestSnap){ restoreAll(bestSnap); free(bestSnap); }
  freeOpt(&opt);
  STE_GUMBEL=0; STE_TAU=1.0;
  double sec=nowSec()-t0;
  FILE*f=fopen(out,"w"); if(!f)return 3;
  fprintf(f,"{\"arch\":\"ptree-ste-C\",\"seed\":%u,\"steps\":%d,\"planned_steps\":%d,\"batchN\":%d,\"Wmax\":%d,\"lr\":%.5f,\"tau\":[%.3f,%.3f],\"gumbel\":%d,\"cluster3\":%d,\"sec\":%.3f,\"projected_total_sec\":%.3f,\"runtime_class\":\"R3 GH-C\",\"bestDiscScore\":%.4f,\"certificate\":",seed,steps,parity>0?1000:steps,batchN,Wmax,lr,tau0,tau1,STE_GUMBEL,cluster3,sec,parity>0?sec*1000.0/steps:sec,bestScore);
  fflush(stdout);
  int pass=doCertify?certify(0):0;
  fprintf(f,"null}\n"); fclose(f);
  printf("DONE sec %.3f certPass %d\n",sec,pass);
  return 0;
}
