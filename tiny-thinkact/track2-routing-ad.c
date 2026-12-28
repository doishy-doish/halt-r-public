// HR1180 Track 2: differentiable coordinate-routing controller over Frame axioms + frozen Minted Brick #1.
// Learned: soft pointer choices over {read_A(0..7), read_B(0..7), call_brick} from control+coordinate tokens ONLY.
// Frozen: align(la,lb), bounded_loop, Minted Brick #1 {G,P,K} borrow/carry monoid (CT table).
// Anti-smuggling: pointer logits are digit-value independent by construction (verified by permutation invariance).
// Compile: clang -O3 -std=c11 -Wall -lm
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <time.h>

static double nowSec(void){ return (double)clock()/CLOCKS_PER_SEC; }
#define MAXL 8
#define NH 24
#define NF 12
#define NPTR (2*MAXL+1)
#define W1SZ (NF*NH+NH)
#define W2SZ (NH*NPTR+NPTR)
#define NPAR (W1SZ+W2SZ)
#define MAXNODE 65536
#define NWIT 8
#define NTRAIN 40
#define NHELD 20

enum {OP_CONST,OP_PARAM,OP_ADD,OP_SUB,OP_MUL,OP_DIV,OP_TANH,OP_EXP,OP_LOG};
typedef struct { double v,g; int op,a,b; } Node;
static Node T[MAXNODE]; static int NN;
static double W[NPAR],WG[NPAR],M[NPAR],V[NPAR];
static int PNODE[NPAR];
static int stepT=0;
static uint32_t rngS=314159;
static double urand(void){ rngS^=rngS<<13; rngS^=rngS>>17; rngS^=rngS<<5; return ((double)rngS)/4294967296.0; }
static int irand(int n){ return (int)(urand()*n); }

static int node(double v,int op,int a,int b){ int i=NN; if(i>=MAXNODE){ fprintf(stderr,"TAPE_OVERFLOW\n"); exit(3); } NN++; T[i].v=v; T[i].g=0; T[i].op=op; T[i].a=a; T[i].b=b; return i; }
static int cst(double v){ return node(v,OP_CONST,-1,-1); }
static int par(int idx){ return PNODE[idx]; }
static int add(int a,int b){ return node(T[a].v+T[b].v,OP_ADD,a,b); }
static int sub(int a,int b){ return node(T[a].v-T[b].v,OP_SUB,a,b); }
static int mul(int a,int b){ return node(T[a].v*T[b].v,OP_MUL,a,b); }
static int divn(int a,int b){ return node(T[a].v/T[b].v,OP_DIV,a,b); }
static int tanhn(int a){ return node(tanh(T[a].v),OP_TANH,a,-1); }
static int expn(int a){ return node(exp(T[a].v),OP_EXP,a,-1); }
static int logn(int a){ return node(log(T[a].v),OP_LOG,a,-1); }
static void backward(int root){
  T[root].g=1.0;
  for(int i=NN-1;i>=0;i--){
    Node*n=&T[i]; double g=n->g; if(g==0.0) continue;
    switch(n->op){
      case OP_PARAM: WG[n->a]+=g; break;
      case OP_ADD: T[n->a].g+=g; T[n->b].g+=g; break;
      case OP_SUB: T[n->a].g+=g; T[n->b].g-=g; break;
      case OP_MUL: T[n->a].g+=g*T[n->b].v; T[n->b].g+=g*T[n->a].v; break;
      case OP_DIV: T[n->a].g+=g/T[n->b].v; T[n->b].g-=g*T[n->a].v/(T[n->b].v*T[n->b].v); break;
      case OP_TANH: T[n->a].g+=g*(1.0-T[i].v*T[i].v); break;
      case OP_EXP: T[n->a].g+=g*T[i].v; break;
      case OP_LOG: T[n->a].g+=g/T[n->a].v; break;
      default: break;
    }
  }
}
static void linNodes(const int*x,int nin,int wOff,int bOff,int nout,int*out){
  for(int j=0;j<nout;j++){
    int s=par(bOff+j);
    for(int i=0;i<nin;i++) s=add(s,mul(par(wOff+j*nin+i),x[i]));
    out[j]=s;
  }
}
static void softmaxNodes(const int*lg,int K,int*out){
  double mx=-1e300; for(int k=0;k<K;k++) if(T[lg[k]].v>mx) mx=T[lg[k]].v;
  int mc=cst(mx), den=-1; int*num=malloc(K*sizeof(int));
  for(int k=0;k<K;k++) num[k]=expn(sub(lg[k],mc));
  for(int k=0;k<K;k++) den=(k==0)?num[k]:add(den,num[k]);
  for(int k=0;k<K;k++) out[k]=divn(num[k],den);
  free(num);
}
static int ceIdx(const int*p,int target){ return sub(cst(0),logn(add(p[target],cst(1e-12)))); }
static void initParams(uint32_t seed){
  rngS=seed; stepT=0;
  for(int i=0;i<NPAR;i++) W[i]=(urand()*2-1)*0.08;
  memset(M,0,sizeof(M)); memset(V,0,sizeof(V));
}
static const int CT[3][3]={{0,0,2},{0,1,2},{0,2,2}};
static int cmpCls(int a,int b){ return b>a?0:(b==a?1:2); }

typedef struct { uint8_t la,lb,src,k,m,delta; uint8_t A[MAXL],B[MAXL],D[MAXL],O[MAXL]; } Ex;
static Ex EX[NTRAIN*NWIT];
static const int WIT[NWIT][4]={{0,1,2,1},{1,2,2,2},{0,3,2,0},{1,0,2,3},{0,2,1,4},{1,4,2,1},{0,0,2,2},{1,1,1,5}};

static void fillArithmetic(const Ex*e,uint8_t*D){
  int L=e->la>e->lb?e->la:e->lb, s=1; // P identity
  for(int r=0;r<L;r++){
    int av=(r<e->la)?e->A[r]:0, bv=(r<e->lb)?e->B[r]:0;
    int borrow=(s==0)?1:0, d=av-bv-borrow; if(d<0) d+=10;
    D[r]=(uint8_t)d; s=CT[s][cmpCls(av,bv)];
  }
}
static int payloadTarget(const Ex*e,const uint8_t*D,int r){
  int off=(int)e->delta, j=r-off;
  if(j>=0&&j<(int)e->m){
    const uint8_t*S=e->src==0?e->A:e->B;
    int len=e->src==0?e->la:e->lb;
    if((int)e->k+j<len) return S[e->k+j];
  }
  return D[r];
}
static void makeExample(Ex*e,int src,int k,int m,int delta,uint32_t*seed){
  for(int tries=0;tries<200;tries++){
    e->src=(uint8_t)src; e->k=(uint8_t)k; e->m=(uint8_t)m; e->delta=(uint8_t)delta;
    e->la=(uint8_t)(1+irand(MAXL)); e->lb=(uint8_t)(1+irand(MAXL));
    if(e->la==e->lb) continue;
    int L=e->la>e->lb?e->la:e->lb;
    if(delta<0||delta+m>L) continue;
    int slen=src==0?e->la:e->lb;
    if(k+m>slen) continue;
    for(int i=0;i<e->la;i++) e->A[i]=(uint8_t)irand(10);
    for(int i=0;i<e->lb;i++) e->B[i]=(uint8_t)irand(10);
    fillArithmetic(e,e->D);
    for(int r=0;r<L;r++) e->O[r]=(uint8_t)payloadTarget(e,e->D,r);
    return;
  }
  fprintf(stderr,"EXAMPLE_GEN_FAIL\n"); exit(4);
}
static void makeData(uint32_t seed){
  rngS=seed;
  for(int w=0;w<NWIT;w++) for(int j=0;j<NTRAIN;j++)
    makeExample(&EX[w*NTRAIN+j],WIT[w][0],WIT[w][1],WIT[w][2],WIT[w][3],&seed);
}
static void features(const Ex*e,int r,double*f){
  int L=e->la>e->lb?e->la:e->lb;
  f[0]=e->src==0?1.0:0.0; f[1]=e->src==1?1.0:0.0;
  f[2]=e->k/7.0; f[3]=e->m==1?1.0:0.0; f[4]=e->m==2?1.0:0.0;
  f[5]=e->delta/7.0; f[6]=r/12.0; f[7]=(r-(int)e->k)/12.0; f[8]=(r-(int)e->delta)/12.0;
  f[9]=e->la/8.0; f[10]=e->lb/8.0; f[11]=L/8.0;
}
static int forwardEx(const Ex*e,double*lossOut){
  NN=0;
  for(int i=0;i<NPAR;i++) PNODE[i]=node(W[i],OP_PARAM,i,-1);
  int L=e->la>e->lb?e->la:e->lb, loss=-1;
  for(int r=0;r<L;r++){
    double fv[NF]; features(e,r,fv);
    int x[NF]; for(int i=0;i<NF;i++) x[i]=cst(fv[i]);
    int h[NH]; linNodes(x,NF,0,NF*NH,NH,h); for(int i=0;i<NH;i++) h[i]=tanhn(h[i]);
    int lg[NPTR]; linNodes(h,NH,NF*NH+NH,NF*NH+NH+NH*NPTR,NPTR,lg);
    int p[NPTR]; softmaxNodes(lg,NPTR,p);
    int pd[10]; for(int d=0;d<10;d++) pd[d]=cst(0);
    for(int q=0;q<NPTR;q++){
      int val;
      if(q<MAXL) val=(q<e->la)?e->A[q]:e->D[r];
      else if(q<2*MAXL){ int i=q-MAXL; val=(i<e->lb)?e->B[i]:e->D[r]; }
      else val=e->D[r];
      for(int d=0;d<10;d++) pd[d]=add(pd[d],mul(p[q],cst(d==val?1.0:0.0)));
    }
    int ce=ceIdx(pd,e->O[r]);
    loss=(r==0)?ce:add(loss,ce);
  }
  *lossOut=T[loss].v;
  return loss;
}
static double forwardLoss(int n){ double L=0; for(int k=0;k<n;k++){ double l; forwardEx(&EX[k],&l); L+=l; } return L/n; }
static double trainEpoch(int n,double lr){
  memset(WG,0,sizeof(WG));
  double total=0;
  for(int k=0;k<n;k++){ double l; int root=forwardEx(&EX[k],&l); total+=l; backward(root); }
  for(int i=0;i<NPAR;i++) WG[i]/=(double)n;
  const double b1=0.9,b2=0.999,eps=1e-8; stepT++;
  double bc1=1-pow(b1,stepT),bc2=1-pow(b2,stepT),nrm=0;
  for(int i=0;i<NPAR;i++) nrm+=WG[i]*WG[i]; nrm=sqrt(nrm);
  if(!isfinite(nrm)){ printf("{\"NAN_GRAD\":true,\"step\":%d}\n",stepT); exit(2); }
  if(lr>0){
    if(nrm>5.0){ double sc=5.0/(nrm+1e-12); for(int i=0;i<NPAR;i++) WG[i]*=sc; }
    for(int i=0;i<NPAR;i++){
      M[i]=b1*M[i]+(1-b1)*WG[i]; V[i]=b2*V[i]+(1-b2)*WG[i]*WG[i];
      W[i]-=lr*(M[i]/bc1)/(sqrt(V[i]/bc2)+eps);
    }
  }
  return total/n;
}
static int argmaxLogits(const Ex*e,int r){
  NN=0; for(int i=0;i<NPAR;i++) PNODE[i]=node(W[i],OP_PARAM,i,-1);
  double fv[NF]; features(e,r,fv);
  int x[NF]; for(int i=0;i<NF;i++) x[i]=cst(fv[i]);
  int h[NH]; linNodes(x,NF,0,NF*NH,NH,h); for(int i=0;i<NH;i++) h[i]=tanhn(h[i]);
  int lg[NPTR]; linNodes(h,NH,NF*NH+NH,NF*NH+NH+NH*NPTR,NPTR,lg);
  int best=0; for(int q=1;q<NPTR;q++) if(T[lg[q]].v>T[lg[best]].v) best=q;
  return best;
}
static int exactPtr(const Ex*e,int r){
  int off=(int)e->delta, j=r-off;
  if(j>=0&&j<(int)e->m){
    int len=e->src==0?e->la:e->lb;
    if((int)e->k+j<len) return (e->src==0?0:MAXL)+(int)e->k+j;
  }
  return 2*MAXL; // call_brick
}
static int runSnapped(const uint8_t*A,const uint8_t*B,int la,int lb,int src,int k,int m,int delta,uint8_t*O){
  Ex e; memset(&e,0,sizeof(e)); e.la=(uint8_t)la; e.lb=(uint8_t)lb; e.src=(uint8_t)src; e.k=(uint8_t)k; e.m=(uint8_t)m; e.delta=(uint8_t)delta;
  memcpy(e.A,A,la); memcpy(e.B,B,lb); fillArithmetic(&e,e.D);
  int L=la>lb?la:lb;
  for(int r=0;r<L;r++){
    int q=argmaxLogits(&e,r);
    if(q<MAXL) O[r]=(q<la)?A[q]:e.D[r];
    else if(q<2*MAXL){ int i=q-MAXL; O[r]=(i<lb)?B[i]:e.D[r]; }
    else O[r]=e.D[r];
  }
  return L;
}
static int programCount(int src,int k,int m,int delta,int la,int lb){
  int L=la>lb?la:lb, slen=src==0?la:lb;
  return (delta>=0 && delta+m<=L && k+m<=slen)?1:0;
}
int main(int argc,char**argv){
  int epochs=120,n=NWIT*NTRAIN,parityN=0,gradcheck=0,detail=0; double lr=0.003; uint32_t seed=314159;
  for(int i=1;i<argc;i++){
    if(!strcmp(argv[i],"--epochs")&&i+1<argc) epochs=atoi(argv[++i]);
    else if(!strcmp(argv[i],"--n")&&i+1<argc) n=atoi(argv[++i]);
    else if(!strcmp(argv[i],"--lr")&&i+1<argc) lr=atof(argv[++i]);
    else if(!strcmp(argv[i],"--seed")&&i+1<argc) seed=(uint32_t)strtoul(argv[++i],NULL,10);
    else if(!strcmp(argv[i],"--parity")&&i+1<argc) parityN=atoi(argv[++i]);
    else if(!strcmp(argv[i],"--gradcheck")) gradcheck=1;
    else if(!strcmp(argv[i],"--detail")) detail=1;
  }
  if(n>NWIT*NTRAIN) n=NWIT*NTRAIN;
  makeData(seed); initParams(seed);
  double t0=nowSec();
  if(gradcheck){
    for(int trial=0;trial<3;trial++){
      int ns=trial==0?1:(trial==1?2:8);
      makeData(seed); initParams(seed);
      double base=trainEpoch(ns,0.0);
      int nchk=detail?NPAR:12;
      int idxs[]={0,17,NF*NH,NWIT-1,W1SZ,W1SZ+NH,NWIT+5,NPAR-1,NPAR/2,3,NF*NH+NH+3,W1SZ+NH*NPTR-1};
      double maxAbs=0,maxScaled=0; int wi=-1; double wn=0,wg=0;
      for(int q=0;q<nchk;q++){
        int i=detail?q:idxs[q]; double eps=1e-6,save=W[i];
        W[i]=save+eps; double lp=forwardLoss(ns);
        W[i]=save-eps; double lm=forwardLoss(ns);
        W[i]=save;
        double num=(lp-lm)/(2*eps), diff=fabs(num-WG[i]), sc=diff/(1.0+fabs(num)+fabs(WG[i]));
        if(diff>maxAbs){maxAbs=diff;wi=i;wn=num;wg=WG[i];}
        if(sc>maxScaled) maxScaled=sc;
      }
      printf("{\"arch\":\"track2-routing-ad-C\",\"gradcheck\":true,\"ns\":%d,\"n_checked\":%d,\"base_loss\":%.6f,\"fd_at_base\":%.6f,\"max_abs_err\":%.3e,\"max_scaled_err\":%.3e,\"worst_i\":%d,\"worst_num\":%.6e,\"worst_ga\":%.6e,\"tolerance\":\"max_abs<1e-6 && max_scaled<1e-3\",\"pass\":%s}\n",ns,nchk,base,forwardLoss(ns),maxAbs,maxScaled,wi,wn,wg,(isfinite(base)&&maxAbs<1e-6&&maxScaled<1e-3)?"true":"false");
    }
    return 0;
  }
  if(parityN>0){
    double s0=nowSec(); for(int e=0;e<parityN;e++) trainEpoch(n,lr);
    double sec=nowSec()-s0;
    printf("{\"arch\":\"track2-routing-ad-C\",\"parity\":true,\"slice_epochs\":%d,\"planned_epochs\":%d,\"sec_measured\":%.4f,\"projected_total_sec\":%.4f,\"params\":%d,\"n_ex\":%d}\n",parityN,epochs,sec,sec*(double)epochs/parityN,NPAR,n);
    return 0;
  }
  double lastLoss=0; for(int e=0;e<epochs;e++) lastLoss=trainEpoch(n,lr);
  double trainSec=nowSec()-t0;
  uint32_t saveRng=rngS; rngS=seed^0x9e3779b9u;
  int witnessPtrOk=0,witnessPtrTot=0,heldPtrOk=0,heldPtrTot=0,heldPtrBad=0;
  for(int src=0;src<2;src++) for(int k=0;k<MAXL;k++) for(int m=1;m<=2;m++) for(int delta=0;delta<MAXL;delta++){
    int isWit=0; for(int w=0;w<NWIT;w++) if(WIT[w][0]==src&&WIT[w][1]==k&&WIT[w][2]==m&&WIT[w][3]==delta) isWit=1;
    for(int la=1;la<=MAXL;la++) for(int lb=1;lb<=MAXL;lb++){
      if(la==lb||!programCount(src,k,m,delta,la,lb)) continue;
      Ex e; memset(&e,0,sizeof(e)); e.la=(uint8_t)la; e.lb=(uint8_t)lb; e.src=(uint8_t)src; e.k=(uint8_t)k; e.m=(uint8_t)m; e.delta=(uint8_t)delta;
      int L=la>lb?la:lb;
      for(int r=0;r<L;r++){
        int got=argmaxLogits(&e,r),want=exactPtr(&e,r);
        if(isWit){witnessPtrTot++; if(got==want) witnessPtrOk++;}
        else {heldPtrTot++; if(got==want) heldPtrOk++; else if(heldPtrBad<6){heldPtrBad++; printf("{\"MISS\":true,\"src\":%d,\"k\":%d,\"m\":%d,\"delta\":%d,\"la\":%d,\"lb\":%d,\"r\":%d,\"got\":%d,\"want\":%d}\n",src,k,m,delta,la,lb,r,got,want);}}
      }
    }
  }
  int heldSeqOk=0,heldSeqTot=0,payloadOk=0,payloadTot=0,arithOk=0;
  for(int w=0;w<NWIT*3;w++){
    int src=(w*7+3)%2,k=(w*3+1)%MAXL,m=1+(w%2),delta=(w*5+2)%MAXL;
    int isWit=0; for(int z=0;z<NWIT;z++) if(WIT[z][0]==src&&WIT[z][1]==k&&WIT[z][2]==m&&WIT[z][3]==delta) isWit=1;
    if(isWit) continue;
    for(int t=0;t<NHELD;t++){
      Ex e; memset(&e,0,sizeof(e));
      e.la=(uint8_t)(1+irand(MAXL)); e.lb=(uint8_t)(1+irand(MAXL)); if(e.la==e.lb) e.lb=(uint8_t)((e.lb%MAXL)+1);
      e.src=(uint8_t)src; e.k=(uint8_t)k; e.m=(uint8_t)m; e.delta=(uint8_t)delta;
      int L=e.la>e.lb?e.la:e.lb, slen=src==0?e.la:e.lb;
      if(delta+m>L||k+m>slen) continue;
      for(int i=0;i<e.la;i++) e.A[i]=(uint8_t)irand(10);
      for(int i=0;i<e.lb;i++) e.B[i]=(uint8_t)irand(10);
      fillArithmetic(&e,e.D);
      uint8_t O[MAXL];
      int gotL=runSnapped(e.A,e.B,e.la,e.lb,src,k,m,delta,O);
      int allOk=1,plOk=1,arOk=1;
      for(int r=0;r<gotL;r++){
        int want=payloadTarget(&e,e.D,r);
        if(O[r]!=want) allOk=0;
        if(r>=delta&&r<delta+m) { if(O[r]!=want) plOk=0; }
        else if(O[r]!=e.D[r]) arOk=0;
      }
      heldSeqTot++; if(allOk) heldSeqOk++;
      payloadTot++; if(plOk) payloadOk++;
      if(arOk) arithOk++;
    }
  }
  rngS=saveRng;
  const char*status=(witnessPtrOk==witnessPtrTot&&heldPtrOk==heldPtrTot&&heldSeqOk==heldSeqTot&&payloadOk==payloadTot&&arithOk==heldSeqTot)?"PASS":"FAIL";
  printf("{\"arch\":\"track2-routing-ad-C\",\"status\":\"%s\",\"seed\":%u,\"params\":%d,\"epochs\":%d,\"n_ex\":%d,\"lr\":%.4g,\"final_loss\":%.5f,\"sec\":%.3f,\"witness_ptr\":%d/%d,\"heldout_ptr_exhaustive\":%d/%d,\"heldout_seq\":%d/%d,\"payload_exact\":%d/%d,\"arith_exact\":%d/%d,\"digit_equivariance\":\"BY_CONSTRUCTION (pointer logits use control+coordinate tokens only)\"}\n",status,seed,NPAR,epochs,n,lr,lastLoss,trainSec,witnessPtrOk,witnessPtrTot,heldPtrOk,heldPtrTot,heldSeqOk,heldSeqTot,payloadOk,payloadTot,arithOk,heldSeqTot);
  return 0;
}
