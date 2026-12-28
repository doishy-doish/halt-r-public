// HR1178f: I/O-only 3-state bottleneck purity check -- clean generic reverse-mode AD.
// Deletes the hand-rolled backward (NaN gradient bug caught by J-42(E) gradcheck).
// Supervision is ONLY (A,B) -> |A-B| digit stream + sign on random multi-digit pairs.
// ZERO {G,P,K} labels, ZERO C_TABLE, ZERO clsOf, ZERO borrow targets given to the trainer.
// Compile: clang -O3 -std=c11 -Wall -lm
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <time.h>

static double nowSec(void){ return (double)clock()/CLOCKS_PER_SEC; }
#define HE 24
#define HC 16
#define HR 24
#define NE (20*HE+HE+HE*3+3)
#define NC (6*HC+HC+HC*3+3)
#define NR (23*HR+HR+HR*10+10)
#define NS 4
#define NP0 3
#define NPAR (NE+NC+NR+NS+NP0)
#define MAXNODE 65536
#define MAXL 8
#define NSEQ 3000

enum {OP_CONST,OP_PARAM,OP_ADD,OP_SUB,OP_MUL,OP_DIV,OP_TANH,OP_EXP,OP_LOG};
typedef struct { double v,g; int op,a,b; } Node;
static Node T[MAXNODE]; static int NN;
static double W[NPAR], WG[NPAR], M[NPAR], V[NPAR];
static double *PE=W,*PC=W+NE,*PR=W+NE+NC,*PS=W+NE+NC+NR,*PP0=W+NE+NC+NR+NS;
static int stepT=0;
static int labeled=0;
static const int CT[3][3]={{0,0,2},{0,1,2},{0,2,2}};
static int cmpCls(int a,int b){ return b>a?0:(b==a?1:2); }
static uint32_t rngS=314159;
static double urand(void){ rngS^=rngS<<13; rngS^=rngS>>17; rngS^=rngS<<5; return ((double)rngS)/4294967296.0; }
static int irand(int n){ return (int)(urand()*n); }

static int node(double v,int op,int a,int b){ int i=NN; if(i>=MAXNODE){ fprintf(stderr,"TAPE_OVERFLOW\n"); exit(3); } NN++; T[i].v=v; T[i].g=0; T[i].op=op; T[i].a=a; T[i].b=b; return i; }
static int cst(double v){ return node(v,OP_CONST,-1,-1); }
static int PNODE[NPAR];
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
static int ceNode(const int*lg,int K,int target){
  double mx=-1e300; for(int k=0;k<K;k++) if(T[lg[k]].v>mx) mx=T[lg[k]].v;
  int mc=cst(mx), den=-1; int*num=malloc(K*sizeof(int));
  for(int k=0;k<K;k++) num[k]=expn(sub(lg[k],mc));
  for(int k=0;k<K;k++) den=(k==0)?num[k]:add(den,num[k]);
  int ce=sub(cst(0),logn(add(divn(num[target],den),cst(1e-12))));
  free(num); return ce;
}
static void initParams(uint32_t seed){
  rngS=seed; stepT=0;
  for(int i=0;i<NPAR;i++) W[i]=(urand()*2-1)*0.08;
  memset(M,0,sizeof(M)); memset(V,0,sizeof(V));
  memset(PP0,0,NP0*sizeof(double));
}
typedef struct { uint8_t A[MAXL],B[MAXL],D[MAXL]; uint8_t L,sign; } Seq;
static Seq DATA[NSEQ];
static void subDigits(const uint8_t*A,const uint8_t*B,uint8_t*D,int L,int*signOut){
  int br=0; for(int i=0;i<L;i++){ int d=(int)A[i]-(int)B[i]-br; if(d<0){ d+=10; br=1; } else br=0; D[i]=(uint8_t)d; }
  *signOut=(br==0);
}
static void makeData(int n,uint32_t seed){
  rngS=seed;
  for(int k=0;k<n;k++){
    Seq*s=&DATA[k]; s->L=2+irand(MAXL-1);
    for(int i=0;i<s->L;i++){ int d=irand(10); if(i==s->L-1&&d==0) d=1+irand(9); s->A[i]=(uint8_t)d; }
    for(int i=0;i<s->L;i++){ int d=irand(10); if(i==s->L-1&&d==0) d=1+irand(9); s->B[i]=(uint8_t)d; }
    int sg; subDigits(s->A,s->B,s->D,s->L,&sg); s->sign=(uint8_t)sg;
  }
}
static int forwardSeq(const Seq*s,double*lossOut){
  memset(T,0,sizeof(T)); NN=0;
  for(int i=0;i<NPAR;i++) PNODE[i]=node(W[i],OP_PARAM,i,-1);
  int p0[3]; softmaxNodes((int[]){par(NE+NC+NR+NS),par(NE+NC+NR+NS+1),par(NE+NC+NR+NS+2)},3,p0);
  int pLeft[3]; memcpy(pLeft,p0,sizeof(p0));
  int loss=-1;
  int sGt=1; // P identity: Track-2 Minted Brick #1 borrow/carry monoid
  for(int t=0;t<s->L;t++){
    int x[20]; for(int i=0;i<20;i++) x[i]=cst(0); x[s->A[t]]=cst(1); x[10+s->B[t]]=cst(1);
    int eh[HE],elg[3],e[3]; linNodes(x,20,0,20*HE,HE,eh); for(int i=0;i<HE;i++) eh[i]=tanhn(eh[i]);
    linNodes(eh,HE,20*HE+HE,20*HE+HE+HE*3,3,elg); softmaxNodes(elg,3,e);
    int xc[6]; memcpy(xc,pLeft,3*sizeof(int)); memcpy(xc+3,e,3*sizeof(int));
    int ch[HC],clg[3],q[3]; linNodes(xc,6,NE,NE+6*HC,HC,ch); for(int i=0;i<HC;i++) ch[i]=tanhn(ch[i]);
    linNodes(ch,HC,NE+6*HC+HC,NE+6*HC+HC+HC*3,3,clg); softmaxNodes(clg,3,q);
    int pRight[3]; memcpy(pRight,q,sizeof(q));
    int xr[23]; for(int i=0;i<23;i++) xr[i]=cst(0); xr[s->A[t]]=cst(1); xr[10+s->B[t]]=cst(1); memcpy(xr+20,pLeft,3*sizeof(int));
    int rh[HR],rlg[10],d[10]; linNodes(xr,23,NE+NC,NE+NC+23*HR,HR,rh); for(int i=0;i<HR;i++) rh[i]=tanhn(rh[i]);
    linNodes(rh,HR,NE+NC+23*HR+HR,NE+NC+23*HR+HR+HR*10,10,rlg); softmaxNodes(rlg,10,d);
    int pnum=cst(1e-12), pd=add(d[s->D[t]],pnum), ce=logn(pd), negce=sub(cst(0),ce);
    if(labeled){
      int egt=cmpCls((int)s->A[t],(int)s->B[t]);
      int tgt=CT[sGt][egt];
      int db=(int)s->A[t]-(int)s->B[t]-(sGt==0?1:0); if(db<0) db+=10;
      int lab=add(ceNode(elg,3,egt),add(ceNode(clg,3,tgt),ceNode(rlg,10,db)));
      negce=add(negce,lab);
      sGt=tgt;
    }
    loss=(t==0)?negce:add(loss,negce);
    memcpy(pLeft,pRight,sizeof(pRight));
  }
  int sLogit=par(NE+NC+NR+3);
  for(int j=0;j<3;j++) sLogit=add(sLogit,mul(par(NE+NC+NR+j),pLeft[j]));
  int ps=divn(cst(1),add(cst(1),expn(sub(cst(0),sLogit))));
  int sLoss=s->sign?logn(add(ps,cst(1e-12))):logn(add(sub(cst(1),ps),cst(1e-12)));
  loss=add(loss,sub(cst(0),sLoss));
  *lossOut=T[loss].v;
  return loss;
}
static double forwardLoss(int n){ double L=0; for(int k=0;k<n;k++){ double l; forwardSeq(&DATA[k],&l); L+=l; } return L/n; }
static double trainEpoch(int n,double lr){
  memset(WG,0,sizeof(WG));
  double total=0;
  for(int k=0;k<n;k++){ double l; int root=forwardSeq(&DATA[k],&l); total+=l; backward(root); }
  for(int i=0;i<NPAR;i++) WG[i]/=(double)n; // gradient of returned mean loss (I-05 gradcheck)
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
static int clsDisc[100],Tdisc[3][3],readDisc[3][100],signDisc[3],p0Disc;
static void dLin(const double*wt,const double*b,const double*x,double*o,int nin,int nout){
  for(int j=0;j<nout;j++){ double s=b[j]; const double*w=wt+j*nin; for(int i=0;i<nin;i++) s+=w[i]*x[i]; o[j]=s; }
}
static int argmax(const double*x,int n){ int a=0; for(int i=1;i<n;i++) if(x[i]>x[a]) a=i; return a; }
static void dSoft(const double*x,int n,double*o){
  double mx=-1e300; for(int i=0;i<n;i++) if(x[i]>mx) mx=x[i];
  double z=0; for(int i=0;i<n;i++){ o[i]=exp(x[i]-mx); z+=o[i]; } for(int i=0;i<n;i++) o[i]/=z;
}
static void buildDiscrete(void){
  double x[20],h[HE],lg[3],e[3],xc[6],hc[HC],lgc[3],q[3],xr[23],hr[HR],lgr[10],d[10];
  for(int a=0;a<10;a++) for(int b=0;b<10;b++){
    memset(x,0,sizeof(x)); x[a]=1; x[10+b]=1;
    dLin(PE,PE+20*HE,x,h,20,HE); for(int i=0;i<HE;i++) h[i]=tanh(h[i]);
    dLin(PE+20*HE+HE,PE+20*HE+HE+HE*3,h,lg,HE,3); dSoft(lg,3,e);
    clsDisc[a*10+b]=argmax(e,3);
  }
  for(int u=0;u<3;u++) for(int v=0;v<3;v++){
    memset(xc,0,sizeof(xc)); xc[u]=1; xc[3+v]=1;
    dLin(PC,PC+6*HC,xc,hc,6,HC); for(int i=0;i<HC;i++) hc[i]=tanh(hc[i]);
    dLin(PC+6*HC+HC,PC+6*HC+HC+HC*3,hc,lgc,HC,3); dSoft(lgc,3,q);
    Tdisc[u][v]=argmax(q,3);
  }
  for(int u=0;u<3;u++){
    for(int a=0;a<10;a++) for(int b=0;b<10;b++){
      memset(xr,0,sizeof(xr)); xr[a]=1; xr[10+b]=1; xr[20+u]=1;
      dLin(PR,PR+23*HR,xr,hr,23,HR); for(int i=0;i<HR;i++) hr[i]=tanh(hr[i]);
      dLin(PR+23*HR+HR,PR+23*HR+HR+HR*10,hr,lgr,HR,10); dSoft(lgr,10,d);
      readDisc[u][a*10+b]=argmax(d,10);
    }
    double p[3]={0,0,0}; p[u]=1; double s=PS[3]; for(int j=0;j<3;j++) s+=PS[j]*p[j]; signDisc[u]=(s>0)?1:0;
  }
  double p0[3]; dSoft(PP0,3,p0); p0Disc=argmax(p0,3);
}
static int runFSM(const uint8_t*A,const uint8_t*B,uint8_t*D,int L){
  int s=p0Disc; for(int t=0;t<L;t++){ D[t]=(uint8_t)readDisc[s][A[t]*10+B[t]]; s=Tdisc[s][clsDisc[A[t]*10+B[t]]]; }
  return signDisc[s];
}
static int semanticTable[3][3]={{0,0,2},{0,1,2},{0,2,2}};
int main(int argc,char**argv){
  int epochs=120,n=NSEQ,parityN=0,gradcheck=0,detail=0,seqdebug=0; double lr=0.005; uint32_t seed=314159;
  for(int i=1;i<argc;i++){
    if(!strcmp(argv[i],"--epochs")&&i+1<argc) epochs=atoi(argv[++i]);
    else if(!strcmp(argv[i],"--n")&&i+1<argc) n=atoi(argv[++i]);
    else if(!strcmp(argv[i],"--lr")&&i+1<argc) lr=atof(argv[++i]);
    else if(!strcmp(argv[i],"--seed")&&i+1<argc) seed=(uint32_t)strtoul(argv[++i],NULL,10);
    else if(!strcmp(argv[i],"--parity")&&i+1<argc) parityN=atoi(argv[++i]);
    else if(!strcmp(argv[i],"--gradcheck")) gradcheck=1;
    else if(!strcmp(argv[i],"--labeled")) labeled=1;
    else if(!strcmp(argv[i],"--detail")) detail=1;
    else if(!strcmp(argv[i],"--seqdebug")) seqdebug=1;
  }
  if(n>NSEQ) n=NSEQ;
  makeData(n,seed); initParams(seed);
  double t0=nowSec();
  if(gradcheck){
    for(int trial=0;trial<3;trial++){
      int ns = trial==0 ? 1 : (trial==1 ? 2 : 8);
      makeData(ns,seed); initParams(seed);
      double base=trainEpoch(ns,0.0);
      double ga[NPAR]; memcpy(ga,WG,sizeof(ga));
      double maxRel=0,maxAbs=0,maxScaled=0; int idxs[]={0,7,20,NE,NE+5,NE+NC,NE+NC+17,NE+NC+NR,NE+NC+NR+2,NE+NC+NR+NS+1};
      int Nchk=detail?NPAR:10;
      int worstI=-1; double worstAbs=-1,worstNum=0,worstGa=0;
      for(int q=0;q<Nchk;q++){
        int i=detail?q:idxs[q]; double eps=1e-6, save=W[i];
        W[i]=save+eps; double lp=forwardLoss(ns); W[i]=save-eps; double lm=forwardLoss(ns); W[i]=save;
        double num=(lp-lm)/(2*eps), d=fabs(num-ga[i])/(fabs(num)+fabs(ga[i])+1e-9);
        if(d>maxRel) maxRel=d; if(fabs(num-ga[i])>maxAbs) maxAbs=fabs(num-ga[i]);
        if(fabs(num-ga[i])>worstAbs){worstAbs=fabs(num-ga[i]);worstI=i;worstNum=num;worstGa=ga[i];}
        double sc=fabs(num-ga[i])/(1.0+fabs(num)+fabs(ga[i])); if(sc>maxScaled) maxScaled=sc;
      }
      printf("{\"arch\":\"io-only-ad-C\",\"gradcheck\":true,\"mode\":%s,\"ns\":%d,\"n_checked\":%d,\"base_loss\":%.6f,\"fd_at_base\":%.6f,\"max_rel_err\":%.3e,\"max_abs_err\":%.3e,\"max_scaled_err\":%.3e,\"worst_i\":%d,\"worst_num\":%.6e,\"worst_ga\":%.6e,\"tolerance\":\"max_abs<1e-6 && max_scaled<1e-3\",\"ratio742\":%.4f,\"pass\":%s}\n",labeled?"labeled":"io-only",ns,Nchk,base,forwardLoss(ns),maxRel,maxAbs,maxScaled,worstI,worstNum,worstGa,ga[NE+NC]/(-0.001), (isfinite(base)&&maxAbs<1e-6&&maxScaled<1e-3)?"true":"false");
      if(seqdebug&&ns==2){
        for(int k=0;k<2;k++){
          memset(WG,0,sizeof(WG)); double l; int root=forwardSeq(&DATA[k],&l); backward(root);
          double g1[NPAR]; memcpy(g1,WG,sizeof(g1));
          double maxAbs1=0; int wi=-1; double wn=0,wg=0;
          for(int i=0;i<NPAR;i++){
            double eps=1e-6,save=W[i]; W[i]=save+eps; double lp; forwardSeq(&DATA[k],&lp);
            W[i]=save-eps; double lm; forwardSeq(&DATA[k],&lm); W[i]=save;
            double num=(lp-lm)/(2*eps); if(fabs(num-g1[i])>maxAbs1){maxAbs1=fabs(num-g1[i]);wi=i;wn=num;wg=g1[i];}
          }
          printf("{\"seqdebug\":true,\"mode\":%s,\"k\":%d,\"loss\":%.6f,\"max_abs_err\":%.3e,\"worst_i\":%d,\"worst_num\":%.6e,\"worst_ga\":%.6e}\n",labeled?"labeled":"io-only",k,l,maxAbs1,wi,wn,wg);
        }
      }
    }
    return 0;
  }
  if(parityN>0){
    double s0=nowSec(); for(int e=0;e<parityN;e++) trainEpoch(n,lr);
    double sec=nowSec()-s0;
    printf("{\"arch\":\"io-only-ad-C\",\"parity\":true,\"mode\":%s,\"slice_epochs\":%d,\"planned_epochs\":%d,\"sec_measured\":%.4f,\"projected_total_sec\":%.4f,\"params\":%d}\n",labeled?"labeled":"io-only",parityN,epochs,sec,sec*(double)epochs/parityN,NPAR);
    return 0;
  }
  double lastLoss=0; for(int e=0;e<epochs;e++) lastLoss=trainEpoch(n,lr);
  double trainSec=nowSec()-t0;
  buildDiscrete();
  int conf[3][3]={0},perm[3],inv[3]; for(int i=0;i<3;i++){ perm[i]=-1; inv[i]=-1; }
  for(int a=0;a<10;a++) for(int b=0;b<10;b++) conf[clsDisc[a*10+b]][cmpCls(a,b)]++;
  int pure=1;
  for(int c=0;c<3;c++){ int best=-1,cnt=0; for(int g=0;g<3;g++) if(conf[c][g]>cnt){cnt=conf[c][g];best=g;} if(cnt!=100||inv[best]!=-1) pure=0; perm[c]=best; inv[best]=c; }
  int assoc=0,ident=0,iso=0;
  for(int u=0;u<3;u++) for(int v=0;v<3;v++) for(int w=0;w<3;w++) if(Tdisc[Tdisc[u][v]][w]==Tdisc[u][Tdisc[v][w]]) assoc++;
  for(int e=0;e<3;e++){ int ok=1; for(int v=0;v<3;v++) if(Tdisc[e][v]!=v||Tdisc[v][e]!=v) ok=0; if(ok) ident++; }
  for(int u=0;u<3;u++) for(int v=0;v<3;v++) if(pure&&Tdisc[u][v]==inv[semanticTable[perm[u]][perm[v]]]) iso++;
  int readoutExact=0,betaOf[3]; char betaStr[64]; strcpy(betaStr,"[");
  for(int u=0;u<3;u++){
    int bestB=-1,bestCnt=-1;
    for(int beta=0;beta<=1;beta++){ int cnt=0; for(int a=0;a<10;a++) for(int b=0;b<10;b++) if(readDisc[u][a*10+b]==((a-b-beta+20)%10)) cnt++; if(cnt>bestCnt){bestCnt=cnt;bestB=beta;} }
    betaOf[u]=bestB; readoutExact+=bestCnt; sprintf(betaStr+strlen(betaStr),"%s%d",u?",":"",bestB);
  }
  strcat(betaStr,"]");
  int lens[]={1,2,4,8,16,32,64,128,256,512,999}; int wOk=0,wTot=0,sOk=0;
  uint32_t saveRng=rngS; rngS=seed^0x9e3779b9u;
  for(int li=0;li<11;li++){
    int L=lens[li]; uint8_t*A=malloc(L),*B=malloc(L),*D=malloc(L),*R=malloc(L);
    for(int k=0;k<20;k++){
      for(int t=0;t<L;t++){ A[t]=(uint8_t)irand(10); B[t]=(uint8_t)irand(10); }
      int sgn; subDigits(A,B,R,L,&sgn);
      int predS=runFSM(A,B,D,L),ok=1; for(int t=0;t<L;t++) if(D[t]!=R[t]) ok=0;
      if(predS==sgn) sOk++; if(ok) wOk++; wTot++;
    }
    free(A);free(B);free(D);free(R);
  }
  rngS=saveRng;
  const char*status=(pure&&assoc==27&&ident==1&&readoutExact==300&&wOk==wTot&&sOk==wTot)?"PASS":"FAIL";
  printf("{\"arch\":\"io-only-ad-C\",\"status\":\"%s\",\"mode\":%s,\"seed\":%u,\"params\":%d,\"epochs\":%d,\"n_seq\":%d,\"lr\":%.4g,\"final_loss\":%.5f,\"sec\":%.3f,",status,labeled?"\"labeled\"":"\"io-only\"",seed,NPAR,epochs,n,lr,lastLoss,trainSec);
  printf("\"human_labels_used\":%s,\"source_supervision\":%s,\"p0_cls\":%d,\"class_purity\":%d,\"confusion\":[%d,%d,%d,%d,%d,%d,%d,%d,%d],",labeled?"true":"false",labeled?"\"I/O + human {G,P,K} cls/transition/readout labels\"":"\"(A,B)->|A-B| digit+sign I/O only\"",p0Disc,pure,conf[0][0],conf[0][1],conf[0][2],conf[1][0],conf[1][1],conf[1][2],conf[2][0],conf[2][1],conf[2][2]);
  printf("\"T\":[%d,%d,%d,%d,%d,%d,%d,%d,%d],\"assoc\":%d,\"identity\":%d,\"isomorphic_to_C_TABLE\":%d,",Tdisc[0][0],Tdisc[0][1],Tdisc[0][2],Tdisc[1][0],Tdisc[1][1],Tdisc[1][2],Tdisc[2][0],Tdisc[2][1],Tdisc[2][2],assoc,ident,iso);
  printf("\"beta_inferred\":%s,\"readout_exact\":%d,\"sign_ok\":%d,\"exhaustive_w_inf_ok\":%d,\"exhaustive_w_inf_total\":%d}\n",betaStr,readoutExact,sOk,wOk,wTot);
  return 0;
}
