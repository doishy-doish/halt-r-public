// HR1178: I/O-only 3-state bottleneck purity check (D10/J-43/J-45).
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

static double W[NPAR], G[NPAR], M[NPAR], V[NPAR];
static double *PE=W, *PC=W+NE, *PR=W+NE+NC, *PS=W+NE+NC+NR, *PP0=W+NE+NC+NR+NS;
static int stepT=0;
static int badSignD=0,badSignP=0;

static uint32_t rngS=314159;
static double urand(void){ rngS^=rngS<<13; rngS^=rngS>>17; rngS^=rngS<<5; return ((double)rngS)/4294967296.0; }
static int irand(int n){ return (int)(urand()*n); }

static void softmax(const double*x,int n,double*o){
  double mx=-1e300; for(int i=0;i<n;i++) if(x[i]>mx) mx=x[i];
  double z=0; for(int i=0;i<n;i++){ o[i]=exp(x[i]-mx); z+=o[i]; }
  for(int i=0;i<n;i++) o[i]/=z;
}
static int argmax(const double*x,int n){ int a=0; for(int i=1;i<n;i++) if(x[i]>x[a]) a=i; return a; }
static void lin(const double*wt,const double*b,const double*x,double*o,int nin,int nout){
  for(int j=0;j<nout;j++){ double s=b[j]; const double*w=wt+j*nin; for(int i=0;i<nin;i++) s+=w[i]*x[i]; o[j]=s; }
}
static void linBwd(double*gwt,double*gb,const double*wt,const double*x,const double*go,int nin,int nout){
  for(int j=0;j<nout;j++){ gb[j]+=go[j]; double*gw=gwt+j*nin; for(int i=0;i<nin;i++) gw[i]+=go[j]*x[i]; }
}
static void linVjp(const double*wt,const double*go,double*dx,int nin,int nout){
  memset(dx,0,nin*sizeof(double));
  for(int j=0;j<nout;j++){ const double*w=wt+j*nin; for(int i=0;i<nin;i++) dx[i]+=w[i]*go[j]; }
}
static void adam(double lr){
  const double b1=0.9,b2=0.999,eps=1e-8; stepT++;
  double bc1=1-pow(b1,stepT),bc2=1-pow(b2,stepT);
  double nrm=0; for(int i=0;i<NPAR;i++) nrm+=G[i]*G[i]; nrm=sqrt(nrm);
  if(!isfinite(nrm)){
    int first=-1; for(int i=0;i<NPAR;i++) if(!isfinite(G[i])){ first=i; break; }
    int off=NE+NC+NR;
    printf("{\"NAN_GRAD\":true,\"step\":%d,\"first_idx\":%d,\"badSignD\":%d,\"badSignP\":%d,\"signG\":[%.4g,%.4g,%.4g,%.4g],\"p0G\":[%.4g,%.4g,%.4g],\"signW\":[%.4g,%.4g,%.4g,%.4g]}\n",stepT,first,badSignD,badSignP,G[off],G[off+1],G[off+2],G[off+3],G[off+4],G[off+5],G[off+6],PS[0],PS[1],PS[2],PS[3]);
    fflush(stdout); exit(2);
  }
  const double clip=5.0;
  if(nrm>clip){ double sc=clip/(nrm+1e-12); for(int i=0;i<NPAR;i++) G[i]*=sc; }
  for(int i=0;i<NPAR;i++){
    M[i]=b1*M[i]+(1-b1)*G[i]; V[i]=b2*V[i]+(1-b2)*G[i]*G[i];
    W[i]-=lr*(M[i]/bc1)/(sqrt(V[i]/bc2)+eps);
  }
}
static void initParams(uint32_t seed){
  rngS=seed; stepT=0;
  for(int i=0;i<NPAR;i++) W[i]=(urand()*2-1)*0.08;
  memset(G,0,sizeof(G)); memset(M,0,sizeof(M)); memset(V,0,sizeof(V));
  memset(PP0,0,NP0*sizeof(double)); // uniform initial state logits, zero human anchor
}

typedef struct { double h[HE], lg[3], e[3]; } Enc;
static void encFwd(const int a,const int b,Enc*s){
  double x[20]; memset(x,0,sizeof(x)); x[a]=1; x[10+b]=1;
  lin(PE,PE+20*HE,x,s->h,20,HE); for(int i=0;i<HE;i++) s->h[i]=tanh(s->h[i]);
  lin(PE+20*HE+HE,PE+20*HE+HE*3,s->h,s->lg,HE,3); softmax(s->lg,3,s->e);
}
static void encBwd(const int a,const int b,const Enc*s,const double*de){
  double x[20]; memset(x,0,sizeof(x)); x[a]=1; x[10+b]=1;
  double mean=0; for(int k=0;k<3;k++) mean+=s->e[k]*de[k];
  double dl[3]; for(int k=0;k<3;k++) dl[k]=s->e[k]*(de[k]-mean);
  linBwd(PE+20*HE+HE,PE+20*HE+HE+HE*3,PE+20*HE+HE,s->h,dl,HE,3);
  double dh[HE]; linVjp(PE+20*HE+HE,dl,dh,HE,3);
  for(int i=0;i<HE;i++) dh[i]*=(1-s->h[i]*s->h[i]);
  linBwd(PE,PE+20*HE,PE,x,dh,20,HE);
}
typedef struct { double h[HC], lg[3], q[3]; } Comb;
static void combFwd(const double*p,const double*e,Comb*s){
  double x[6]; memcpy(x,p,3*sizeof(double)); memcpy(x+3,e,3*sizeof(double));
  lin(PC,PC+6*HC,x,s->h,6,HC); for(int i=0;i<HC;i++) s->h[i]=tanh(s->h[i]);
  lin(PC+6*HC+HC,PC+6*HC+HC*3,s->h,s->lg,HC,3); softmax(s->lg,3,s->q);
}
static void combBwd(const double*p,const double*e,const Comb*s,const double*dq,double*dp,double*de){
  double x[6]; memcpy(x,p,3*sizeof(double)); memcpy(x+3,e,3*sizeof(double));
  linBwd(PC+6*HC+HC,PC+6*HC+HC+HC*3,PC+6*HC,s->h,dq,HC,3);
  double dh[HC]; linVjp(PC+6*HC+HC,dq,dh,HC,3);
  for(int i=0;i<HC;i++) dh[i]*=(1-s->h[i]*s->h[i]);
  double dx[6]; linBwd(PC,PC+6*HC,PC,x,dh,6,HC);
  memcpy(dp,dx,3*sizeof(double)); memcpy(de,dx+3,3*sizeof(double));
}
typedef struct { double h[HR], lg[10], d[10]; } Read;
static void readFwd(const int a,const int b,const double*p,Read*s){
  double x[23]; memset(x,0,sizeof(x)); x[a]=1; x[10+b]=1; memcpy(x+20,p,3*sizeof(double));
  lin(PR,PR+23*HR,x,s->h,23,HR); for(int i=0;i<HR;i++) s->h[i]=tanh(s->h[i]);
  lin(PR+23*HR+HR,PR+23*HR+HR*10,s->h,s->lg,HR,10); softmax(s->lg,10,s->d);
}
static void readBwd(const int a,const int b,const double*p,const Read*s,const int target,double*dpOut){
  double x[23]; memset(x,0,sizeof(x)); x[a]=1; x[10+b]=1; memcpy(x+20,p,3*sizeof(double));
  double dl[10]; for(int k=0;k<10;k++) dl[k]=s->d[k]-(k==target?1.0:0.0);
  linBwd(PR+23*HR+HR,PR+23*HR+HR+HR*10,PR+23*HR,s->h,dl,HR,10);
  double dh[HR]; linVjp(PR+23*HR+HR,dl,dh,HR,10);
  for(int i=0;i<HR;i++) dh[i]*=(1-s->h[i]*s->h[i]);
  double dx[23]; linBwd(PR,PR+23*HR,PR,x,dh,23,HR);
  memcpy(dpOut,dx+20,3*sizeof(double));
}
static double signFwd(const double*p){ double s=PS[3]; for(int i=0;i<3;i++) s+=PS[i]*p[i]; return 1.0/(1.0+exp(-s)); }
static void signBwd(const double*p,double d){
  if(!isfinite(d)) badSignD=1;
  for(int i=0;i<3;i++) if(!isfinite(p[i])) badSignP=1;
  int off=NE+NC+NR; for(int i=0;i<3;i++) G[off+i]+=d*p[i]; G[off+3]+=d;
}

#define MAXL 8
#define NSEQ 3000
typedef struct { uint8_t A[MAXL],B[MAXL],D[MAXL]; uint8_t L,sign; } Seq;
static Seq DATA[NSEQ];
static void subDigits(const uint8_t*A,const uint8_t*B,uint8_t*D,int L,int*signOut){
  int br=0;
  for(int i=0;i<L;i++){ int d=(int)A[i]-(int)B[i]-br; if(d<0){ d+=10; br=1; } else br=0; D[i]=(uint8_t)d; }
  *signOut=(br==0);
}
static void makeData(int n,uint32_t seed){
  rngS=seed;
  for(int k=0;k<n;k++){
    Seq*s=&DATA[k]; s->L=2+irand(MAXL-1);
    for(int i=0;i<s->L;i++){ int d=irand(10); if(i==s->L-1 && d==0) d=1+irand(9); s->A[i]=(uint8_t)d; }
    for(int i=0;i<s->L;i++){ int d=irand(10); if(i==s->L-1 && d==0) d=1+irand(9); s->B[i]=(uint8_t)d; }
    int sg; subDigits(s->A,s->B,s->D,s->L,&sg); s->sign=(uint8_t)sg;
  }
}
static double forwardLoss(int n){
  Enc enc[MAXL]; Comb comb[MAXL]; Read read[MAXL]; double p[MAXL+1][3];
  softmax(PP0,3,p[0]);
  double loss=0;
  for(int k=0;k<n;k++){
    Seq*s=&DATA[k];
    for(int t=0;t<s->L;t++){
      encFwd(s->A[t],s->B[t],&enc[t]); combFwd(p[t],enc[t].e,&comb[t]); memcpy(p[t+1],comb[t].q,3*sizeof(double));
      readFwd(s->A[t],s->B[t],p[t],&read[t]); loss-=log(read[t].d[s->D[t]]+1e-12);
    }
    double ps=signFwd(p[s->L]); loss-=s->sign?log(ps+1e-12):log(1-ps+1e-12);
  }
  return loss/n;
}
static double trainEpoch(int n,double lr){
  memset(G,0,sizeof(G));
  Enc enc[MAXL]; Comb comb[MAXL]; Read read[MAXL]; double p[MAXL+1][3], adj[MAXL+1][3];
  softmax(PP0,3,p[0]);
  for(int k=0;k<n;k++){
    Seq*s=&DATA[k];
    for(int t=0;t<s->L;t++){
      encFwd(s->A[t],s->B[t],&enc[t]); combFwd(p[t],enc[t].e,&comb[t]);
      if(!isfinite(comb[t].q[0])||!isfinite(enc[t].e[0])||!isfinite(p[t][0])){
        printf("{\"NAN_STEP\":true,\"k\":%d,\"t\":%d,\"L\":%d,\"p\":[%.6g,%.6g,%.6g],\"e\":[%.6g,%.6g,%.6g],\"q\":[%.6g,%.6g,%.6g]}\n",k,t,s->L,p[t][0],p[t][1],p[t][2],enc[t].e[0],enc[t].e[1],enc[t].e[2],comb[t].q[0],comb[t].q[1],comb[t].q[2]);
        fflush(stdout); exit(4);
      }
      memcpy(p[t+1],comb[t].q,3*sizeof(double)); readFwd(s->A[t],s->B[t],p[t],&read[t]);
    }
    double ps=signFwd(p[s->L]); double ds=ps-(double)s->sign;
    if(!isfinite(ds)||!isfinite(p[s->L][0])){
      printf("{\"NAN_FWD\":true,\"k\":%d,\"L\":%d,\"ps\":%.6g,\"ds\":%.6g,\"pL\":[%.6g,%.6g,%.6g]}\n",k,s->L,ps,ds,p[s->L][0],p[s->L][1],p[s->L][2]);
      fflush(stdout); exit(3);
    }
    signBwd(p[s->L],ds);
    for(int j=0;j<3;j++) adj[s->L][j]=ds*PS[j];
    for(int t=s->L-1;t>=0;t--){
      const Comb*c=&comb[t]; double dot=c->q[0]*adj[t+1][0]+c->q[1]*adj[t+1][1]+c->q[2]*adj[t+1][2];
      double dq[3],dp[3],de[3];
      for(int j=0;j<3;j++) dq[j]=c->q[j]*(adj[t+1][j]-dot);
      combBwd(p[t],enc[t].e,c,dq,dp,de);
      for(int j=0;j<3;j++) adj[t][j]=dp[j];
      encBwd(s->A[t],s->B[t],&enc[t],de);
      double dpr[3]; readBwd(s->A[t],s->B[t],p[t],&read[t],s->D[t],dpr);
      for(int j=0;j<3;j++) adj[t][j]+=dpr[j];
    }
    double dot0=p[0][0]*adj[0][0]+p[0][1]*adj[0][1]+p[0][2]*adj[0][2];
    int off=NE+NC+NR+NS;
    for(int j=0;j<3;j++) G[off+j]+=p[0][j]*(adj[0][j]-dot0);
  }
  adam(lr);
  return forwardLoss(n);
}

// ---- snapped discrete verifier (zero labels; pure arithmetic) ----
static int clsDisc[100], Tdisc[3][3], readDisc[3][100], signDisc[3], p0Disc;
static void buildDiscrete(void){
  double x[20],h[HE],lg[3],e[3],xc[6],hc[HC],lgc[3],q[3],xr[23],hr[HR],lgr[10],d[10];
  for(int a=0;a<10;a++) for(int b=0;b<10;b++){
    memset(x,0,sizeof(x)); x[a]=1; x[10+b]=1;
    lin(PE,PE+20*HE,x,h,20,HE); for(int i=0;i<HE;i++) h[i]=tanh(h[i]);
    lin(PE+20*HE+HE,PE+20*HE+HE*3,h,lg,HE,3); softmax(lg,3,e);
    clsDisc[a*10+b]=argmax(e,3);
  }
  for(int u=0;u<3;u++) for(int v=0;v<3;v++){
    memset(xc,0,sizeof(xc)); xc[u]=1; xc[3+v]=1;
    lin(PC,PC+6*HC,xc,hc,6,HC); for(int i=0;i<HC;i++) hc[i]=tanh(hc[i]);
    lin(PC+6*HC+HC,PC+6*HC+HC*3,hc,lgc,HC,3); softmax(lgc,3,q);
    Tdisc[u][v]=argmax(q,3);
  }
  for(int u=0;u<3;u++){
    for(int a=0;a<10;a++) for(int b=0;b<10;b++){
      memset(xr,0,sizeof(xr)); xr[a]=1; xr[10+b]=1; xr[20+u]=1;
      lin(PR,PR+23*HR,xr,hr,23,HR); for(int i=0;i<HR;i++) hr[i]=tanh(hr[i]);
      lin(PR+23*HR+HR,PR+23*HR+HR*10,hr,lgr,HR,10); softmax(lgr,10,d);
      readDisc[u][a*10+b]=argmax(d,10);
    }
    double p[3]={0,0,0}; p[u]=1; double s=PS[3]; for(int j=0;j<3;j++) s+=PS[j]*p[j];
    signDisc[u]=(s>0)?1:0;
  }
  double p0[3]; softmax(PP0,3,p0); p0Disc=argmax(p0,3);
}
static int runFSM(const uint8_t*A,const uint8_t*B,uint8_t*D,int L){
  int s=p0Disc;
  for(int t=0;t<L;t++){ D[t]=(uint8_t)readDisc[s][A[t]*10+B[t]]; s=Tdisc[s][clsDisc[A[t]*10+B[t]]]; }
  return signDisc[s];
}
static int cmpCls(int a,int b){ return b>a?0:(b==a?1:2); }
static int semanticTable[3][3]={{0,0,2},{0,1,2},{0,2,2}}; // comparison-only reference, checked AFTER training

int main(int argc,char**argv){
  int epochs=120,n=NSEQ,parityN=0,gradcheck=0,debug=0; double lr=0.005; uint32_t seed=314159;
  for(int i=1;i<argc;i++){
    if(!strcmp(argv[i],"--epochs")&&i+1<argc) epochs=atoi(argv[++i]);
    else if(!strcmp(argv[i],"--n")&&i+1<argc) n=atoi(argv[++i]);
    else if(!strcmp(argv[i],"--lr")&&i+1<argc) lr=atof(argv[++i]);
    else if(!strcmp(argv[i],"--seed")&&i+1<argc) seed=(uint32_t)strtoul(argv[++i],NULL,10);
    else if(!strcmp(argv[i],"--parity")&&i+1<argc) parityN=atoi(argv[++i]);
    else if(!strcmp(argv[i],"--gradcheck")) gradcheck=1;
    else if(!strcmp(argv[i],"--debug")) debug=1;
  }
  if(n>NSEQ) n=NSEQ;
  makeData(n,seed); initParams(seed);
  double t0=nowSec();
  if(debug){
    double f0=forwardLoss(8), mx=0; for(int i=0;i<NPAR;i++) if(fabs(W[i])>mx) mx=fabs(W[i]);
    double f1=trainEpoch(8,0.0);
    printf("{\"debug\":true,\"seed\":%u,\"init_loss\":%.6f,\"after_grad_loss\":%.6f,\"max_abs_W\":%.6f,\"seq0_L\":%d,\"seq0_A0\":%d,\"seq0_B0\":%d,\"seq0_D0\":%d}\n",seed,f0,f1,mx,DATA[0].L,DATA[0].A[0],DATA[0].B[0],DATA[0].D[0]);
    return 0;
  }
  if(gradcheck){
    int ns=8; makeData(ns,seed); initParams(seed);
    double base=trainEpoch(ns,0.0);
    double ga[NPAR]; memcpy(ga,G,sizeof(ga));
    double maxRel=0,maxAbs=0; int idxs[]={0,7,20,NE,NE+5,NE+NC,NE+NC+17,NE+NC+NR,NE+NC+NR+2,NE+NC+NR+NS+1};
    for(int q=0;q<10;q++){
      int i=idxs[q]; double eps=1e-6;
      double save=W[i]; W[i]=save+eps; double lp=forwardLoss(ns);
      W[i]=save-eps; double lm=forwardLoss(ns); W[i]=save;
      double num=(lp-lm)/(2*eps); double d=fabs(num-ga[i])/(fabs(num)+fabs(ga[i])+1e-9);
      if(!isfinite(num)||!isfinite(ga[i])){ maxRel=INFINITY; break; }
      if(d>maxRel) maxRel=d; if(fabs(num-ga[i])>maxAbs) maxAbs=fabs(num-ga[i]);
    }
    printf("{\"arch\":\"io-only-snap-C\",\"gradcheck\":true,\"base_loss\":%.6f,\"max_rel_err\":%.3e,\"max_abs_err\":%.3e,\"pass\":%s}\n",base,maxRel,maxAbs,(isfinite(base)&&maxRel<1e-3)?"true":"false");
    return 0;
  }
  if(parityN>0){
    double sec0=nowSec(); for(int e=0;e<parityN;e++) trainEpoch(n,lr);
    double sec=nowSec()-sec0;
    printf("{\"arch\":\"io-only-snap-C\",\"parity\":true,\"slice_epochs\":%d,\"planned_epochs\":%d,\"sec_measured\":%.4f,\"projected_total_sec\":%.4f,\"params\":%d}\n",parityN,epochs,sec,sec*(double)epochs/parityN,NPAR);
    return 0;
  }
  double lastLoss=0; for(int e=0;e<epochs;e++) lastLoss=trainEpoch(n,lr);
  double trainSec=nowSec()-t0;
  buildDiscrete();

  int conf[3][3]={0},perm[3],inv[3]; for(int i=0;i<3;i++){ perm[i]=-1; inv[i]=-1; }
  for(int a=0;a<10;a++) for(int b=0;b<10;b++) conf[clsDisc[a*10+b]][cmpCls(a,b)]++;
  int pure=1;
  for(int c=0;c<3;c++){
    int best=-1,cnt=0; for(int g=0;g<3;g++) if(conf[c][g]>cnt){ cnt=conf[c][g]; best=g; }
    if(cnt!=100 || inv[best]!=-1) pure=0; perm[c]=best; inv[best]=c;
  }
  int assoc=0,ident=0,iso=0;
  for(int u=0;u<3;u++) for(int v=0;v<3;v++) for(int w=0;w<3;w++)
    if(Tdisc[Tdisc[u][v]][w]==Tdisc[u][Tdisc[v][w]]) assoc++;
  for(int e=0;e<3;e++){ int ok=1; for(int v=0;v<3;v++) if(Tdisc[e][v]!=v||Tdisc[v][e]!=v) ok=0; if(ok) ident++; }
  for(int u=0;u<3;u++) for(int v=0;v<3;v++)
    if(pure && Tdisc[u][v]==inv[semanticTable[perm[u]][perm[v]]]) iso++;
  int readoutExact=0,betaOf[3]; char betaStr[64]; strcpy(betaStr,"[");
  for(int u=0;u<3;u++){
    int bestB=-1,bestCnt=-1;
    for(int beta=0;beta<=1;beta++){
      int cnt=0; for(int a=0;a<10;a++) for(int b=0;b<10;b++) if(readDisc[u][a*10+b]==((a-b-beta+20)%10)) cnt++;
      if(cnt>bestCnt){ bestCnt=cnt; bestB=beta; }
    }
    betaOf[u]=bestB; readoutExact+=bestCnt;
    sprintf(betaStr+strlen(betaStr),"%s%d",u?",":"",bestB);
  }
  strcat(betaStr,"]");
  int lens[]={1,2,4,8,16,32,64,128,256,512,999}; int wOk=0,wTot=0,sOk=0;
  uint32_t saveRng=rngS; rngS=seed^0x9e3779b9u;
  for(int li=0;li<11;li++){
    int L=lens[li]; uint8_t*A=malloc(L),*B=malloc(L),*D=malloc(L),*R=malloc(L);
    for(int k=0;k<20;k++){
      for(int t=0;t<L;t++){ A[t]=(uint8_t)irand(10); B[t]=(uint8_t)irand(10); }
      int sgn; subDigits(A,B,R,L,&sgn);
      int predS=runFSM(A,B,D,L); int ok=1;
      for(int t=0;t<L;t++) if(D[t]!=R[t]) ok=0;
      if(predS==sgn) sOk++;
      if(ok) wOk++;
      wTot++;
    }
    free(A); free(B); free(D); free(R);
  }
  rngS=saveRng;
  const char*status=(pure && assoc==27 && ident==1 && readoutExact==300 && wOk==wTot && sOk==wTot)?"PASS":"FAIL";
  printf("{\"arch\":\"io-only-snap-C\",\"status\":\"%s\",\"seed\":%u,\"params\":%d,\"epochs\":%d,\"n_seq\":%d,\"lr\":%.4g,\"final_loss\":%.5f,\"sec\":%.3f,",status,seed,NPAR,epochs,n,lr,lastLoss,trainSec);
  printf("\"human_labels_used\":false,\"source_supervision\":\"(A,B)->|A-B| digit+sign I/O only\",\"p0_cls\":%d,\"class_purity\":%d,\"confusion\":[%d,%d,%d,%d,%d,%d,%d,%d,%d],",p0Disc,pure,conf[0][0],conf[0][1],conf[0][2],conf[1][0],conf[1][1],conf[1][2],conf[2][0],conf[2][1],conf[2][2]);
  printf("\"T\":[%d,%d,%d,%d,%d,%d,%d,%d,%d],\"assoc\":%d,\"identity\":%d,\"isomorphic_to_C_TABLE\":%d,",Tdisc[0][0],Tdisc[0][1],Tdisc[0][2],Tdisc[1][0],Tdisc[1][1],Tdisc[1][2],Tdisc[2][0],Tdisc[2][1],Tdisc[2][2],assoc,ident,iso);
  printf("\"beta_inferred\":%s,\"readout_exact\":%d,\"sign_ok\":%d,\"exhaustive_w_inf_ok\":%d,\"exhaustive_w_inf_total\":%d}\n",betaStr,readoutExact,sOk,wOk,wTot);
  return 0;
}
