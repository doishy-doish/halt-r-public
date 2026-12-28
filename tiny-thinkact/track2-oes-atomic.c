#define _POSIX_C_SOURCE 199309L
// HR1183 Shot 2: GENUINE Stage-3 compositional OES + E-graph from ATOMIC primitives ONLY.
// Zero pre-baked macros: no in_window, no k+(r-delta), no if-then-else-call_brick template.
// Value atoms {r,k,delta,m,la,lb,0,1} + {+,-,*,min,max}; bool {<,<=,==,&&,||,!};
// tape {read_ctrl(idx),read_a(idx),read_b(idx),call_brick()}; program = if(cond,T,E).
// D-LOCK distractors: la,lb,*,min,max,==,||,!,read_a,read_b,0,1.
// Declared bounds: value AST <=2 operator nodes, bool AST <=4 operator nodes, W<=8 witness table.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>

#define MAXL 8
#define NR 1878
#define NW ((NR+31)/32)
#define CALL_BRICK (2*MAXL)
#define PROBE 32

typedef struct { int r,k,delta,m,la,lb,src; } Ctx;
static Ctx RCtx[NR]; static int16_t WANT[NR]; static int NRows=0;
static double nowSec(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); return ts.tv_sec+ts.tv_nsec*1e-9; }

static int progCount(int src,int k,int m,int delta,int la,int lb){
  int L=la>lb?la:lb, slen=src==0?la:lb;
  return (delta>=0 && delta+m<=L && k+m<=slen)?1:0;
}
static int exactPtr(int src,int k,int m,int delta,int la,int lb,int r){
  int j=r-delta; if(j>=0&&j<m){int len=src==0?la:lb; if(k+j<len) return src*MAXL+k+j;}
  return CALL_BRICK;
}
static void buildWitness(void){
  const int WIT[8][4]={{0,1,2,1},{1,2,2,2},{0,3,2,0},{1,0,2,3},{0,2,1,4},{1,4,2,1},{0,0,2,2},{1,1,1,5}};
  for(int w=0;w<8;w++)for(int la=1;la<=MAXL;la++)for(int lb=1;lb<=MAXL;lb++){
    int src=WIT[w][0],k=WIT[w][1],m=WIT[w][2],delta=WIT[w][3];
    if(la==lb||!progCount(src,k,m,delta,la,lb))continue;
    int L=la>lb?la:lb;
    for(int r=0;r<L;r++){
      if(NRows>=NR){fprintf(stderr,"witness overflow\n");exit(9);}
      RCtx[NRows]=(Ctx){r,k,delta,m,la,lb,src};
      WANT[NRows]=(int16_t)exactPtr(src,k,m,delta,la,lb,r); NRows++;
    }
  }
  if(NRows!=NR){fprintf(stderr,"witness count %d != %d\n",NRows,NR);exit(9);}
}

static uint64_t hashBytes(const void*p,size_t n){
  const uint8_t*b=(const uint8_t*)p; uint64_t h=1469598103934665603ULL;
  for(size_t i=0;i<n;i++){h^=b[i];h*=1099511628211ULL;}
  return h;
}
typedef struct { uint64_t*keys; int*idx; int cap,used; } HMap;
static void hmInit(HMap*h,int cap){h->cap=1;while(h->cap<cap*4)h->cap<<=1;h->keys=calloc(h->cap,sizeof(uint64_t));h->idx=malloc(h->cap*sizeof(int));h->used=0;}
static int hmGet(HMap*h,uint64_t key){size_t p=key&(h->cap-1);while(h->keys[p]){if(h->keys[p]==key)return h->idx[p];p=(p+1)&(h->cap-1);}return -1;}
static void hmPut(HMap*h,uint64_t key,int val){if(h->used>=h->cap/2){fprintf(stderr,"HMap overflow used=%d cap=%d\n",h->used,h->cap);exit(8);}size_t p=key&(h->cap-1);while(h->keys[p]){if(h->keys[p]==key)return;p=(p+1)&(h->cap-1);}h->keys[p]=key?key:1;h->idx[p]=val;h->used++;}

typedef struct { char name[96]; uint8_t depth,ops,op; int a,b; } Val;
static Val* V=NULL; static int nV=0,capV=0; static HMap hmV;
static double evalVal(int id,const Ctx*c){
  const Val*e=&V[id];
  if(e->depth==0){
    switch(e->a){case 0:return c->r;case 1:return c->k;case 2:return c->delta;case 3:return c->m;
    case 4:return c->la;case 5:return c->lb;case 6:return 0;default:return 1;}
  }
  double x=evalVal(e->a,c), y=evalVal(e->b,c);
  switch(e->op){case 0:return x+y;case 1:return x-y;case 2:return x*y;case 3:return x<y?x:y;default:return x>y?x:y;}
}
static int addVal(const char*name,uint8_t depth,uint8_t ops,int a,int b,int op){
  int16_t sig[NR];
  if(nV>=capV){capV=capV?capV*2:4096;V=realloc(V,capV*sizeof(Val));}
  V[nV]=(Val){"",depth,ops,(uint8_t)op,a,b};
  for(int i=0;i<NR;i++) sig[i]=(int16_t)evalVal(nV,&RCtx[i]);
  uint64_t key=hashBytes(sig,NR*sizeof(int16_t)); int old=hmGet(&hmV,key);
  if(old>=0){Val*e0=&V[old];int cmp=strcmp(name,e0->name);if(ops<e0->ops||(ops==e0->ops&&cmp<0)){Val nv={0};snprintf(nv.name,sizeof(nv.name),"%s",name);nv.depth=depth;nv.ops=ops;nv.op=(uint8_t)op;nv.a=a;nv.b=b;V[old]=nv;}return old;}
  snprintf(V[nV].name,sizeof(V[nV].name),"%s",name); hmPut(&hmV,key,nV); return nV++;
}
typedef struct { char name[192]; uint8_t depth,ops,op; int a,b; uint32_t sig[NW]; } Bool;
static Bool* B=NULL; static int nB=0,capB=0; static HMap hmB;
static int evalBool(int id,const Ctx*c){
  const Bool*e=&B[id];
  if(e->depth==1){
    double x=evalVal(e->a,c), y=evalVal(e->b,c);
    if(e->op==0)return x<y; if(e->op==1)return x<=y; return x==y;
  }
  if(e->op==3)return !evalBool(e->a,c);
  int x=evalBool(e->a,c), y=evalBool(e->b,c);
  return e->op==0?(x&&y):(x||y);
}
static int addBool(const char*name,uint8_t depth,uint8_t ops,int a,int b,int op){
  uint32_t sig[NW]; memset(sig,0,sizeof(sig));
  if(nB>=capB){capB=capB?capB*2:4096;B=realloc(B,capB*sizeof(Bool));}
  B[nB]=(Bool){"",depth,ops,(uint8_t)op,a,b};
  for(int i=0;i<NR;i++) if(evalBool(nB,&RCtx[i])) sig[i>>5]|=(1u<<(i&31));
  memcpy(B[nB].sig,sig,sizeof(sig));
  uint64_t key=hashBytes(sig,NW*sizeof(uint32_t)); int old=hmGet(&hmB,key);
  if(old>=0){Bool*e0=&B[old];int cmp=strcmp(name,e0->name);if(ops<e0->ops||(ops==e0->ops&&cmp<0)){Bool nb={0};snprintf(nb.name,sizeof(nb.name),"%s",name);nb.depth=depth;nb.ops=ops;nb.op=(uint8_t)op;nb.a=a;nb.b=b;memcpy(nb.sig,sig,sizeof(sig));B[old]=nb;}return old;}
  snprintf(B[nB].name,sizeof(B[nB].name),"%s",name); hmPut(&hmB,key,nB); return nB++;
}
typedef struct { char name[128]; uint8_t depth,ops,tape; int valIdx; int16_t sig[NR]; } Ptr;
static Ptr* P=NULL; static int nP=0,capP=0; static HMap hmP;
static int evalPtr(int id,const Ctx*c){
  const Ptr*e=&P[id];
  if(e->tape==3)return CALL_BRICK;
  int idx=(int)evalVal(e->valIdx,c);
  if(idx<0||idx>=MAXL)return CALL_BRICK;
  return e->tape==0?c->src*MAXL+idx:(e->tape==2?MAXL+idx:idx);
}
static int addPtr(const char*name,uint8_t depth,uint8_t ops,int valIdx,int tape){
  int16_t sig[NR];
  if(nP>=capP){capP=capP?capP*2:4096;P=realloc(P,capP*sizeof(Ptr));}
  P[nP]=(Ptr){"",depth,ops,(uint8_t)tape,valIdx};
  for(int i=0;i<NR;i++) sig[i]=(int16_t)evalPtr(nP,&RCtx[i]);
  memcpy(P[nP].sig,sig,sizeof(sig));
  uint64_t key=hashBytes(sig,NR*sizeof(int16_t)); int old=hmGet(&hmP,key);
  if(old>=0){Ptr*e0=&P[old];int cmp=strcmp(name,e0->name);if(ops<e0->ops||(ops==e0->ops&&cmp<0)){Ptr np={0};snprintf(np.name,sizeof(np.name),"%s",name);np.depth=depth;np.ops=ops;np.tape=(uint8_t)tape;np.valIdx=valIdx;memcpy(np.sig,sig,sizeof(sig));P[old]=np;}return old;}
  snprintf(P[nP].name,sizeof(P[nP].name),"%s",name); hmPut(&hmP,key,nP); return nP++;
}
static const char* VAN[8]={"r","k","delta","m","la","lb","0","1"};
static const char* VOPN[5]={"+","-","*","min","max"};
static const char* BOPN[3]={"<","<=","=="};
static const char* TM[3]={"read_ctrl","read_a","read_b"};

static void buildExpressions(void){
  hmInit(&hmV,12000); hmInit(&hmB,250000); hmInit(&hmP,40000);
  int atomId[8]; for(int a=0;a<8;a++) atomId[a]=addVal(VAN[a],0,0,a,0,0);
  for(int a=0;a<8;a++)for(int b=0;b<8;b++)for(int op=0;op<5;op++){
    char nm[96]; snprintf(nm,sizeof(nm),"(%s%s%s)",VAN[a],VOPN[op],VAN[b]);
    addVal(nm,1,1,atomId[a],atomId[b],op);
  }
  int nD1=nV;
  for(int a=0;a<8;a++)for(int j=8;j<nD1;j++)for(int op=0;op<5;op++)for(int dir=0;dir<2;dir++){
    char nm[96];
    if(dir==0)snprintf(nm,sizeof(nm),"(%s%s%s)",VAN[a],VOPN[op],V[j].name);
    else snprintf(nm,sizeof(nm),"(%s%s%s)",V[j].name,VOPN[op],VAN[a]);
    addVal(nm,2,2,dir==0?atomId[a]:j,dir==0?j:atomId[a],op);
  }
  int nSmall=nV;
  for(int i=0;i<nSmall;i++)for(int j=0;j<nSmall;j++){
    if(V[i].depth+V[j].depth>1)continue;
    for(int op=0;op<3;op++){
      char nm[192]; snprintf(nm,sizeof(nm),"(%s%s%s)",V[i].name,BOPN[op],V[j].name);
      addBool(nm,1,(uint8_t)(1+V[i].ops+V[j].ops),i,j,op);
    }
  }
  int nAtomB=nB;
  for(int i=0;i<nAtomB;i++)for(int j=0;j<nAtomB;j++){
    if(B[i].ops+B[j].ops+1>4)continue;
    char nm[192];
    snprintf(nm,sizeof(nm),"(%s&&%s)",B[i].name,B[j].name);
    addBool(nm,2,(uint8_t)(B[i].ops+B[j].ops+1),i,j,0);
    snprintf(nm,sizeof(nm),"(%s||%s)",B[i].name,B[j].name);
    addBool(nm,2,(uint8_t)(B[i].ops+B[j].ops+1),i,j,1);
  }
  for(int i=0;i<nAtomB;i++){
    if(B[i].ops+1>4)continue;
    char nm[192]; snprintf(nm,sizeof(nm),"(!%s)",B[i].name);
    addBool(nm,2,(uint8_t)(B[i].ops+1),i,0,3);
  }
  addPtr("call_brick()",0,0,0,3);
  for(int i=0;i<nV;i++)for(int t=0;t<3;t++){
    char nm[128]; snprintf(nm,sizeof(nm),"%s(%s)",TM[t],V[i].name);
    addPtr(nm,(uint8_t)(V[i].depth+1),(uint8_t)(V[i].ops+1),i,t);
  }
}
typedef struct { int c,t,e,ops; } Prog;
static int cmpProg(const void*x,const void*y){
  const Prog*a=x,*b=y; if(a->ops!=b->ops)return a->ops<b->ops?-1:1;
  int s=strcmp(B[a->c].name,B[b->c].name); if(s)return s;
  s=strcmp(P[a->t].name,P[b->t].name); if(s)return s; return strcmp(P[a->e].name,P[b->e].name);
}
static Prog* oesSearch(int pairPct,int*outN,double*outSec){
  double t0=nowSec();
  Prog* res=malloc(sizeof(Prog)*64); int n=0,cap=64; uint32_t bits[NW];
  int stride=pairPct>0?100/pairPct:1;
  for(int ti=0;ti<nP;ti++){
    const int16_t* ts=P[ti].sig;
    for(int ei=0;ei<nP;ei++){
      if(ti==ei)continue;
      if(pairPct>0 && ((ti*nP+ei)%stride)!=0)continue;
      const int16_t* es=P[ei].sig;
      int ok=1;
      for(int i=0;i<PROBE;i++){if(WANT[i]!=ts[i]&&WANT[i]!=es[i]){ok=0;break;}}
      if(!ok)continue;
      memset(bits,0,sizeof(bits));
      for(int i=0;i<NR;i++) if(ts[i]!=es[i]&&WANT[i]==ts[i]) bits[i>>5]|=(1u<<(i&31));
      int ci=hmGet(&hmB,hashBytes(bits,NW*sizeof(uint32_t)));
      if(ci<0)continue;
      const uint32_t* cs=B[ci].sig;
      int good=1; for(int i=0;i<NR;i++){int q=(cs[i>>5]>>(i&31)&1u)?ts[i]:es[i]; if(q!=WANT[i]){good=0;break;}}
      if(!good)continue;
      int ops=B[ci].ops+P[ti].ops+P[ei].ops;
      if(n>=cap){cap*=2;res=realloc(res,cap*sizeof(Prog));}
      res[n++]=(Prog){ci,ti,ei,ops};
    }
  }
  qsort(res,n,sizeof(Prog),cmpProg); *outN=n; *outSec=nowSec()-t0; return res;
}
static const int CT[3][3]={{0,0,2},{0,1,2},{0,2,2}};
static int cmpCls(int a,int b){return b>a?0:(b==a?1:2);}
static void arithDigits(const uint8_t*a,const uint8_t*b,int la,int lb,int L,uint8_t*D,int*neg){
  int s=1; for(int r=0;r<L;r++){int av=r<la?a[r]:0,bv=r<lb?b[r]:0,borrow=s==0?1:0;int d=av-bv-borrow;if(d<0)d+=10;D[r]=(uint8_t)d;s=CT[s][cmpCls(av,bv)];} *neg=s;
}
static int payloadTarget(int src,int k,int m,int delta,const uint8_t*A,const uint8_t*B,int la,int lb,const uint8_t*D,int r){
  int j=r-delta; if(j>=0&&j<m){const uint8_t*S=src==0?A:B;int len=src==0?la:lb;if(k+j<len)return S[k+j];}
  return D[r];
}
static int ptrOracle(int src,int k,int m,int delta,int la,int lb,int r,int*bank,int*off){
  int j=r-delta; if(j>=0&&j<m){int len=src==0?la:lb;if(k+j<len){*bank=src;*off=k+j;return 1;}}
  return 0;
}
static int progBankOff(const Prog*pr,const Ctx*c,int*bank,int*off){
  if(!evalBool(pr->c,c))return 0;
  const Ptr*pe=&P[pr->t];
  if(pe->tape==3)return 0;
  int idx=(int)evalVal(pe->valIdx,c);
  if(idx<0||idx>=100000)return 0;
  *bank=pe->tape==0?c->src:(pe->tape==2?1:0); *off=idx; return 1;
}
static void patternFill(uint8_t*A,uint8_t*B,int la,int lb,int pat,int delta,int m){
  int L=la>lb?la:lb;
  for(int i=0;i<L;i++){
    if(pat==0){A[i]=0;B[i]=0;}
    else if(pat==1){A[i]=9;B[i]=9;}
    else if(pat==2){A[i]=(uint8_t)(i%10);B[i]=(uint8_t)(9-(i%10));}
    else if(pat==3){
      if(i>=delta-10&&i<delta+m+10){A[i]=0;B[i]=9;}
      else {A[i]=(uint8_t)((i*7+3)%10);B[i]=(uint8_t)((i*3+1)%10);}
    } else {A[i]=(uint8_t)((i*13+5)%10);B[i]=(uint8_t)((i*11+7)%10);}
  }
}
typedef struct { long ptr,ptrOk,routedDigit,seq,seqOk,payload,payloadOk,arith,arithOk,spill,spillOk; } Ver;
static void accumVer(Ver*v,const Prog*pr,int src,int k,int m,int delta,int la,int lb,int pat){
  int L=la>lb?la:lb; uint8_t*A=calloc(L,1),*B=calloc(L,1),*D=calloc(L,1); int neg;
  patternFill(A,B,la,lb,pat,delta,m); arithDigits(A,B,la,lb,L,D,&neg);
  for(int r=0;r<L;r++){
    Ctx c={r,k,delta,m,la,lb,src}; int qb=-1,qo=-1,wb=-1,wo=-1;
    int hasQ=progBankOff(pr,&c,&qb,&qo), hasW=ptrOracle(src,k,m,delta,la,lb,r,&wb,&wo);
    v->ptr++; if((!hasQ&&!hasW)||(hasQ&&hasW&&qb==wb&&qo==wo))v->ptrOk++;
    int val=D[r];
    if(hasQ){int len=qb==0?la:lb;if(qo>=0&&qo<len){v->routedDigit+=10;val=qb==0?A[qo]:B[qo];}}
    int tw=payloadTarget(src,k,m,delta,A,B,la,lb,D,r);
    int inWin=(r>=delta&&r<m+delta);
    int spill=(pat==3&&r>=delta-10&&r<delta+m+10&&r>0&&D[r-1]!=D[r]);
    if(spill){v->spill++; if(val==tw)v->spillOk++;}
    if(val==tw){v->seqOk++; if(inWin)v->payloadOk++; else v->arithOk++;}
    v->seq++; if(inWin)v->payload++; else v->arith++;
  }
  free(A);free(B);free(D);
}
int main(int argc,char**argv){
  int pairPct=100; const char*out="scratch/halt-r/track2-oes-atomic.json";
  for(int i=1;i<argc;i++){
    if(!strcmp(argv[i],"--parity")&&i+1<argc) pairPct=atoi(argv[++i]);
    else if(!strcmp(argv[i],"--out")&&i+1<argc) out=argv[++i];
  }
  double t0=nowSec(); buildWitness(); buildExpressions(); double tBuild=nowSec()-t0;
  int nProg=0; double tSearch=0; Prog* ps=oesSearch(pairPct,&nProg,&tSearch); double tTotal=nowSec()-t0;
  Ver A={0},Bv={0},C={0};
  if(pairPct==100 && nProg>0){
    Prog pr=ps[0];
    // Scope A: exhaustive held-out W<=8, m<=2, delta>=0
    for(int src=0;src<2;src++)for(int k=0;k<MAXL;k++)for(int m=1;m<=2;m++)for(int delta=0;delta<MAXL;delta++)
      for(int la=1;la<=MAXL;la++)for(int lb=1;lb<=MAXL;lb++){
        if(la==lb||!progCount(src,k,m,delta,la,lb))continue;
        for(int pat=0;pat<3;pat++) accumVer(&A,&pr,src,k,m,delta,la,lb,pat);
      }
    // Scope B: large W=1000, m=50, delta>=0 (Frame-valid)
    int LAS[3]={500,999,1000}, KS[3]={0,7,100}, DS[3]={0,5,50};
    for(int src=0;src<2;src++)for(int ia=0;ia<3;ia++)for(int ib=0;ib<3;ib++){
      int la=LAS[ia],lb=LAS[ib]; if(la==lb)continue;
      for(int ik=0;ik<3;ik++)for(int id=0;id<3;id++){
        int k=KS[ik],delta=DS[id],m=50;
        if(!progCount(src,k,m,delta,la,lb))continue;
        for(int pat=0;pat<5;pat++) accumVer(&Bv,&pr,src,k,m,delta,la,lb,pat);
      }
    }
    // Scope C: extended negative delta (declared extension of payload semantics j=r-delta)
    int DN[3]={-1,-7,-50};
    for(int src=0;src<2;src++)for(int ia=0;ia<3;ia++)for(int ib=0;ib<3;ib++){
      int la=LAS[ia],lb=LAS[ib]; if(la==lb)continue;
      for(int ik=0;ik<3;ik++)for(int id=0;id<3;id++){
        int k=KS[ik],delta=DN[id],m=50,slen=src==0?la:lb;
        if(k+m>slen)continue;
        for(int pat=0;pat<5;pat++) accumVer(&C,&pr,src,k,m,delta,la,lb,pat);
      }
    }
  }
  int pass=(pairPct==100 && nProg>0 &&
    A.ptr==A.ptrOk && A.seq==A.seqOk && A.payload==A.payloadOk && A.arith==A.arithOk &&
    Bv.ptr==Bv.ptrOk && Bv.seq==Bv.seqOk && Bv.payload==Bv.payloadOk && Bv.arith==Bv.arithOk &&
    C.ptr==C.ptrOk && C.seq==C.seqOk && C.payload==C.payloadOk && C.arith==C.arithOk);
  FILE*f=fopen(out,"w"); if(!f)return 3;
  fprintf(f,"{\n \"arch\": \"track2-oes-atomic-C\", \"runtime_class\": \"R3 GH-C\", \"pairPct\": %d,\n",pairPct);
  fprintf(f," \"grammar\": {\"valAtoms\": [\"r\",\"k\",\"delta\",\"m\",\"la\",\"lb\",\"0\",\"1\"], \"valOps\": [\"+\",\"-\",\"*\",\"min\",\"max\"], \"boolOps\": [\"<\",\"<=\",\"==\",\"&&\",\"||\",\"!\"], \"tape\": [\"read_ctrl\",\"read_a\",\"read_b\",\"call_brick\"], \"program\": \"if(cond,T,E)\", \"bounds\": \"value<=2ops, bool<=4ops, W<=8\"},\n");
  fprintf(f," \"witnessRows\": %d, \"valClasses\": %d, \"boolClasses\": %d, \"ptrClasses\": %d, \"distinctWitnessPerfect\": %d,\n",NRows,nV,nB,nP,nProg);
  fprintf(f," \"timings\": {\"buildSec\": %.4f, \"searchSec\": %.4f, \"totalSec\": %.4f, \"projected_total_sec\": %.4f},\n",
    tBuild,tSearch,tTotal,tBuild+tSearch*(pairPct>0?100.0/pairPct:1.0));
  if(nProg>0) fprintf(f," \"champion\": {\"cond\": \"%s\", \"T\": \"%s\", \"E\": \"%s\", \"ops\": %d},\n",
    B[ps[0].c].name,P[ps[0].t].name,P[ps[0].e].name,ps[0].ops);
  else fprintf(f," \"champion\": null,\n");
  fprintf(f," \"scopeA_exhaustive_W8\": {\"ptr\": \"%ld/%ld\", \"seq\": \"%ld/%ld\", \"payload\": \"%ld/%ld\", \"arith\": \"%ld/%ld\"},\n",
    A.ptrOk,A.ptr,A.seqOk,A.seq,A.payloadOk,A.payload,A.arithOk,A.arith);
  fprintf(f," \"scopeB_largeW1000_m50_deltaPos\": {\"ptr\": \"%ld/%ld\", \"seq\": \"%ld/%ld\", \"payload\": \"%ld/%ld\", \"arith\": \"%ld/%ld\"},\n",
    Bv.ptrOk,Bv.ptr,Bv.seqOk,Bv.seq,Bv.payloadOk,Bv.payload,Bv.arithOk,Bv.arith);
  fprintf(f," \"scopeC_largeW1000_m50_deltaNeg\": {\"ptr\": \"%ld/%ld\", \"seq\": \"%ld/%ld\", \"payload\": \"%ld/%ld\", \"arith\": \"%ld/%ld\", \"borrowSpillover\": \"%ld/%ld\"},\n",
    C.ptrOk,C.ptr,C.seqOk,C.seq,C.payloadOk,C.payload,C.arithOk,C.arith,C.spillOk,C.spill);
  fprintf(f," \"verdict\": \"%s\"\n}\n",pass?"PASS_EXHAUSTIVE_CERT":"FAIL_OR_SLICE");
  fclose(f);
  printf("DONE val=%d bool=%d ptr=%d perfect=%d totalSec=%.4f verdict=%s\n",nV,nB,nP,nProg,tTotal,pass?"PASS_EXHAUSTIVE_CERT":"FAIL_OR_SLICE");
  return 0;
}
