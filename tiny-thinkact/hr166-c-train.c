// hr166-c-train.c  in-house C f64 trainer for HALT-R hr166 (replaces torch/python GH port).
// Semantics mirror the JS oracle (hr166-sweep.js: forwardAll/lossGrad/trainC/drawAllT) exactly:
// exact-length sequences, mean-of-item-mean-token CE, JS LCG streams (makeRng 1664525/1013904223),
// staggered per-pair alpha RoPE, converged-cubic rank-truncated polar, NorMuon-hybrid / Adam.
// No pip installs: cc -O2 -std=c11 hr166-c-train.c -lm.  (doc169; supersedes hr166-parity.py gate.)
#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static const int E=64, H=2, D=32, F=170, V=13;
static const char *VOCAB_STR = "\n+0123456789=";
static int tok_of_char(char c){
  if(c=='\n') return 0; if(c=='+') return 1; if(c=='*') return 1; if(c=='=') return 12;
  if(c>='0'&&c<='9') return 2+(c-'0'); return -1;
}
typedef struct { const char *name; int o, i; } Spec;
static Spec SPEC[17]; static int NSPEC=17;
static int OFFV[17], LENV[17];
static const char *NAMES[17] = {"tok.weight","ln_f.w","head.weight",
  "blk.0.ln1.w","blk.0.attn.qkv_w","blk.0.attn.out_w","blk.0.ln2.w","blk.0.mlp.gate_w","blk.0.mlp.up_w","blk.0.mlp.down_w",
  "blk.1.ln1.w","blk.1.attn.qkv_w","blk.1.attn.out_w","blk.1.ln2.w","blk.1.mlp.gate_w","blk.1.mlp.up_w","blk.1.mlp.down_w"};
static int NPARAM=0;
static void init_spec(void){
  SPEC[0]=(Spec){"tok.weight",13,64}; SPEC[1]=(Spec){"ln_f.w",64,1}; SPEC[2]=(Spec){"head.weight",13,64};
  for(int l=0;l<2;l++){
    int b=3+l*7;
    SPEC[b+0]=(Spec){NAMES[b+0],64,1};
    SPEC[b+1]=(Spec){NAMES[b+1],192,64};
    SPEC[b+2]=(Spec){NAMES[b+2],64,64};
    SPEC[b+3]=(Spec){NAMES[b+3],64,1};
    SPEC[b+4]=(Spec){NAMES[b+4],170,64};
    SPEC[b+5]=(Spec){NAMES[b+5],170,64};
    SPEC[b+6]=(Spec){NAMES[b+6],64,170};
  }
  int o=0; for(int k=0;k<17;k++){ OFFV[k]=o; LENV[k]=SPEC[k].o*SPEC[k].i; o+=LENV[k]; }
  NPARAM=o;
}
static double THETA[16];
static double ALPHA[16];
static int QKNORM=0;
static double WDIGIT=1.0; // doc172: per-position loss weight for digit tokens (ids 2..11); 1.0 = legacy uniform (bit-identical path)
static inline double posWeight(int tok){ return (tok>=2&&tok<=11)?WDIGIT:1.0; }

// ---- doc187 run-all flags (defaults = predecessor path bit-exact) ----
static int LOOPK=1; static double LOOPA_CUR=1.0; static int LOOP_HOM=600;
static int ABST_ON=0; static const double* ABST_DONOR=NULL; static int ABST_LO=0; static int ABST_MODE=0; static double* ABST_U=NULL;
static int ABST1_ON=0; static int ABST1_MODE=0; static int ABST1_SLOT=0; static int ABST1_LO=0; static int ABST1_EQ=-1; static int ABST1_WD=0; static double* ABST1_U=NULL; // doc392 abst eval patch (default off: bit-exact)
static int HOLDBN=0; static int TRAJFRESH=0; // doc396 clarify: --holdborrow N (default 0), --trajfresh fresh60 marks/500 (default off)
static int CP_ON=0; static int CP_MODE=0; static int CP_RANDSEED=0; static int CP_MASK_GE3=0; static int CP_ABLATE=0; static double CP_U[64]; // doc401 carrypatch pass-boundary carry-component preservation (default off bit-exact; vector frozen non-trainable buffer)
static void loopWeights(int K,double*w){ if(K==2){w[0]=0.4;w[1]=0.6;} else if(K==3){w[0]=0.2;w[1]=0.3;w[2]=0.5;} else if(K==4){w[0]=0.1;w[1]=0.2;w[2]=0.3;w[3]=0.4;} else { int i; for(i=0;i<K;i++) w[i]=1.0/K; } }
static double MTPBETA=0.0, IMTPBETA=0.0;
static double *W2G=NULL; static const int NPARAM2=832;
static int TEACHMODE=0;
static double TEACH_ALPHA=0.3, TEACH_TEMP=2.0, EMA_DECAY=0.999;
static double *WtG=NULL; static long long PROC_BYTES187=0;
static int SNAP_STEP=600;
static double CARRYBETA=0.0;
static double AUXRAND=0.0; // doc411 queuebuild: random-target aux control (--auxrand, default 0 bit-exact) // doc229 B1: carry-state supervision aux weight (--carrybeta, default 0 bit-exact)
static int GRADLOG=0; // doc252: --gradlog pre-clip grad-norm receipt trace (default off bit-exact)
static int LOCDUMP=0; static int EMITLP=0; static int LP_TF_ONLY=0; static double POSEFF_CLAMP=-1; static double POSEFF_FLOOR=0; static double ATTNTEMP=1.0; static int TEACH=0; static double BLK1BIAS=0; static double LP_SUM=0; static long LP_CNT=0; // doc424 locbuild: --locdump/--emit-target-logprob (default off bit-exact)
static double REDOTAU=0.0; static int REDOEVERY=0; static int redoEvents=0; static int redoRecycled=0; // doc252 ReDo (--redo tau --redoevery N)
static double redoAcc[2][170];
static int HYBRID=0; static int ZEROCURSOR=0; static double AUXCURSOR=0; static double AUXTOT_LAST=0,AUXMSE_ACC=0; static long AUXMSE_N=0; static int PCFAKE=0; static double PCFAKESLOPE=0.415,PCFAKEINT=0.0; static int ZEROPAIR1=0; static double *GBUF=NULL,*GGRAD=NULL; static _Thread_local double *TLG=NULL; static inline double hybSigmoid(double x){ return x>=0?1.0/(1.0+exp(-x)):exp(x)/(1.0+exp(x)); } // doc606 hybrid6 instrument globals
static void hybridGateEnsure(void); static void hybridGateLoad(const char*path); static _Thread_local const double*TEACHLOGITS_CUR=NULL;
static int RELADDR=0; static int RELADDRK=0; static int RELADDRGS=0; static int RPSIG=0; static int STOCHK=0; static double SIGA[512]; static int flagsOff187(){ return LOOPK==1 && MTPBETA==0 && IMTPBETA==0 && CARRYBETA==0 && AUXRAND==0 && TEACHMODE==0 && REDOEVERY==0 && RELADDR==0 && RELADDRK==0 && RELADDRGS==0 && RPSIG==0 && STOCHK==0 && ZEROCURSOR==0 && HYBRID==0; }

static double *Wglob=NULL;

// ---- RNG (JS makeRng/makeRngObj exact) ----
typedef struct { uint32_t s; } Rng;
static double rng_next(Rng*r){ r->s = r->s*1664525u + 1013904223u; return (double)r->s/4294967296.0; } static Rng RSRNG; static int RSRNG_INIT=0; static long RSN=0; static Rng SKRNG; static int SKRNG_INIT=0; static long SKN[5]={0,0,0,0,0};
static double redoGauss(Rng*r){ double u1,u2; do{ u1=rng_next(r); }while(u1<1e-12); u2=rng_next(r); return sqrt(-2.0*log(u1))*cos(6.283185307179586*u2); } // doc252
static void cpBoundApply(double*nx,const double*xp,const double*xout0,int S,int p){ // doc401: nx prefilled xp+x0; boundary into pass p+1
  if(CP_ABLATE){ if(p>=1){ for(int q=0;q<S;q++){ double s=0; for(int i=0;i<E;i++) s+=nx[q*E+i]*CP_U[i]; for(int i=0;i<E;i++) nx[q*E+i]-=s*CP_U[i]; } } return; }
  if(!CP_ON) return;
  for(int q=0;q<S;q++){ if(CP_MASK_GE3&&q>=3) continue; double sp=0,s0=0; for(int i=0;i<E;i++){ sp+=xp[q*E+i]*CP_U[i]; s0+=xout0[q*E+i]*CP_U[i]; } double d=s0-sp; if(d!=0.0) for(int i=0;i<E;i++) nx[q*E+i]+=d*CP_U[i]; }
}
static int cpLoadU(const char*path){ FILE*f=fopen(path,"r"); if(!f) return 1; for(int i=0;i<E;i++){ if(fscanf(f,"%lf",&CP_U[i])!=1){ fclose(f); return 1; } } fclose(f); double n=0; for(int i=0;i<E;i++) n+=CP_U[i]*CP_U[i]; n=sqrt(n); if(!(n>0)) return 1; for(int i=0;i<E;i++) CP_U[i]/=n; CP_ON=1; CP_MODE=1; return 0; } // doc401
static int cpRandU(int seed){ Rng r={(uint32_t)seed}; double n=0; for(int i=0;i<E;i++){ CP_U[i]=redoGauss(&r); n+=CP_U[i]*CP_U[i]; } n=sqrt(n); if(!(n>0)) return 1; for(int i=0;i<E;i++) CP_U[i]/=n; CP_ON=1; CP_MODE=2; CP_RANDSEED=seed; return 0; } // doc401 B1 random-projection control
static int sampleLen(Rng*r,int ln){ int lo = (ln==1?0:1); for(int k=1;k<ln;k++) lo*=10; int hi=1; for(int k=0;k<ln;k++) hi*=10; return lo + (int)floor(rng_next(r)*(hi-lo)); }
static void revLSD(long long n,int w,char*out){ char tmp[32]; snprintf(tmp,sizeof(tmp),"%0*lld",w,n); int L=strlen(tmp); for(int i=0;i<L;i++) out[i]=tmp[L-1-i]; out[L]=0; }
static void carryCols(long long a,long long b,int Wd,char*out){
  int carry=0, off=0;
  for(int k=0;k<Wd;k++){
    long long p=1; for(int t=0;t<k;t++) p*=10;
    long long da=(a/p)%10, db=(b/p)%10, cin=carry, sm=da+db+carry; carry=sm/10;
    if(k) out[off++]='\n';
    if(TEACH) out[off++]='0'+cin; out[off++]='0'+(sm%10); out[off++]='0'+carry;
  }
  out[off]=0;
}
static void borrowCols(long long a,long long b,int Wd,char*out){ // doc277 S2: mirror carryCols with borrow logic (a>=b by draw order)
  int br=0, off=0;
  for(int k=0;k<Wd;k++){
    long long p=1; for(int t=0;t<k;t++) p*=10;
    long long da=(a/p)%10, db=(b/p)%10, t=da-br-db; int dg;
    if(t<0){ dg=t+10; br=1; } else { dg=t; br=0; }
    if(k) out[off++]='\n';
    out[off++]='0'+dg; out[off++]='0'+br;
  }
  out[off]=0;
}
static int EXACTSYM;
static int EXACTSYM;
static void encBin(const char*arm,long long a,long long b,int Wd,char*out){
  if(strcmp(arm,"T4")==0){ revLSD(a+b,Wd+1,out); }
  else if(strcmp(arm,"T2")==0){ char c[64]; carryCols(a,b,Wd,c); snprintf(out,160,"%s\n%0*lld",c,Wd+1,a+b); }
  else if(strcmp(arm,"T5")==0){ char c[64]; carryCols(a,b,Wd,c); if(EXACTSYM){ int w2=0; for(int r2=0;c[r2];r2++) if(c[r2]!='\n') c[w2++]=c[r2]; c[w2]=0; char rr[16]; revLSD(a+b,Wd+1,rr); snprintf(out,160,"%s%s",c,rr); } else snprintf(out,160,"%s\n%0*lld",c,Wd+1,a+b); }
  else if(EXACTSYM){ char rr[16]; revLSD(a+b,Wd+1,rr); snprintf(out,160,"%s",rr); } else snprintf(out,160,"%0*lld",Wd+1,a+b);
}
static void encChainSeg(const char*arm,int x,int y,char*out){
  if(strcmp(arm,"T2")==0||strcmp(arm,"T3")==0){ char c[64], r[16]; carryCols(x,y,4,c); revLSD(x+y,4,r); snprintf(out,160,"%s\n%s",c,r); }
  else revLSD(x+y,4,out);
}
static int OPW=2; // doc312 --opwidth: M operand digits (default 2 bit-exact)
static int pow10i(int n){ int r=1; for(int k=0;k<n;k++) r*=10; return r; }
static void encMul(const char*arm,int a,int b,char*out){
  if(strcmp(arm,"M2")==0){ int off=0; for(int k=0;k<OPW;k++){ int db=(b/pow10i(k))%10; char r[16]; revLSD(a*db,OPW+1,r); if(k) out[off++]='\n'; int L=strlen(r); memcpy(out+off,r,L); off+=L; } out[off]=0; char f[16]; revLSD(a*b,2*OPW+1,f); strcat(out,"\n"); strcat(out,f); }
  else { revLSD(a*b,5,out); }
}
static void encSub(long long a,long long b,int Wd,char*out){ snprintf(out,160,"%0*lld",Wd+1,a-b); } // doc248 S1: plain MSD a-b (a>=b guaranteed by draw order)
static void encSubArm(const char*arm,long long a,long long b,int Wd,char*out){ if(strcmp(arm,"S2")==0){ char c[64]; borrowCols(a,b,Wd,c); snprintf(out,160,"%s\n%0*lld",c,Wd+1,a-b); } else if(strcmp(arm,"S3")==0){ char t[32]; snprintf(t,sizeof(t),"%0*lld",Wd+1,a-b); int L=strlen(t); for(int i=0;i<L;i++) out[i]=t[L-1-i]; out[L]=0; } else encSub(a,b,Wd,out); } // doc277 S2 borrow-trace; doc312 S3 LSD-first
typedef struct { char prompt[64]; char target[200]; } Item;
static double WDVAL=0.0; // doc226 B3: decoupled weight decay (--wd, default 0 bit-exact)
static double CLIPMULT=0.0; static double CLIPTHR=0.0; // doc368 cliprow: --cliprow MULT x median init row norm over normon MATS rows, applied after each opt step; 0=off bit-exact
static double ENRICH6=0; static long ENRICH6N=0; static int W6DRAW=0; static int CROSSMODE=0; // doc376 loop3 --w6: single-pair draws Wd in {4,5,6} (default 0 bit-exact)
static int HOLDN=0; // doc379 loop4 --holdcarry N: redraw while carryChainLen>=N (default 0 bit-exact)
static double WARMSCALE=1.0;
static int CLAMPB=-1, CLAMPU=-1; // doc294 clampunit (eval-mode; default off) // doc279: --warmscale s multiplies init weights post-load (default 1.0 bit-exact)
static double CARRYBOOST=0.0; // doc226 B2: long-carry oversampling probability (--carryboost, default 0 bit-exact)

static int carryChainLen(int a,int b){ int carry=0,run=0,best=0; while(a>0||b>0){ int sm=(a%10)+(b%10)+carry; carry=(sm>=10)?1:0; run=carry?run+1:0; if(run>best)best=run; a/=10; b/=10; } return best; }
static int borrowChainLen(int a,int b){ int br=0,run=0,best=0; while(a>0||b>0){ int t=(a%10)-(b%10)-br; br=(t<0)?1:0; run=br?run+1:0; if(run>best)best=run; a/=10; b/=10; } return best; } // doc396 holdborrow mirror
static void drawAllT(Rng*rng,const char*arm,Item*it){
  if(strcmp(arm,"T5")==0){ if(CROSSMODE>0 && ENRICH6>0 && rng_next(rng)<ENRICH6){ int a,b; ENRICH6N++; if(CROSSMODE==4){ int a8=(int)floor(rng_next(rng)*10000000); int b8=(int)floor(rng_next(rng)*10000000); snprintf(it->prompt,sizeof(it->prompt),"%08d+%08d=",a8,b8); encBin(arm,a8,b8,8,it->target); return; } if(CROSSMODE==5){ int a9=(int)floor(rng_next(rng)*100000000); int b9=(int)floor(rng_next(rng)*100000000); snprintf(it->prompt,sizeof(it->prompt),"%09d+%09d=",a9,b9); encBin(arm,a9,b9,9,it->target); return; } if(CROSSMODE==6){ int a10=(int)floor(rng_next(rng)*1000000000); int b10=(int)floor(rng_next(rng)*1000000000); snprintf(it->prompt,sizeof(it->prompt),"%010d+%010d=",a10,b10); encBin(arm,a10,b10,10,it->target); return; } if(CROSSMODE==3){ int a7=(int)floor(rng_next(rng)*1000000); int b7=(int)floor(rng_next(rng)*1000000); snprintf(it->prompt,sizeof(it->prompt),"%07d+%07d=",a7,b7); encBin(arm,a7,b7,7,it->target); return; } if(CROSSMODE==1){ a=(int)floor(rng_next(rng)*100000); b=(int)floor(rng_next(rng)*100000); } else { static const int PA[6]={99999,999999,99999,999999,199999,899999}; static const int PB[6]={1,1,99999,999999,1,1}; int idx=(int)floor(rng_next(rng)*6); if(idx>5) idx=5; a=PA[idx]; b=PB[idx]; } snprintf(it->prompt,sizeof(it->prompt),"%06d+%06d=",a,b); encBin(arm,a,b,6,it->target); return; } int Wd; if(ENRICH6>0){ if(rng_next(rng)<ENRICH6){ Wd=6; ENRICH6N++; } else Wd=(rng_next(rng)<0.5?5:4); } else Wd = W6DRAW ? 4+(int)(rng_next(rng)*3.0) : (rng_next(rng)<0.5?5:4); int hi=1; for(int k=0;k<Wd;k++) hi*=10; int a=(int)floor(rng_next(rng)*hi), b=(int)floor(rng_next(rng)*hi); int hg=0; while(HOLDN>0 && hg<12 && carryChainLen(a,b)>=HOLDN){ a=(int)floor(rng_next(rng)*hi); b=(int)floor(rng_next(rng)*hi); hg++; } snprintf(it->prompt,sizeof(it->prompt),"%0*d+%0*d=",Wd,a,Wd,b); encBin(arm,a,b,Wd,it->target); return; } // doc241 B6/T5 single-task
  if(strcmp(arm,"S1")==0||strcmp(arm,"S2")==0||strcmp(arm,"S3")==0){ int Wd = W6DRAW ? 4+(int)(rng_next(rng)*3.0) : (rng_next(rng)<0.5?5:4); int hi=1; for(int k=0;k<Wd;k++) hi*=10; int a=(int)floor(rng_next(rng)*hi), b=(int)floor(rng_next(rng)*hi); if(b>a){ int t=a; a=b; b=t; } int hg=0; while(HOLDBN>0&&hg<12&&borrowChainLen(a,b)>=HOLDBN){ a=(int)floor(rng_next(rng)*hi); b=(int)floor(rng_next(rng)*hi); if(b>a){ int t=a; a=b; b=t; } hg++; } snprintf(it->prompt,sizeof(it->prompt),"%0*d+%0*d=",Wd,a,Wd,b); encSubArm(arm,a,b,Wd,it->target); return; } // doc248 S1 / doc277 S2 / doc312 S3 single-task: '+' bytes, subtraction semantics
  if(arm[0]=='M'){ int hi=pow10i(OPW); int a=(int)floor(rng_next(rng)*hi), b=(int)floor(rng_next(rng)*hi); snprintf(it->prompt,sizeof(it->prompt),"%0*d*%0*d=",OPW,a,OPW,b); encMul(arm,a,b,it->target); return; } // doc312 opwidth
  double u=rng_next(rng);
  if(u<0.3){
    int Wd = W6DRAW ? 4+(int)(rng_next(rng)*3.0) : (rng_next(rng)<0.5?5:4); int hi=1; for(int k=0;k<Wd;k++) hi*=10;
    int a=(int)floor(rng_next(rng)*hi), b=(int)floor(rng_next(rng)*hi);
    { int hg=0; while(HOLDN>0 && hg<12 && carryChainLen(a,b)>=HOLDN){ a=(int)floor(rng_next(rng)*hi); b=(int)floor(rng_next(rng)*hi); hg++; } }
    int cbRedraw=0; while(CARRYBOOST>0 && cbRedraw<8 && carryChainLen(a,b)<3 && rng_next(rng)<CARRYBOOST){ a=(int)floor(rng_next(rng)*hi); b=(int)floor(rng_next(rng)*hi); cbRedraw++; }
    snprintf(it->prompt,sizeof(it->prompt),"%0*d+%0*d=",Wd,a,Wd,b);
    encBin(arm,a,b,Wd,it->target);
  } else if(u<0.55){
    int a=(int)floor(rng_next(rng)*1000), b=(int)floor(rng_next(rng)*1000), c=(int)floor(rng_next(rng)*1000);
    char s1[160], s2[160]; encChainSeg(arm,a,b,s1); encChainSeg(arm,a+b,c,s2);
    snprintf(it->prompt,sizeof(it->prompt),"%03d+%03d+%03d=",a,b,c);
    snprintf(it->target,sizeof(it->target),"%s\n%s",s1,s2);
  } else if(u<0.8){
    int q[4]; for(int k=0;k<4;k++) q[k]=(int)floor(rng_next(rng)*1000);
    int p1=q[0]+q[1], p2=p1+q[2], p3=p2+q[3];
    char s1[160],s2[160],s3[160]; encChainSeg(arm,q[0],q[1],s1); encChainSeg(arm,p1,q[2],s2); encChainSeg(arm,p2,q[3],s3);
    snprintf(it->prompt,sizeof(it->prompt),"%03d+%03d+%03d+%03d=",q[0],q[1],q[2],q[3]);
    snprintf(it->target,sizeof(it->target),"%s\n%s\n%s",s1,s2,s3);
  } else {
    int q[4]; for(int k=0;k<4;k++) q[k]=sampleLen(rng,2);
    int p1=q[0]+q[1], p2=p1+q[2], p3=p2+q[3];
    char s1[160],s2[160],s3[160]; encChainSeg(arm,q[0],q[1],s1); encChainSeg(arm,p1,q[2],s2); encChainSeg(arm,p2,q[3],s3);
    snprintf(it->prompt,sizeof(it->prompt),"%02d+%02d+%02d+%02d=",q[0],q[1],q[2],q[3]);
    snprintf(it->target,sizeof(it->target),"%s\n%s\n%s",s1,s2,s3);
  }
}
static void armSetBin(const char*arm,int Wd,int n,uint32_t seed,Item*set){
  if(strcmp(arm,"S1")==0||strcmp(arm,"S2")==0||strcmp(arm,"S3")==0){ Rng rm={seed}; long long hi=1; for(int k=0;k<Wd;k++) hi*=10; for(int i=0;i<n;i++){ long long a=(long long)floor(rng_next(&rm)*hi), b=(long long)floor(rng_next(&rm)*hi); if(b>a){ long long t=a; a=b; b=t; } snprintf(set[i].prompt,sizeof(set[i].prompt),"%0*lld+%0*lld=",Wd,a,Wd,b); encSubArm(arm,a,b,Wd,set[i].target); } return; } // doc248 S1 / doc277 S2 / doc312 S3
  if(arm[0]=='M'){ Rng rm={seed}; int hi=pow10i(OPW); for(int i=0;i<n;i++){ int a=(int)floor(rng_next(&rm)*hi), b=(int)floor(rng_next(&rm)*hi); snprintf(set[i].prompt,sizeof(set[i].prompt),"%0*d*%0*d=",OPW,a,OPW,b); encMul(arm,a,b,set[i].target); } return; } // doc312 opwidth
  Rng r={seed}; long long hi=1; for(int k=0;k<Wd;k++) hi*=10;
  for(int i=0;i<n;i++){ long long a=(long long)floor(rng_next(&r)*hi), b=(long long)floor(rng_next(&r)*hi);
    snprintf(set[i].prompt,sizeof(set[i].prompt),"%0*lld+%0*lld=",Wd,a,Wd,b); encBin(arm,a,b,Wd,set[i].target); }
}
static void armSetTern(const char*arm,int n,uint32_t seed,Item*set){
  Rng r={seed};
  for(int i=0;i<n;i++){ int a=(int)floor(rng_next(&r)*1000), b=(int)floor(rng_next(&r)*1000), c=(int)floor(rng_next(&r)*1000);
    char s1[160],s2[160]; encChainSeg(arm,a,b,s1); encChainSeg(arm,a+b,c,s2);
    snprintf(set[i].prompt,sizeof(set[i].prompt),"%03d+%03d+%03d=",a,b,c);
    snprintf(set[i].target,sizeof(set[i].target),"%s\n%s",s1,s2); }
}

// ---- positions ----
static int POSCOUP=0;
static int POSABACUS=0; static int AB_DRAW=0; static _Thread_local int CUR_OFFSET=0; static _Thread_local uint32_t AB_RNG_T=0; static uint32_t AB_SEED=9201; static _Thread_local int AB_PRESET=0; static int AB_OFFS[1024]; static int EXACTSYM=0; static int PATCH_ON=0; static int PATCH_LAYER=0; static int PATCH_HEAD=0; static int PATCH_TOK=0; static _Thread_local const int* CURIDS=NULL;
static int abDrawOffset(){ if(!AB_RNG_T) AB_RNG_T=987654321u^(AB_SEED*2654435761u)^((uint32_t)(omp_get_thread_num()+1)*40503u); AB_RNG_T=AB_RNG_T*1664525u+1013904223u; return (int)((AB_RNG_T>>16)%17u); }
static double posSig(int p,const int*ids,int S){ if(EXACTSYM){ int eq2=-1,pl2=-1; for(int ii=0;ii<S;ii++){ if(ids[ii]==12&&eq2<0)eq2=ii; if(ids[ii]==1&&pl2<0)pl2=ii; } if(ids[p]==1) return -2.0; if(ids[p]==12) return -1.0; if(ids[p]==0) return -3.0; if(eq2<0) return (double)p; if(pl2>=0&&p<pl2) return (double)((pl2-1)-p); if(p<eq2) return (double)((eq2-1)-p); if(p>eq2){ int Wd2=pl2; int gs2=TEACH?3:2; int rel=p-eq2-1; if(rel<gs2*Wd2) return (double)(rel/gs2); return (double)(rel-gs2*Wd2); } return (double)p; } if(POSABACUS){ int eq=-1,pl=-1,nl=-1; for(int i=0;i<S;i++){ if(ids[i]==12&&eq<0)eq=i; if(ids[i]==1&&pl<0)pl=i; if(ids[i]==0&&eq>=0&&i>eq&&nl<0)nl=i; } double off=(double)CUR_OFFSET; if(ids[p]==1) return -2.0; if(ids[p]==12) return -3.0; if(ids[p]==0) return -4.0; if(eq<0) return off+(double)p; if(pl>=0&&p<pl) return off+(double)((pl-1)-p); if(p<eq) return off+(double)((eq-1)-p); if(p>eq){ if(nl<0||p<nl){ int gs=TEACH?3:2; return off+(double)((p-eq-1)/gs); } int local=p-nl-1; int ansLen=(eq>=2)?(eq-1)/2+1:S-nl-1; if(ansLen<1)ansLen=1; return off+(double)((ansLen-1)-local); } return off+(double)p; } if(RELADDRGS){ int eq=-1; for(int i=0;i<S;i++) if(ids[i]==12){eq=i;break;} if(eq<0) return (double)p; if(p<eq){ int end=p; while(end<eq && ids[end]!=1) end++; if(ids[p]==1) return -0.5; return (double)(p-end); } if(p==eq) return 0.5; if(ids[p]==0) return 100.5; int seg=0,segStart=eq+1; for(int i=eq+1;i<p;i++) if(ids[i]==0){ seg++; segStart=i+1; } int local=p-segStart; int Wd2=(eq-1)/2; if(seg>=Wd2) return 100.0-((double)Wd2-(double)local); return 100.0-(double)local; } if(RELADDR){ int eq=-1; for(int i=0;i<S;i++) if(ids[i]==12){eq=i;break;} if(eq<0) return (double)p; if(p<eq){ int end=p; while(end<eq && ids[end]!=1) end++; if(ids[p]==1) return -0.5; return (double)(p-end); } if(p==eq) return 0.5; if(ids[p]==0){ int e2=p+1; while(e2<S && ids[e2]!=0) e2++; return 100.0-(e2-p); } int segEnd=p; while(segEnd<S && ids[segEnd]!=0) segEnd++; return 100.0-(segEnd-1-p); }
  if(POSCOUP){
    int eq=-1; for(int i=0;i<S;i++) if(ids[i]==12){eq=i;break;}
    if(eq<0) return (double)p;
    if(p<eq){ int end=p; while(end<eq && ids[end]!=1) end++; if(ids[p]==1) return -0.5; return (double)(end-p); }
    if(p==eq) return 0.5;
    int end=S; for(int i=p+1;i<S;i++) if(ids[i]==0){ end=i; break; }
    if(ids[p]==0) return 100.5;
    return 100.0 + (double)(end-p);
  }
  int eq=-1; for(int i=0;i<S;i++) if(ids[i]==12){eq=i;break;}
  if(eq<0) return (double)p;
  if(p<eq){ int end=p; while(end<eq && ids[end]!=1) end++; if(ids[p]==1) return -0.5; return (double)(p-end); }
  if(p==eq) return 0.5;
  int seg=0, segStart=eq+1;
  for(int i=eq+1;i<p;i++) if(ids[i]==0){ seg++; segStart=i+1; }
  int local=p-segStart; int nPlus=0; for(int i=0;i<eq;i++) if(ids[i]==1) nPlus++;
  if(nPlus>=2) return 100.0 + seg*8 + local;
  double Wd=(eq-1)/2.0, ansLen=Wd+1, sig=(ansLen-1)-local;
  return 100.0 - sig;
}
static const int ALPHA_ORDER[16]={14,12,15,10,13,11,9,8,7,5,6,3,4,1,2,0};
static int ALPHA_RANK[16];
static void alphaVec(int step,int Hh,const char*pos,double*out){
  if(strcmp(pos,"id")==0){ for(int j=0;j<16;j++) out[j]=0.0; return; }
  if(strcmp(pos,"sig")==0||strcmp(pos,"coup")==0){ for(int j=0;j<16;j++) out[j]=1.0; return; }
  int Wd=Hh/2, span=Hh-Wd;
  for(int j=0;j<16;j++){ double st=ALPHA_RANK[j]*span/16.0; double a=(step-st)/Wd; out[j]= a<0?0.0:(a>1?1.0:a); }
}

// ---- small ops (mirror JS) ----
static inline double silu(double g){ if(g<-60) return 0.0; if(g>60) return g; return g/(1.0+exp(-g)); }
static inline double dsilu(double g){ double s = g>=0 ? 1.0/(1.0+exp(-g)) : exp(g)/(1.0+exp(g)); return s*(1.0+g*(1.0-s)); }
static inline void rmsF(const double* restrict W,int woff,const double* restrict x,int xo,double* restrict out,int oo,double* restrict rArr,int p){
  double s=0; for(int i=0;i<E;i++){ double v=x[xo+i]; s+=v*v; }
  double r=1.0/sqrt(s/E+1e-6); rArr[p]=r;
  for(int i=0;i<E;i++) out[oo+i]=x[xo+i]*r*W[woff+i];
}
static inline void rmsB(const double* restrict W,int woff,const double* restrict x,int xo,const double* restrict dy,int dyo,const double* restrict rArr,int p,double* restrict grad,double* restrict dx,int dxo){
  double r=rArr[p]; double dr=0;
  for(int i=0;i<E;i++){ double gt=dy[dyo+i]*W[woff+i]; dx[dxo+i]+=gt*r; dr+=gt*x[xo+i]; grad[woff+i]+=dy[dyo+i]*x[xo+i]*r; }
  double ms=0; for(int i=0;i<E;i++){ double v=x[xo+i]; ms+=v*v; } ms/=E;
  double dms=dr*(-0.5)*pow(ms+1e-6,-1.5);
  for(int i=0;i<E;i++) dx[dxo+i]+=dms*(2.0*x[xo+i]/E);
}
static inline void mvF(const double* restrict W,int woff,int inD,int outD,const double* restrict x,int xo,double* restrict out,int oo){
  for(int o=0;o<outD;o++){ double s=0; int b=woff+o*inD; for(int i=0;i<inD;i++) s+=W[b+i]*x[xo+i]; out[oo+o]=s; }
}
static inline void mvB(const double* restrict W,int woff,int inD,int outD,const double* restrict x,int xo,const double* restrict dout,double* restrict grad,double* restrict dx,int dxo){
  for(int o=0;o<outD;o++){ int b=woff+o*inD; double doo=dout[o]; if(doo==0.0) continue;
    for(int i=0;i<inD;i++){ grad[b+i]+=doo*x[xo+i]; dx[dxo+i]+=W[b+i]*doo; } }
}

// ---- forward with caches ----
typedef struct {
  double *xIn,*r1,*xn,*qkv,*qRaw,*kRaw,*qn,*kn,*rq,*rk,*qRo,*kRo,*vA,*attn,*z,*x1,*r2,*yn,*gate,*up,*hid,*xOut,*hybK,*cursor,*alphaA,*betaA,*kHat,*hybInvn,*dMpre,*dMpost;
} LayerCache;
typedef struct {
  int S; LayerCache lc[2];
  double *xFinal,*xnF,*rF,*logits;
  double *tca,*tsa; // doc175 trig cache: [S*16] cos/sin(eff*THETA[j]) per (pos,pair), layer-independent; identical expressions hoisted (bit-identical)
} FwdCache;
typedef struct { LayerCache lc[2]; double *xnF,*rF,*logits,*xout; } PassCache;
static void itemToIds(const Item*it,int*ids,int*lossPos,int*lossTok,int*outS,int*outPLen,int*outNPos);
static int exactOnSet(const double*W,Item*set,int n);
static int exactOnSetAns(const double*W,Item*set,int n); // doc241 B6 fwd (def after exactOnSet)
static double tfOnSet(const double*W,Item*set,int n);
static double *dalloc(size_t n){ double*p=(double*)calloc(n?n:1,sizeof(double)); if(!p){fprintf(stderr,"OOM\n"); exit(2);} return p; }
static _Thread_local double TRIGC_CA[8192];
static _Thread_local double TRIGC_SA[8192];
static _Thread_local double TRIGC_SIGA[512];
static _Thread_local int TRIGC_IDS[512];
static _Thread_local int TRIGC_S=-1;
static _Thread_local double TRIGC_ALPHA[16];
static _Thread_local double TRIGC_THETA[16];
static _Thread_local int TRIGC_RA,TRIGC_PC,TRIGC_R2;
static _Thread_local double TRIGC_CL,TRIGC_FL;
static int trigCacheGet(const int*ids,int S,double*tca,double*tsa){ if(POSABACUS) return 0;
  if(S<=0||S>512||TRIGC_S!=S) return 0;
  if(TRIGC_RA!=RELADDR||TRIGC_PC!=POSCOUP||TRIGC_R2!=RELADDRGS) return 0;
  if(TRIGC_CL!=POSEFF_CLAMP||TRIGC_FL!=POSEFF_FLOOR) return 0;
  if(memcmp(TRIGC_ALPHA,ALPHA,sizeof(ALPHA))) return 0;
  if(memcmp(TRIGC_THETA,THETA,sizeof(THETA))) return 0;
  if(memcmp(TRIGC_IDS,ids,(size_t)S*sizeof(int))) return 0;
  memcpy(tca,TRIGC_CA,(size_t)S*16*sizeof(double));
  memcpy(tsa,TRIGC_SA,(size_t)S*16*sizeof(double));
  memcpy(SIGA,TRIGC_SIGA,(size_t)S*sizeof(double));
  return 1;
}
static void trigCachePut(const int*ids,int S,const double*tca,const double*tsa){
  if(S<=0||S>512) return;
  TRIGC_S=S; TRIGC_RA=RELADDR; TRIGC_PC=POSCOUP; TRIGC_R2=RELADDRGS; TRIGC_CL=POSEFF_CLAMP; TRIGC_FL=POSEFF_FLOOR;
  memcpy(TRIGC_ALPHA,ALPHA,sizeof(ALPHA));
  memcpy(TRIGC_THETA,THETA,sizeof(THETA));
  memcpy(TRIGC_IDS,ids,(size_t)S*sizeof(int));
  memcpy(TRIGC_CA,tca,(size_t)S*16*sizeof(double));
  memcpy(TRIGC_SA,tsa,(size_t)S*16*sizeof(double));
  memcpy(TRIGC_SIGA,SIGA,(size_t)S*sizeof(double));
}
static int PATCHST1_ON=0; static int PATCHST1_SP=-1; static double PATCHST1_DELTA=0; static double PATCHST1_U[64];
static int PATCHX1_ON=0; static int PATCHX1_SP=-1; static double PATCHX1_DELTA=0; static double PATCHX1_U[64];
static int PATCHYN_ON=0; static int PATCHYN_SP=-1; static double PATCHYN_DELTA=0; static double PATCHYN_U[64];
static int PATCHHID_ON=0; static int PATCHHID_SP=-1; static double PATCHHID_DELTA=0; static double PATCHHID_U[170];
static int PATCHHID_FULL=0; static double PATCHHID_ROW[170];
static int PATCHMLP_ON=0; static int PATCHMLP_SP=-1; static double PATCHMLP_ROW[64]; static int PATCHMLP_CAPSP=-1; static double PATCHMLP_CAP[64];
static double PATCHBETA=1.0;
static int PATCHHID_CAPSP=-1; static double PATCHHID_CAP[170];
static double PATCHMLP_SCALE=1.0;
static int PATCHX1R_ON=0; static int PATCHX1R_SP=-1; static double PATCHX1R_ROW[64]; static int PATCHX1R_CAPSP=-1; static double PATCHX1R_CAP[64]; static int PATCHATTN_CAPSP=-1; static double PATCHATTN_CAP[64]; static int PATCHB0_CAPSP=-1; static double PATCHB0_CAP[64]; static int PATCHPA0_CAPSP=-1; static double PATCHPA0_CAP[64]; static int PATCHHID0_CAPSP=-1; static double PATCHHID0_CAP[170]; static int PATCHYN0_CAPSP=-1; static double PATCHYN0_CAP[64]; static int PATCHG0_CAPSP=-1; static double PATCHG0_CAP[170]; static int PATCHU0_CAPSP=-1; static double PATCHU0_CAP[170];
static void forwardAll(const double*W,const int*ids,int S,FwdCache*fc){ CURIDS=ids;
  fc->S=S;
  fc->tca=dalloc((size_t)S*16); fc->tsa=dalloc((size_t)S*16); // doc175: hoist cos/sin (fwd Hx + bwd Hx recomputation -> once per (p,j); same eff expression, bit-identical)
  if(RPSIG){ if(!RSRNG_INIT){ if(EXACTSYM){ fprintf(stderr,"FATAL RSRNG uninit fwd\n"); exit(1); } RSRNG.s=22222u; RSRNG_INIT=1; } int eqr=-1; for(int i=0;i<S;i++) if(ids[i]==12){eqr=i;break;} int Jp=(int)(rng_next(&RSRNG)*3.0); int Ja=(int)(rng_next(&RSRNG)*3.0); if(Jp||Ja) RSN++; for(int p=0;p<S;p++){ double sig=posSig(p,ids,S); if(eqr>=0&&p<eqr) sig-=(double)Jp; else if(eqr>=0&&p>eqr) sig-=(double)Ja; SIGA[p]=sig; for(int j=0;j<16;j++){ double eff=p + ALPHA[j]*(sig-p); if(POSEFF_CLAMP>0 && eff>POSEFF_CLAMP) eff=POSEFF_CLAMP; if(POSEFF_FLOOR>0 && sig>50 && eff<POSEFF_FLOOR) eff=POSEFF_FLOOR; fc->tca[p*16+j]=cos(eff*THETA[j]); fc->tsa[p*16+j]=sin(eff*THETA[j]); } } } else if(!trigCacheGet(ids,S,fc->tca,fc->tsa)){ for(int p=0;p<S;p++){ double sig=posSig(p,ids,S); SIGA[p]=sig; for(int j=0;j<16;j++){ double eff=p + ALPHA[j]*(sig-p); if(POSEFF_CLAMP>0 && eff>POSEFF_CLAMP) eff=POSEFF_CLAMP; if(POSEFF_FLOOR>0 && sig>50 && eff<POSEFF_FLOOR) eff=POSEFF_FLOOR; fc->tca[p*16+j]=cos(eff*THETA[j]); fc->tsa[p*16+j]=sin(eff*THETA[j]); } } trigCachePut(ids,S,fc->tca,fc->tsa); }
  double *x=dalloc((size_t)S*E);
  int tokOff=OFFV[0];
  for(int p=0;p<S;p++){ int b=tokOff+ids[p]*E; for(int i=0;i<E;i++) x[p*E+i]=W[b+i]; }
  for(int l=0;l<2;l++){
    LayerCache *c=&fc->lc[l]; int base=3+l*7;
    c->xIn=x;
    if(PATCHB0_CAPSP>=0&&l==1&&PATCHB0_CAPSP<S){ for(int i=0;i<E;i++) PATCHB0_CAP[i]=c->xIn[PATCHB0_CAPSP*E+i]; }
    c->r1=dalloc(S); c->xn=dalloc((size_t)S*E);
    for(int p=0;p<S;p++) rmsF(W,OFFV[base+0],x,p*E,c->xn,p*E,c->r1,p);
    c->qkv=dalloc((size_t)S*3*E);
    for(int p=0;p<S;p++) mvF(W,OFFV[base+1],E,3*E,c->xn,p*E,c->qkv,p*3*E);
    c->qRaw=dalloc((size_t)S*E); c->kRaw=dalloc((size_t)S*E); c->vA=dalloc((size_t)S*E);
    c->qn=dalloc((size_t)S*E); c->kn=dalloc((size_t)S*E);
    c->rq=dalloc((size_t)S*H); c->rk=dalloc((size_t)S*H);
    c->qRo=dalloc((size_t)S*E); c->kRo=dalloc((size_t)S*E);
    for(int p=0;p<S;p++) for(int i=0;i<E;i++){
      c->qRaw[p*E+i]=c->qkv[p*3*E+i]; c->kRaw[p*E+i]=c->qkv[p*3*E+E+i]; c->vA[p*E+i]=c->qkv[p*3*E+2*E+i];
    }
    if(QKNORM){
      for(int p=0;p<S;p++) for(int h=0;h<H;h++){
        double sq=0,sk=0; int b=(p*H+h)*D;
        for(int d=0;d<D;d++){ sq+=c->qRaw[b+d]*c->qRaw[b+d]; sk+=c->kRaw[b+d]*c->kRaw[b+d]; }
        double rq=1.0/sqrt(sq/D+1e-6), rk=1.0/sqrt(sk/D+1e-6);
        c->rq[p*H+h]=rq; c->rk[p*H+h]=rk;
        for(int d=0;d<D;d++){ c->qn[b+d]=c->qRaw[b+d]*rq; c->kn[b+d]=c->kRaw[b+d]*rk; }
      }
    } else {
      memcpy(c->qn,c->qRaw,(size_t)S*E*sizeof(double)); memcpy(c->kn,c->kRaw,(size_t)S*E*sizeof(double));
    }
    for(int p=0;p<S;p++){
      for(int h=0;h<H;h++) for(int j=0;j<D/2;j++){
        double ca=fc->tca[p*16+j], sa=fc->tsa[p*16+j];
        int b=(p*H+h)*D+2*j;
        double e=c->qn[b], o=c->qn[b+1];
        c->qRo[b]=e*ca-o*sa; c->qRo[b+1]=e*sa+o*ca;
        e=c->kn[b]; o=c->kn[b+1];
        c->kRo[b]=e*ca-o*sa; c->kRo[b+1]=e*sa+o*ca;
      }
    }
    c->attn=dalloc((size_t)H*S*S); c->z=dalloc((size_t)S*E);
      if(HYBRID){
        if(LOOPK>1){ fprintf(stderr,"FATAL hybrid+loop unsupported\n"); exit(1); }
        if(D>64){ fprintf(stderr,"FATAL hybrid D>64\n"); exit(1); }
        hybridGateEnsure();
        c->hybK=dalloc((size_t)S*D); c->cursor=dalloc((size_t)S); c->alphaA=dalloc((size_t)S); c->betaA=dalloc((size_t)S); c->kHat=dalloc((size_t)S*D); c->hybInvn=dalloc((size_t)S); c->dMpre=dalloc((size_t)S*D*D); c->dMpost=dalloc((size_t)S*D*D);
        double INVh=1.0/sqrt((double)D)/ATTNTEMP;
        for(int p=0;p<S;p++) for(int jj=0;jj<D/2;jj++){
          double thZ=(ZEROPAIR1&&jj==1)?0:THETA[jj]; double ca=cos(p*thZ), sa=sin(p*thZ); int b=(p*H+0)*D+2*jj;
          double e=c->kn[b], o=c->kn[b+1];
          c->hybK[p*D+2*jj]=e*ca-o*sa; c->hybK[p*D+2*jj+1]=e*sa+o*ca;
        }
        double pc=0; double *hscores=dalloc((size_t)S);
        for(int t=0;t<S;t++){
          c->cursor[t]=pc;
          double qr[64];
          for(int jj=0;jj<D/2;jj++){ double thZ=(ZEROPAIR1&&jj==1)?0:THETA[jj]; double ca=cos(pc*thZ), sa=sin(pc*thZ); int b=(t*H+0)*D+2*jj; double e=c->qn[b],o=c->qn[b+1]; qr[2*jj]=e*ca-o*sa; qr[2*jj+1]=e*sa+o*ca; }
          double mx=-1e300;
          for(int j=0;j<=t;j++){ double s=0; for(int d=0;d<D;d++) s+=qr[d]*c->hybK[j*D+d]; s*=INVh; hscores[j]=s; if(s>mx)mx=s; }
          double sum=0; for(int j=0;j<=t;j++){ hscores[j]=exp(hscores[j]-mx); sum+=hscores[j]; }
          double pnx=0;
          for(int j=0;j<=t;j++){ double a=hscores[j]/sum; c->attn[(0*S+t)*S+j]=a; pnx+=a*(double)j; int vb=(j*H+0)*D; for(int d=0;d<D;d++) c->z[t*E+0*D+d]+=a*c->vA[vb+d]; }
          pc=PCFAKE?(PCFAKESLOPE*(double)(t+1)+PCFAKEINT):(ZEROCURSOR?0:pnx);
        }
        free(hscores);
        double *M=dalloc((size_t)D*D); double *Mk=dalloc((size_t)D); double *dvv=dalloc((size_t)D);
        for(int t=0;t<S;t++){
          int kb=(t*H+1)*D;
          double sq=0; for(int d=0;d<D;d++) sq+=c->kn[kb+d]*c->kn[kb+d];
          double inv=1.0/sqrt(sq+1e-12); c->hybInvn[t]=inv;
          double kk[64]; for(int d=0;d<D;d++){ kk[d]=c->kn[kb+d]*inv; c->kHat[t*D+d]=kk[d]; }
          double ua=0,ub=0; for(int i=0;i<E;i++){ double xv=c->xn[t*E+i]; ua+=GBUF[l*128+i]*xv; ub+=GBUF[l*128+64+i]*xv; }
          double al=hybSigmoid(ua+3.0), be=hybSigmoid(ub); c->alphaA[t]=al; c->betaA[t]=be;
          memcpy(c->dMpre+(size_t)t*D*D, M, (size_t)D*D*sizeof(double));
          for(int a2=0;a2<D;a2++){ double s2=0; for(int b2=0;b2<D;b2++) s2+=M[a2*D+b2]*kk[b2]; Mk[a2]=s2; dvv[a2]=c->vA[kb+a2]-al*Mk[a2]; }
          for(int a2=0;a2<D;a2++) for(int b2=0;b2<D;b2++) M[a2*D+b2]=al*M[a2*D+b2]+be*dvv[a2]*kk[b2];
          memcpy(c->dMpost+(size_t)t*D*D, M, (size_t)D*D*sizeof(double));
          int qb=(t*H+1)*D;
          for(int a2=0;a2<D;a2++){ double s2=0; for(int b2=0;b2<D;b2++) s2+=M[a2*D+b2]*c->qn[qb+b2]; c->z[t*E+1*D+a2]+=s2; }
        }
        free(M); free(Mk); free(dvv);
      } else {
    double *scores=dalloc(S);
    double INV=1.0/sqrt((double)D)/ATTNTEMP; // doc424 iter2 attntemp
    for(int h=0;h<H;h++) for(int i=0;i<S;i++){
      double mx=-1e300;
      for(int j=0;j<=i;j++){ double s=0; int qb=(i*H+h)*D, kb=(j*H+h)*D;
        for(int d=0;d<D;d++) s+=c->qRo[qb+d]*c->kRo[kb+d]; s*=INV; if(RELADDRK){ double dd=SIGA[i]-SIGA[j]; if(dd>=-8.0&&dd<=8.0) s+=cos(dd*0.39269908169872414); } if(l==1) s+=BLK1BIAS*(j==i-1?1.0:0.0); scores[j]=s; if(s>mx) mx=s; }
      double mxU=(EXACTSYM&&mx<0.0)?0.0:mx; double sum=EXACTSYM?(mx<0.0?1.0:exp(-mx)):0.0; for(int j=0;j<=i;j++){ scores[j]=exp(scores[j]-mxU); sum+=scores[j]; }
      int pmN=0; if(PATCH_ON&&l==PATCH_LAYER&&h==PATCH_HEAD){ for(int j=0;j<=i;j++) if(CURIDS&&CURIDS[j]==PATCH_TOK) pmN++; } for(int j=0;j<=i;j++){ double a=scores[j]/sum; if(pmN>0) a=(CURIDS&&CURIDS[j]==PATCH_TOK)?1.0/pmN:0.0; c->attn[(h*S+i)*S+j]=a; int vb=(j*H+h)*D;
        for(int d=0;d<D;d++) c->z[i*E+h*D+d]+=a*c->vA[vb+d]; }
    }
    free(scores);
      }
    double *attnout=dalloc((size_t)S*E);
    for(int p=0;p<S;p++) mvF(W,OFFV[base+2],E,E,c->z,p*E,attnout,p*E);
    if(PATCHATTN_CAPSP>=0&&l==1&&PATCHATTN_CAPSP<S){ for(int i=0;i<E;i++) PATCHATTN_CAP[i]=attnout[PATCHATTN_CAPSP*E+i]; }
    c->x1=dalloc((size_t)S*E);
    for(int i=0;i<S*E;i++) c->x1[i]=x[i]+attnout[i];
    if(PATCHPA0_CAPSP>=0&&l==0&&PATCHPA0_CAPSP<S){ for(int i=0;i<E;i++) PATCHPA0_CAP[i]=c->x1[PATCHPA0_CAPSP*E+i]; }
    free(attnout);
    if(PATCHX1_ON&&l==1&&PATCHX1_SP>=0&&PATCHX1_SP<S){ for(int i=0;i<E;i++) c->x1[PATCHX1_SP*E+i]+=PATCHX1_DELTA*PATCHX1_U[i]; }
    c->r2=dalloc(S); c->yn=dalloc((size_t)S*E);
    for(int p=0;p<S;p++) rmsF(W,OFFV[base+3],c->x1,p*E,c->yn,p*E,c->r2,p);
    if(PATCHYN0_CAPSP>=0&&l==0&&PATCHYN0_CAPSP<S){ for(int i=0;i<E;i++) PATCHYN0_CAP[i]=c->yn[PATCHYN0_CAPSP*E+i]; }
    if(PATCHYN_ON&&l==1&&PATCHYN_SP>=0&&PATCHYN_SP<S){ for(int i=0;i<E;i++) c->yn[PATCHYN_SP*E+i]+=PATCHYN_DELTA*PATCHYN_U[i]; }
    c->gate=dalloc((size_t)S*F); c->up=dalloc((size_t)S*F); c->hid=dalloc((size_t)S*F);
    for(int p=0;p<S;p++){
      int yb=p*E;
      for(int o=0;o<F;o++){ double sg=0,su=0; int ro=o*E;
        for(int i=0;i<E;i++){ double xv=c->yn[yb+i]; sg+=W[OFFV[base+4]+ro+i]*xv; su+=W[OFFV[base+5]+ro+i]*xv; }
        c->gate[p*F+o]=sg; c->up[p*F+o]=su; c->hid[p*F+o]=silu(sg)*su; }
    }
    if(CLAMPB==l){ for(int p=0;p<S;p++){ double mn=0; for(int o=0;o<F;o++) mn+=c->hid[p*F+o]; c->hid[p*F+CLAMPU]=mn/F; } } // doc294 clampunit mean-set (default off: bit-exact)
        if(PATCHHID_ON&&l==1&&PATCHHID_SP>=0&&PATCHHID_SP<S){ if(PATCHHID_FULL){ for(int i=0;i<F;i++) c->hid[PATCHHID_SP*F+i]=PATCHHID_ROW[i]; } else { for(int i=0;i<F;i++) c->hid[PATCHHID_SP*F+i]+=PATCHHID_DELTA*PATCHHID_U[i]; } }
    double *mlpout=dalloc((size_t)S*E);
    for(int p=0;p<S;p++) mvF(W,OFFV[base+6],F,E,c->hid,p*F,mlpout,p*E);
    if(PATCHMLP_CAPSP>=0&&l==1&&PATCHMLP_CAPSP<S){ for(int i=0;i<E;i++) PATCHMLP_CAP[i]=mlpout[PATCHMLP_CAPSP*E+i]; }
    if(PATCHHID_CAPSP>=0&&l==1&&PATCHHID_CAPSP<S){ for(int i=0;i<F;i++) PATCHHID_CAP[i]=c->hid[PATCHHID_CAPSP*F+i]; }
    if(PATCHHID0_CAPSP>=0&&l==0&&PATCHHID0_CAPSP<S){ for(int i=0;i<F;i++) PATCHHID0_CAP[i]=c->hid[PATCHHID0_CAPSP*F+i]; }
    if(PATCHG0_CAPSP>=0&&l==0&&PATCHG0_CAPSP<S){ for(int i=0;i<F;i++) PATCHG0_CAP[i]=c->gate[PATCHG0_CAPSP*F+i]; }
    if(PATCHU0_CAPSP>=0&&l==0&&PATCHU0_CAPSP<S){ for(int i=0;i<F;i++) PATCHU0_CAP[i]=c->up[PATCHU0_CAPSP*F+i]; }
    if(PATCHMLP_ON&&l==1&&PATCHMLP_SP>=0&&PATCHMLP_SP<S){ for(int i=0;i<E;i++) mlpout[PATCHMLP_SP*E+i]+=PATCHMLP_SCALE*(PATCHMLP_ROW[i]-mlpout[PATCHMLP_SP*E+i]); }
    if(PATCHX1R_CAPSP>=0&&l==1&&PATCHX1R_CAPSP<S){ for(int i=0;i<E;i++) PATCHX1R_CAP[i]=c->x1[PATCHX1R_CAPSP*E+i]; }
    if(PATCHX1R_ON&&l==1&&PATCHX1R_SP>=0&&PATCHX1R_SP<S){ for(int i=0;i<E;i++) c->x1[PATCHX1R_SP*E+i]=PATCHX1R_ROW[i]; }
    double *xn2=dalloc((size_t)S*E);
    for(int i=0;i<S*E;i++){ double bb=1.0; if(PATCHMLP_ON&&l==1&&PATCHMLP_SP>=0&&i/E==PATCHMLP_SP) bb=PATCHBETA; xn2[i]=bb*c->x1[i]+mlpout[i]; }
    free(mlpout);
    c->xOut=xn2; x=xn2;
    if(PATCHST1_ON&&l==0&&PATCHST1_SP>=0&&PATCHST1_SP<S){ for(int i=0;i<E;i++) x[PATCHST1_SP*E+i]+=PATCHST1_DELTA*PATCHST1_U[i]; }
  }
  fc->xFinal=x;
  fc->rF=dalloc(S); fc->xnF=dalloc((size_t)S*E); fc->logits=dalloc((size_t)S*V);
  for(int p=0;p<S;p++){ rmsF(W,OFFV[1],x,p*E,fc->xnF,p*E,fc->rF,p); mvF(W,OFFV[2],E,V,fc->xnF,p*E,fc->logits,p*V); }
}
static void freeFwd(FwdCache*fc){
  for(int l=0;l<2;l++){ LayerCache*c=&fc->lc[l];
    if(l==0) free(c->xIn); free(c->r1); free(c->xn); free(c->qkv); free(c->qRaw); free(c->kRaw);
    free(c->qn); free(c->kn); free(c->rq); free(c->rk); free(c->qRo); free(c->kRo);
    free(c->vA); free(c->attn); free(c->z); free(c->x1); free(c->r2); free(c->yn);
    free(c->gate); free(c->up); free(c->hid); free(c->xOut); free(c->hybK); free(c->cursor); free(c->alphaA); free(c->betaA); free(c->kHat); free(c->hybInvn); free(c->dMpre); free(c->dMpost); }
  free(fc->xnF); free(fc->rF); free(fc->logits); free(fc->tca); free(fc->tsa);
  memset(fc,0,sizeof(*fc));
}
static double lossOnly(const double*W,const int*ids,int S,const int*lossPos,const int*lossTok,int nPos){
  FwdCache fc; memset(&fc,0,sizeof(fc)); forwardAll(W,ids,S,&fc);
  double loss=0, sumW=0;
  for(int k=0;k<nPos;k++){
    int pos=lossPos[k], tok=lossTok[k]; double wk=posWeight(tok); sumW+=wk; double mx=-1e300;
    for(int t=0;t<V;t++) if(fc.logits[pos*V+t]>mx) mx=fc.logits[pos*V+t];
    double sum=0; for(int t=0;t<V;t++) sum+=exp(fc.logits[pos*V+t]-mx);
    loss += wk*(-(fc.logits[pos*V+tok]-mx-log(sum)));
  }
  if(AUXCURSOR>0){ int aEq=-1,aNl=-1,aWid=0,aNsup=0; for(int ii=0;ii<S;ii++){ if(ids[ii]==12&&aEq<0)aEq=ii; if(ids[ii]==0&&aEq>=0&&aNl<0)aNl=ii; } if(aNl<0)aNl=S; if(aEq>=3){ aWid=(aEq-1)/2; if(aWid>=1&&aNl>aEq)aNsup=aNl-aEq; } if(aNsup>0){ double aV=0; for(int li2=0;li2<2;li2++){ double *cur=fc.lc[li2].cursor; if(!cur)continue; for(int t=aEq;t<aNl;t++){ int cc=(t-aEq)/3; if(cc>aWid-1)cc=aWid-1; double tg=(double)(aWid-1-cc); double err=cur[t]-tg; aV+=err*err; } } loss+=AUXCURSOR*aV/(double)aNsup*sumW; } }
  freeFwd(&fc);
  return loss/sumW;
}
// gradOut: if accum==0 overwrite semantics are caller's via zeroGrad before; here always ADDS into gradOut
// (caller zeroGrads first  the accumulation discipline is itself under test in test-accum).
static double lossGrad(const double*W,const int*ids,int S,const int*lossPos,const int*lossTok,int nPos,double*grad){
  FwdCache fc; memset(&fc,0,sizeof(fc)); forwardAll(W,ids,S,&fc);
  double sumW=0; for(int k=0;k<nPos;k++) sumW+=posWeight(lossTok[k]);
  double invN=1.0/sumW, loss=0; double auxTot=0;
  double *dlogits=dalloc((size_t)S*V);
  double ex[13];
  for(int k=0;k<nPos;k++){
    int pos=lossPos[k], tok=lossTok[k]; double wk=posWeight(tok)*invN; double mx=-1e300;
    for(int t=0;t<V;t++) if(fc.logits[pos*V+t]>mx) mx=fc.logits[pos*V+t];
    double sum=0; for(int t=0;t<V;t++){ ex[t]=exp(fc.logits[pos*V+t]-mx); sum+=ex[t]; }
    loss += posWeight(tok)*(-(fc.logits[pos*V+tok]-mx-log(sum)));
    for(int t=0;t<V;t++) dlogits[pos*V+t]=(ex[t]/sum)*wk;
    dlogits[pos*V+tok]-=wk;
  }
  if(HYBRID&&TEACHMODE&&TEACHLOGITS_CUR){ double _sca=(1.0-TEACH_ALPHA); for(int i=0;i<S*V;i++) dlogits[i]*=_sca; double _T=TEACH_TEMP; double _numS=0; const double*_tl=TEACHLOGITS_CUR; for(int k=0;k<nPos;k++){ int pos=lossPos[k]; double wk=posWeight(lossTok[k]); double pt[13],ps[13]; double mt=-1e300,ms=-1e300; for(int t=0;t<V;t++){ if(_tl[pos*V+t]/_T>mt)mt=_tl[pos*V+t]/_T; if(fc.logits[pos*V+t]/_T>ms)ms=fc.logits[pos*V+t]/_T; } double st=0,ss=0; for(int t=0;t<V;t++){ pt[t]=exp(_tl[pos*V+t]/_T-mt); st+=pt[t]; ps[t]=exp(fc.logits[pos*V+t]/_T-ms); ss+=ps[t]; } for(int t=0;t<V;t++){ pt[t]/=st; ps[t]/=ss; } double ces=0; for(int t=0;t<V;t++) ces+=-pt[t]*(fc.logits[pos*V+t]/_T-ms-log(ss)); _numS+=wk*ces; double cf=TEACH_ALPHA*wk/sumW/_T; for(int t=0;t<V;t++) dlogits[pos*V+t]+=cf*(ps[t]-pt[t]); } loss=_sca*loss*invN+TEACH_ALPHA*(_numS/sumW); } else loss*=invN;
  double *dxnF=dalloc((size_t)S*E);
  double dl[13];
  for(int p=0;p<S;p++){ for(int t=0;t<V;t++) dl[t]=dlogits[p*V+t]; mvB(W,OFFV[2],E,V,fc.xnF,p*E,dl,grad,dxnF,p*E); }
  free(dlogits);
  double *dx=dalloc((size_t)S*E);
  for(int p=0;p<S;p++) rmsB(W,OFFV[1],fc.xFinal,p*E,dxnF,p*E,fc.rF,p,grad,dx,p*E);
  free(dxnF);
  double INV=1.0/sqrt((double)D)/ATTNTEMP; // doc424 iter2 attntemp
  for(int li=1;li>=0;li--){
    LayerCache *c=&fc.lc[li]; int base=3+li*7;
    double *dmlp=dalloc((size_t)S*E); for(int i=0;i<S*E;i++) dmlp[i]=dx[i];
    double *dhid=dalloc((size_t)S*F);
    double dE_[64];
    for(int p=0;p<S;p++){ for(int i=0;i<E;i++) dE_[i]=dmlp[p*E+i]; mvB(W,OFFV[base+6],F,E,c->hid,p*F,dE_,grad,dhid,p*F); }
    free(dmlp);
    double *dgate=dalloc((size_t)S*F), *dup=dalloc((size_t)S*F);
    for(int i=0;i<S*F;i++){ dup[i]=dhid[i]*silu(c->gate[i]); dgate[i]=dhid[i]*c->up[i]*dsilu(c->gate[i]); }
    free(dhid);
    double *dyn=dalloc((size_t)S*E);
    { double *d1=dalloc(F), *d2=dalloc(F);
      for(int p=0;p<S;p++){
        for(int i=0;i<F;i++){ d1[i]=dgate[p*F+i]; d2[i]=dup[p*F+i]; }
        mvB(W,OFFV[base+4],E,F,c->yn,p*E,d1,grad,dyn,p*E);
        mvB(W,OFFV[base+5],E,F,c->yn,p*E,d2,grad,dyn,p*E);
      }
      free(d1); free(d2); }
    free(dgate); free(dup);
    double *dx1fromYn=dalloc((size_t)S*E);
    for(int p=0;p<S;p++){ for(int i=0;i<E;i++) dE_[i]=dyn[p*E+i]; rmsB(W,OFFV[base+3],c->x1,p*E,dE_,0,c->r2,p,grad,dx1fromYn,p*E); }
    free(dyn);
    double *dx1=dalloc((size_t)S*E);
    for(int i=0;i<S*E;i++) dx1[i]=dx[i]+dx1fromYn[i];
    free(dx1fromYn); free(dx);
    double *dz=dalloc((size_t)S*E);
    for(int p=0;p<S;p++){ for(int i=0;i<E;i++) dE_[i]=dx1[p*E+i]; mvB(W,OFFV[base+2],E,E,c->z,p*E,dE_,grad,dz,p*E); }
    double *dqRo=NULL,*dkRo=NULL,*dvA=dalloc((size_t)S*E),*dqRaw=dalloc((size_t)S*E),*dkRaw=dalloc((size_t)S*E),*dqn=dalloc((size_t)S*E),*dkn=dalloc((size_t)S*E),*dxnGate=NULL;
    if(!HYBRID){ dqRo=dalloc((size_t)S*E); dkRo=dalloc((size_t)S*E); }
    if(HYBRID){
      hybridGateEnsure();
      if(!TLG) TLG=dalloc(256);
      if(li==1) memset(TLG,0,256*sizeof(double));
      dxnGate=dalloc((size_t)S*E);
      double INVh=1.0/sqrt((double)D)/ATTNTEMP;
      double *dkRoH=dalloc((size_t)S*D); double *dAh=dalloc((size_t)S);
      double dpNext=0; int auxEq=-1,auxNl=-1,auxWid=0,auxNsup=0; if(AUXCURSOR>0){ for(int ii=0;ii<S;ii++){ if(ids[ii]==12&&auxEq<0)auxEq=ii; if(ids[ii]==0&&auxEq>=0&&auxNl<0)auxNl=ii; } if(auxNl<0)auxNl=S; if(auxEq>=3){ auxWid=(auxEq-1)/2; if(auxWid>=1&&auxNl>auxEq)auxNsup=auxNl-auxEq; } }
      for(int t=S-1;t>=0;t--){
        double pc=c->cursor[t]; int qb=(t*H+0)*D;
        double qr[64];
        for(int jj=0;jj<D/2;jj++){ double ca=cos(pc*THETA[jj]),sa=sin(pc*THETA[jj]); double e=c->qn[qb+2*jj],o=c->qn[qb+2*jj+1]; qr[2*jj]=e*ca-o*sa; qr[2*jj+1]=e*sa+o*ca; }
        double dot=0;
        for(int j=0;j<=t;j++){ double s2=0; for(int d=0;d<D;d++) s2+=dz[t*E+0*D+d]*c->vA[(j*H+0)*D+d]; s2+=dpNext*(double)j; dAh[j]=s2; dot+=c->attn[(0*S+t)*S+j]*s2; }
        double dqrot[64]; for(int d=0;d<D;d++) dqrot[d]=0;
        for(int j=0;j<=t;j++){ double a=c->attn[(0*S+t)*S+j]; double ds=a*(dAh[j]-dot);
          for(int d=0;d<D;d++){ dvA[(j*H+0)*D+d]+=a*dz[t*E+0*D+d]; dqrot[d]+=INVh*ds*c->hybK[j*D+d]; dkRoH[j*D+d]+=INVh*ds*qr[d]; }
        }
        double dpc=0;
        for(int jj=0;jj<D/2;jj++){ double ca=cos(pc*THETA[jj]),sa=sin(pc*THETA[jj]); double e=c->qn[qb+2*jj],o=c->qn[qb+2*jj+1];
          dpc+=THETA[jj]*( dqrot[2*jj]*(-e*sa-o*ca) + dqrot[2*jj+1]*(e*ca-o*sa) );
          dqn[qb+2*jj]=dqrot[2*jj]*ca+dqrot[2*jj+1]*sa; dqn[qb+2*jj+1]=-dqrot[2*jj]*sa+dqrot[2*jj+1]*ca;
        }
        if(AUXCURSOR>0&&auxNsup>0&&t>=auxEq&&t<auxNl){ int cc=(t-auxEq)/3; if(cc>auxWid-1)cc=auxWid-1; double tg=(double)(auxWid-1-cc); double err=pc-tg; dpc+=2.0*AUXCURSOR*err/(double)auxNsup; auxTot+=AUXCURSOR*err*err/(double)auxNsup; AUXMSE_ACC+=err*err; AUXMSE_N++; } dpNext=dpc; // doc606
      }
      for(int j=0;j<S;j++){ int kb=(j*H+0)*D; for(int jj=0;jj<D/2;jj++){ double ca=cos(j*THETA[jj]),sa=sin(j*THETA[jj]); double da=dkRoH[j*D+2*jj],db=dkRoH[j*D+2*jj+1]; dkn[kb+2*jj]=da*ca+db*sa; dkn[kb+2*jj+1]=-da*sa+db*ca; } }
      free(dkRoH); free(dAh);
      double *dM=dalloc((size_t)D*D); double *Gk=dalloc((size_t)D); double *ddv=dalloc((size_t)D); double *dkh=dalloc((size_t)D);
      for(int t=S-1;t>=0;t--){
        int kb=(t*H+1)*D; int qb=(t*H+1)*D;
        double *Mpost=c->dMpost+(size_t)t*D*D; double *Mpre=c->dMpre+(size_t)t*D*D;
        for(int b2=0;b2<D;b2++){ double s2=0; for(int a2=0;a2<D;a2++) s2+=Mpost[a2*D+b2]*dz[t*E+1*D+a2]; dqn[qb+b2]+=s2; }
        for(int a2=0;a2<D;a2++) for(int b2=0;b2<D;b2++) dM[a2*D+b2]+=dz[t*E+1*D+a2]*c->qn[qb+b2];
        double al=c->alphaA[t], be=c->betaA[t];
        double *kk=&c->kHat[t*D];
        for(int a2=0;a2<D;a2++){ double s2=0; for(int b2=0;b2<D;b2++) s2+=dM[a2*D+b2]*kk[b2]; Gk[a2]=s2; }
        double Mk2[64]; double dvv2[64];
        for(int a2=0;a2<D;a2++){ double s2=0; for(int b2=0;b2<D;b2++) s2+=Mpre[a2*D+b2]*kk[b2]; Mk2[a2]=s2; dvv2[a2]=c->vA[kb+a2]-al*s2; }
        for(int a2=0;a2<D;a2++) ddv[a2]=be*Gk[a2];
        double dal=0,dbe=0;
        for(int a2=0;a2<D;a2++){ dal+=-ddv[a2]*Mk2[a2]; dbe+=Gk[a2]*dvv2[a2]; for(int b2=0;b2<D;b2++) dal+=dM[a2*D+b2]*Mpre[a2*D+b2]; }
        double dua=dal*al*(1-al), dub=dbe*be*(1-be);
        for(int i=0;i<E;i++){ double xv=c->xn[t*E+i]; TLG[li*128+i]+=dua*xv; TLG[li*128+64+i]+=dub*xv; dxnGate[t*E+i]+=dua*GBUF[li*128+i]+dub*GBUF[li*128+64+i]; }
        for(int b2=0;b2<D;b2++){ double s2=0,s3=0; for(int a2=0;a2<D;a2++){ s2+=dvv2[a2]*dM[a2*D+b2]; s3+=ddv[a2]*Mpre[a2*D+b2]; } dkh[b2]=be*s2-al*s3; }
        double invn=c->hybInvn[t];
        double kdot=0; for(int b2=0;b2<D;b2++) kdot+=dkh[b2]*kk[b2];
        for(int b2=0;b2<D;b2++) dkn[kb+b2]+=invn*(dkh[b2]-kk[b2]*kdot);
        for(int a2=0;a2<D;a2++) dvA[kb+a2]+=ddv[a2];
        for(int a2=0;a2<D;a2++) for(int b2=0;b2<D;b2++) dM[a2*D+b2]=al*dM[a2*D+b2]-al*ddv[a2]*kk[b2];
      }
      free(dM); free(Gk); free(ddv); free(dkh);
      if(li==0){
        #pragma omp critical
        { for(int i=0;i<256;i++) GGRAD[i]+=TLG[i]; }
        memset(TLG,0,256*sizeof(double));
      }
    } else {
    double *dA=dalloc(S);
    for(int h=0;h<H;h++){
      for(int i=0;i<S;i++){
        double dot=0;
        for(int j=0;j<=i;j++){ double s=0; for(int d=0;d<D;d++) s+=dz[i*E+h*D+d]*c->vA[(j*H+h)*D+d]; dA[j]=s; dot+=c->attn[(h*S+i)*S+j]*s; }
        for(int j=0;j<=i;j++){
          double a=c->attn[(h*S+i)*S+j]; double ds=a*(dA[j]-dot);
          for(int d=0;d<D;d++){
            dvA[(j*H+h)*D+d]+=a*dz[i*E+h*D+d];
            dqRo[(i*H+h)*D+d]+=INV*ds*c->kRo[(j*H+h)*D+d];
            dkRo[(j*H+h)*D+d]+=INV*ds*c->qRo[(i*H+h)*D+d];
          }
        }
      }
    }
    free(dA);
        // rope backward into normed-space grads, then optional qknorm backward
        for(int p=0;p<S;p++){
      for(int h=0;h<H;h++) for(int j=0;j<D/2;j++){
        double ca=fc.tca[p*16+j], sa=fc.tsa[p*16+j];
        int b=(p*H+h)*D+2*j;
        double da=dqRo[b], db=dqRo[b+1];
        dqn[b]=da*ca+db*sa; dqn[b+1]=-da*sa+db*ca;
        double ea=dkRo[b], eb=dkRo[b+1];
        dkn[b]=ea*ca+eb*sa; dkn[b+1]=-ea*sa+eb*ca;
      }
    }
    
    }
    free(dqRo); free(dkRo);
    if(QKNORM){
      for(int p=0;p<S;p++) for(int h=0;h<H;h++){
        int b=(p*H+h)*D;
        double sq=0, sk=0; for(int d=0;d<D;d++){ sq+=dqn[b+d]*c->qRaw[b+d]; sk+=dkn[b+d]*c->kRaw[b+d]; }
        double rq=c->rq[p*H+h], rk=c->rk[p*H+h];
        for(int d=0;d<D;d++){
          dqRaw[b+d]=rq*dqn[b+d] - c->qRaw[b+d]*(rq*rq*rq/D)*sq;
          dkRaw[b+d]=rk*dkn[b+d] - c->kRaw[b+d]*(rk*rk*rk/D)*sk;
        }
      }
    } else { memcpy(dqRaw,dqn,(size_t)S*E*sizeof(double)); memcpy(dkRaw,dkn,(size_t)S*E*sizeof(double)); }
    free(dqn); free(dkn);
    double *dqkv=dalloc((size_t)S*3*E);
    for(int p=0;p<S;p++) for(int i=0;i<E;i++){ dqkv[p*3*E+i]=dqRaw[p*E+i]; dqkv[p*3*E+E+i]=dkRaw[p*E+i]; dqkv[p*3*E+2*E+i]=dvA[p*E+i]; }
    free(dqRaw); free(dkRaw); free(dvA);
    double *dxn=dalloc((size_t)S*E);
    for(int p=0;p<S;p++){ double *d=dalloc(3*E); for(int i=0;i<3*E;i++) d[i]=dqkv[p*3*E+i]; mvB(W,OFFV[base+1],E,3*E,c->xn,p*E,d,grad,dxn,p*E); free(d); }
    if(HYBRID&&dxnGate){ for(int i=0;i<S*E;i++) dxn[i]+=dxnGate[i]; free(dxnGate); dxnGate=NULL; }
    free(dqkv);
    double *dxIn=dalloc((size_t)S*E);
    for(int i=0;i<S*E;i++) dxIn[i]=dx1[i];
    for(int p=0;p<S;p++){ for(int i=0;i<E;i++) dE_[i]=dxn[p*E+i]; rmsB(W,OFFV[base+0],c->xIn,p*E,dE_,0,c->r1,p,grad,dxIn,p*E); }
    free(dxn); free(dx1); free(dz);
    dx=dxIn;
  }
  for(int p=0;p<S;p++) for(int i=0;i<E;i++) grad[OFFV[0]+ids[p]*E+i]+=dx[p*E+i];
  free(dx);
  freeFwd(&fc);
  AUXTOT_LAST=auxTot; return loss+auxTot; // doc606
}
static void zeroGrad(double*g){ memset(g,0,(size_t)NPARAM*sizeof(double)); }


static double* blocksBackwardG(const double*W,LayerCache*lc,const double*tca,const double*tsa,int S,double*dx_final,double*grad){
  double INV=1.0/sqrt((double)D)/ATTNTEMP; // doc424 iter2 attntemp
  double *dx=dx_final;
  for(int li=1;li>=0;li--){
    LayerCache *c=&lc[li]; int base=3+li*7;
    double *dmlp=dalloc((size_t)S*E); for(int i=0;i<S*E;i++) dmlp[i]=dx[i];
    double *dhid=dalloc((size_t)S*F);
    double dE_[64];
    for(int p=0;p<S;p++){ for(int i=0;i<E;i++) dE_[i]=dmlp[p*E+i]; mvB(W,OFFV[base+6],F,E,c->hid,p*F,dE_,grad,dhid,p*F); }
    free(dmlp);
    double *dgate=dalloc((size_t)S*F), *dup=dalloc((size_t)S*F);
    for(int i=0;i<S*F;i++){ dup[i]=dhid[i]*silu(c->gate[i]); dgate[i]=dhid[i]*c->up[i]*dsilu(c->gate[i]); }
    free(dhid);
    double *dyn=dalloc((size_t)S*E);
    { double *d1=dalloc(F), *d2=dalloc(F);
      for(int p=0;p<S;p++){
        for(int i=0;i<F;i++){ d1[i]=dgate[p*F+i]; d2[i]=dup[p*F+i]; }
        mvB(W,OFFV[base+4],E,F,c->yn,p*E,d1,grad,dyn,p*E);
        mvB(W,OFFV[base+5],E,F,c->yn,p*E,d2,grad,dyn,p*E);
      }
      free(d1); free(d2); }
    free(dgate); free(dup);
    double *dx1fromYn=dalloc((size_t)S*E);
    for(int p=0;p<S;p++){ for(int i=0;i<E;i++) dE_[i]=dyn[p*E+i]; rmsB(W,OFFV[base+3],c->x1,p*E,dE_,0,c->r2,p,grad,dx1fromYn,p*E); }
    free(dyn);
    double *dx1=dalloc((size_t)S*E);
    for(int i=0;i<S*E;i++) dx1[i]=dx[i]+dx1fromYn[i];
    free(dx1fromYn); free(dx);
    double *dz=dalloc((size_t)S*E);
    for(int p=0;p<S;p++){ for(int i=0;i<E;i++) dE_[i]=dx1[p*E+i]; mvB(W,OFFV[base+2],E,E,c->z,p*E,dE_,grad,dz,p*E); }
    double *dqRo=dalloc((size_t)S*E), *dkRo=dalloc((size_t)S*E), *dvA=dalloc((size_t)S*E);
    double *dA=dalloc(S);
    for(int h=0;h<H;h++){
      for(int i=0;i<S;i++){
        double dot=0;
        for(int j=0;j<=i;j++){ double s=0; for(int d=0;d<D;d++) s+=dz[i*E+h*D+d]*c->vA[(j*H+h)*D+d]; dA[j]=s; dot+=c->attn[(h*S+i)*S+j]*s; }
        for(int j=0;j<=i;j++){
          double a=c->attn[(h*S+i)*S+j]; double ds=a*(dA[j]-dot);
          for(int d=0;d<D;d++){
            dvA[(j*H+h)*D+d]+=a*dz[i*E+h*D+d];
            dqRo[(i*H+h)*D+d]+=INV*ds*c->kRo[(j*H+h)*D+d];
            dkRo[(j*H+h)*D+d]+=INV*ds*c->qRo[(i*H+h)*D+d];
          }
        }
      }
    }
    free(dA);
    double *dqRaw=dalloc((size_t)S*E), *dkRaw=dalloc((size_t)S*E);
    // rope backward into normed-space grads, then optional qknorm backward
    double *dqn=dalloc((size_t)S*E), *dkn=dalloc((size_t)S*E);
    for(int p=0;p<S;p++){
      for(int h=0;h<H;h++) for(int j=0;j<D/2;j++){
        double ca=tca[p*16+j], sa=tsa[p*16+j];
        int b=(p*H+h)*D+2*j;
        double da=dqRo[b], db=dqRo[b+1];
        dqn[b]=da*ca+db*sa; dqn[b+1]=-da*sa+db*ca;
        double ea=dkRo[b], eb=dkRo[b+1];
        dkn[b]=ea*ca+eb*sa; dkn[b+1]=-ea*sa+eb*ca;
      }
    }
    free(dqRo); free(dkRo);
    if(QKNORM){
      for(int p=0;p<S;p++) for(int h=0;h<H;h++){
        int b=(p*H+h)*D;
        double sq=0, sk=0; for(int d=0;d<D;d++){ sq+=dqn[b+d]*c->qRaw[b+d]; sk+=dkn[b+d]*c->kRaw[b+d]; }
        double rq=c->rq[p*H+h], rk=c->rk[p*H+h];
        for(int d=0;d<D;d++){
          dqRaw[b+d]=rq*dqn[b+d] - c->qRaw[b+d]*(rq*rq*rq/D)*sq;
          dkRaw[b+d]=rk*dkn[b+d] - c->kRaw[b+d]*(rk*rk*rk/D)*sk;
        }
      }
    } else { memcpy(dqRaw,dqn,(size_t)S*E*sizeof(double)); memcpy(dkRaw,dkn,(size_t)S*E*sizeof(double)); }
    free(dqn); free(dkn);
    double *dqkv=dalloc((size_t)S*3*E);
    for(int p=0;p<S;p++) for(int i=0;i<E;i++){ dqkv[p*3*E+i]=dqRaw[p*E+i]; dqkv[p*3*E+E+i]=dkRaw[p*E+i]; dqkv[p*3*E+2*E+i]=dvA[p*E+i]; }
    free(dqRaw); free(dkRaw); free(dvA);
    double *dxn=dalloc((size_t)S*E);
    for(int p=0;p<S;p++){ double *d=dalloc(3*E); for(int i=0;i<3*E;i++) d[i]=dqkv[p*3*E+i]; mvB(W,OFFV[base+1],E,3*E,c->xn,p*E,d,grad,dxn,p*E); free(d); }
    free(dqkv);
    double *dxIn=dalloc((size_t)S*E);
    for(int i=0;i<S*E;i++) dxIn[i]=dx1[i];
    for(int p=0;p<S;p++){ for(int i=0;i<E;i++) dE_[i]=dxn[p*E+i]; rmsB(W,OFFV[base+0],c->xIn,p*E,dE_,0,c->r1,p,grad,dxIn,p*E); }
    free(dxn); free(dx1); free(dz);
    dx=dxIn;
  }
  return dx;
}
static double* blocksForwardG(const double*W,double*x_in,LayerCache*lc,const double*tca,const double*tsa,int S){
  double *x=x_in;
  for(int l=0;l<2;l++){
    LayerCache *c=&lc[l]; int base=3+l*7;
    c->xIn=x;
    c->r1=dalloc(S); c->xn=dalloc((size_t)S*E);
    for(int p=0;p<S;p++) rmsF(W,OFFV[base+0],x,p*E,c->xn,p*E,c->r1,p);
    c->qkv=dalloc((size_t)S*3*E);
    for(int p=0;p<S;p++) mvF(W,OFFV[base+1],E,3*E,c->xn,p*E,c->qkv,p*3*E);
    c->qRaw=dalloc((size_t)S*E); c->kRaw=dalloc((size_t)S*E); c->vA=dalloc((size_t)S*E);
    c->qn=dalloc((size_t)S*E); c->kn=dalloc((size_t)S*E);
    c->rq=dalloc((size_t)S*H); c->rk=dalloc((size_t)S*H);
    c->qRo=dalloc((size_t)S*E); c->kRo=dalloc((size_t)S*E);
    for(int p=0;p<S;p++) for(int i=0;i<E;i++){
      c->qRaw[p*E+i]=c->qkv[p*3*E+i]; c->kRaw[p*E+i]=c->qkv[p*3*E+E+i]; c->vA[p*E+i]=c->qkv[p*3*E+2*E+i];
    }
    if(QKNORM){
      for(int p=0;p<S;p++) for(int h=0;h<H;h++){
        double sq=0,sk=0; int b=(p*H+h)*D;
        for(int d=0;d<D;d++){ sq+=c->qRaw[b+d]*c->qRaw[b+d]; sk+=c->kRaw[b+d]*c->kRaw[b+d]; }
        double rq=1.0/sqrt(sq/D+1e-6), rk=1.0/sqrt(sk/D+1e-6);
        c->rq[p*H+h]=rq; c->rk[p*H+h]=rk;
        for(int d=0;d<D;d++){ c->qn[b+d]=c->qRaw[b+d]*rq; c->kn[b+d]=c->kRaw[b+d]*rk; }
      }
    } else {
      memcpy(c->qn,c->qRaw,(size_t)S*E*sizeof(double)); memcpy(c->kn,c->kRaw,(size_t)S*E*sizeof(double));
    }
    for(int p=0;p<S;p++){
      for(int h=0;h<H;h++) for(int j=0;j<D/2;j++){
        double ca=tca[p*16+j], sa=tsa[p*16+j];
        int b=(p*H+h)*D+2*j;
        double e=c->qn[b], o=c->qn[b+1];
        c->qRo[b]=e*ca-o*sa; c->qRo[b+1]=e*sa+o*ca;
        e=c->kn[b]; o=c->kn[b+1];
        c->kRo[b]=e*ca-o*sa; c->kRo[b+1]=e*sa+o*ca;
      }
    }
    c->attn=dalloc((size_t)H*S*S); c->z=dalloc((size_t)S*E);
    double *scores=dalloc(S);
    double INV=1.0/sqrt((double)D)/ATTNTEMP; // doc424 iter2 attntemp
    for(int h=0;h<H;h++) for(int i=0;i<S;i++){
      double mx=-1e300;
      for(int j=0;j<=i;j++){ double s=0; int qb=(i*H+h)*D, kb=(j*H+h)*D;
        for(int d=0;d<D;d++) s+=c->qRo[qb+d]*c->kRo[kb+d]; s*=INV; if(RELADDRK){ double dd=SIGA[i]-SIGA[j]; if(dd>=-8.0&&dd<=8.0) s+=cos(dd*0.39269908169872414); } if(l==1) s+=BLK1BIAS*(j==i-1?1.0:0.0); scores[j]=s; if(s>mx) mx=s; }
      double mxU=(EXACTSYM&&mx<0.0)?0.0:mx; double sum=EXACTSYM?(mx<0.0?1.0:exp(-mx)):0.0; for(int j=0;j<=i;j++){ scores[j]=exp(scores[j]-mxU); sum+=scores[j]; }
      int pmN=0; if(PATCH_ON&&l==PATCH_LAYER&&h==PATCH_HEAD){ for(int j=0;j<=i;j++) if(CURIDS&&CURIDS[j]==PATCH_TOK) pmN++; } for(int j=0;j<=i;j++){ double a=scores[j]/sum; if(pmN>0) a=(CURIDS&&CURIDS[j]==PATCH_TOK)?1.0/pmN:0.0; c->attn[(h*S+i)*S+j]=a; int vb=(j*H+h)*D;
        for(int d=0;d<D;d++) c->z[i*E+h*D+d]+=a*c->vA[vb+d]; }
    }
    free(scores);
    double *attnout=dalloc((size_t)S*E);
    for(int p=0;p<S;p++) mvF(W,OFFV[base+2],E,E,c->z,p*E,attnout,p*E);
    c->x1=dalloc((size_t)S*E);
    for(int i=0;i<S*E;i++) c->x1[i]=x[i]+attnout[i];
    free(attnout);
    c->r2=dalloc(S); c->yn=dalloc((size_t)S*E);
    for(int p=0;p<S;p++) rmsF(W,OFFV[base+3],c->x1,p*E,c->yn,p*E,c->r2,p);
    c->gate=dalloc((size_t)S*F); c->up=dalloc((size_t)S*F); c->hid=dalloc((size_t)S*F);
    for(int p=0;p<S;p++){
      int yb=p*E;
      for(int o=0;o<F;o++){ double sg=0,su=0; int ro=o*E;
        for(int i=0;i<E;i++){ double xv=c->yn[yb+i]; sg+=W[OFFV[base+4]+ro+i]*xv; su+=W[OFFV[base+5]+ro+i]*xv; }
        c->gate[p*F+o]=sg; c->up[p*F+o]=su; c->hid[p*F+o]=silu(sg)*su; }
    }
    if(CLAMPB==l){ for(int p=0;p<S;p++){ double mn=0; for(int o=0;o<F;o++) mn+=c->hid[p*F+o]; c->hid[p*F+CLAMPU]=mn/F; } } // doc294 clampunit mean-set (default off: bit-exact)
    double *mlpout=dalloc((size_t)S*E);
    for(int p=0;p<S;p++) mvF(W,OFFV[base+6],F,E,c->hid,p*F,mlpout,p*E);
    double *xn2=dalloc((size_t)S*E);
    for(int i=0;i<S*E;i++) xn2[i]=c->x1[i]+mlpout[i];
    free(mlpout);
    c->xOut=xn2; x=xn2;
    if(ABST_ON&&l==0&&(ABST_DONOR||ABST_MODE==2)){ // doc392: eval-only block0->block1 activation patch (flag-off bit-exact)
      for(int p=ABST_LO;p<S;p++){
        double *row=x+p*E; const double *drow=ABST_DONOR+p*E;
        if(ABST_MODE==0){ for(int i=0;i<E;i++) row[i]=drow[i]; }
        else if(ABST_MODE==2){ double rd=0; for(int i=0;i<E;i++) rd+=row[i]*ABST_U[i]; for(int i=0;i<E;i++) row[i]-=rd*ABST_U[i]; } else { double dd=0,rd=0; for(int i=0;i<E;i++){ dd+=drow[i]*ABST_U[i]; rd+=row[i]*ABST_U[i]; } double df=dd-rd; for(int i=0;i<E;i++) row[i]+=df*ABST_U[i]; }
      }
    }
    if(ABST1_ON&&l==1&&ABST1_MODE==2){ for(int p=ABST1_LO;p<S;p++){ if(ABST1_SLOT>0){ int tt=p-(ABST1_EQ+1); if(tt<0||tt>=4*ABST1_WD-1) continue; int want; if(tt<3){ want=(tt==0?1:(tt==1?2:3)); } else { int cy=(tt-3)%4; want=(cy==0?4:cy); } if(want!=ABST1_SLOT) continue; } double *row=x+p*E; double rd=0; for(int i=0;i<E;i++) rd+=row[i]*ABST1_U[i]; for(int i=0;i<E;i++) row[i]-=rd*ABST1_U[i]; } }
  }
  return x;
}
static void freePassG(PassCache*pc){
  int l; for(l=0;l<2;l++){ LayerCache*c=&pc->lc[l];
    free(c->r1);free(c->xn);free(c->qkv);free(c->qRaw);free(c->kRaw);free(c->qn);free(c->kn);free(c->rq);free(c->rk);free(c->qRo);free(c->kRo);
    free(c->vA);free(c->attn);free(c->z);free(c->x1);free(c->r2);free(c->yn);free(c->gate);free(c->up);free(c->hid);free(c->xOut); }
  free(pc->xnF); free(pc->rF); free(pc->logits); memset(pc,0,sizeof(*pc));
}
static void trigBuildG(const int*ids,int S,double**tcaOut,double**tsaOut){ CURIDS=ids;
  double *tca=dalloc((size_t)S*16), *tsa=dalloc((size_t)S*16);
  if(!trigCacheGet(ids,S,tca,tsa)){ for(int p=0;p<S;p++){ double sig=posSig(p,ids,S); SIGA[p]=sig; for(int j=0;j<16;j++){ double eff=p + ALPHA[j]*(sig-p); if(POSEFF_CLAMP>0 && eff>POSEFF_CLAMP) eff=POSEFF_CLAMP; if(POSEFF_FLOOR>0 && sig>50 && eff<POSEFF_FLOOR) eff=POSEFF_FLOOR; tca[p*16+j]=cos(eff*THETA[j]); tsa[p*16+j]=sin(eff*THETA[j]); } } trigCachePut(ids,S,tca,tsa); }
  *tcaOut=tca; *tsaOut=tsa;
}
static double* embedG(const double*W,const int*ids,int S){
  double *x=dalloc((size_t)S*E); int tokOff=OFFV[0];
  for(int p=0;p<S;p++){ int b=tokOff+ids[p]*E; for(int i=0;i<E;i++) x[p*E+i]=W[b+i]; }
  return x;
}
static void forwardPassG(const double*W,double*xin,PassCache*pc,const double*tca,const double*tsa,int S){
  pc->xout=blocksForwardG(W,xin,pc->lc,tca,tsa,S);
  pc->rF=dalloc(S); pc->xnF=dalloc((size_t)S*E); pc->logits=dalloc((size_t)S*V);
  for(int p=0;p<S;p++){ rmsF(W,OFFV[1],pc->xout,p*E,pc->xnF,p*E,pc->rF,p); mvF(W,OFFV[2],E,V,pc->xnF,p*E,pc->logits,p*V); }
}
static void finalHeadG(const double*W,const double*h,int S,double**xnOut,double**rOut,double**logitsOut){
  double *rF=dalloc(S), *xnF=dalloc((size_t)S*E), *lg=dalloc((size_t)S*V);
  for(int p=0;p<S;p++){ rmsF(W,OFFV[1],h,p*E,xnF,p*E,rF,p); mvF(W,OFFV[2],E,V,xnF,p*E,lg,p*V); }
  *xnOut=xnF; *rOut=rF; *logitsOut=lg;
}
static void forwardDeliverG(const double*W,const int*ids,int S,double*logitsOut){
  double *tca,*tsa; trigBuildG(ids,S,&tca,&tsa);
  double *x0=embedG(W,ids,S);
  if(LOOPK<=1){
    PassCache pc; memset(&pc,0,sizeof(pc)); forwardPassG(W,x0,&pc,tca,tsa,S);
    memcpy(logitsOut,pc.logits,(size_t)S*V*sizeof(double)); freePassG(&pc);
  } else {
    int K=LOOPK; if(K>4) K=4;
    PassCache pcs[4]; double *xins[4]; int p;
    double *xin=x0; xins[0]=x0;
    for(p=0;p<K;p++){ memset(&pcs[p],0,sizeof(pcs[p])); forwardPassG(W,xin,&pcs[p],tca,tsa,S);
      if(p<K-1){ double *nx=dalloc((size_t)S*E); for(int i=0;i<S*E;i++) nx[i]=pcs[p].xout[i]+x0[i]; if(CP_ON||CP_ABLATE) cpBoundApply(nx,pcs[p].xout,pcs[0].xout,S,p); xins[p+1]=nx; xin=nx; } /*doc401 boundary*/ }
    double *hd=dalloc((size_t)S*E);
    for(int i=0;i<S*E;i++) hd[i]=(1.0-LOOPA_CUR)*pcs[0].xout[i]+LOOPA_CUR*pcs[K-1].xout[i];
    double *xnF,*rF,*lg; finalHeadG(W,hd,S,&xnF,&rF,&lg);
    memcpy(logitsOut,lg,(size_t)S*V*sizeof(double));
    free(xnF); free(rF); free(lg); free(hd);
    for(p=0;p<K;p++){ freePassG(&pcs[p]); free(xins[p]); }
    x0=NULL;
  }
  free(x0); free(tca); free(tsa);
}
static int greedyExactG(const double*W,const Item*it){ CUR_OFFSET=0;
  int ids[512]; int S=0;
  for(int i=0;it->prompt[i];i++) ids[S++]=tok_of_char(it->prompt[i]);
  int tl=strlen(it->target);
  double *lg=dalloc((size_t)512*V);
  for(int s=0;s<tl;s++){
    forwardDeliverG(W,ids,S,lg);
    int row=(S-1)*V, best=0; double bv=lg[row];
    for(int t=1;t<V;t++) if(lg[row+t]>bv){ bv=lg[row+t]; best=t; }
    if(VOCAB_STR[best]!=it->target[s]){ free(lg); return 0; } if(EMITLP&&!LP_TF_ONLY){ double sm=0; for(int tt=0;tt<V;tt++) sm+=exp(lg[row+tt]-bv); LP_SUM += -(lg[row+best]-(bv+log(sm)))/0.6931471805599453; LP_CNT++; } // doc424
    ids[S++]=best;
  }
  free(lg); return 1;
}
static int exactOnSetG(const double*W,Item*set,int n){ int c=0; for(int i=0;i<n;i++) if(greedyExactG(W,&set[i])) c++; return c; }
static int greedyExactGAns(const double*W,const Item*it){ CUR_OFFSET=0; // doc241 B6 loop variant of greedyExactAns
  int ids[512]; int S=0; char gen[512];
  for(int i=0;it->prompt[i];i++) ids[S++]=tok_of_char(it->prompt[i]);
  int tl=strlen(it->target);
  double *lg=dalloc((size_t)512*V);
  for(int s=0;s<tl;s++){
    forwardDeliverG(W,ids,S,lg);
    int row=(S-1)*V, best=0; double bv=lg[row];
    for(int t=1;t<V;t++) if(lg[row+t]>bv){ bv=lg[row+t]; best=t; }
    gen[s]=VOCAB_STR[best]; ids[S++]=best;
  }
  free(lg); gen[tl]=0;
  const char*ga=gen; const char*ta=it->target;
  for(int s=0;s<tl;s++) if(gen[s]=='\n') ga=gen+s+1;
  int ttl=strlen(it->target);
  for(int s=0;s<ttl;s++) if(it->target[s]=='\n') ta=it->target+s+1;
  return strcmp(ga,ta)==0;
}
static int exactOnSetGAns(const double*W,Item*set,int n){ int c=0; for(int i=0;i<n;i++) if(greedyExactGAns(W,&set[i])) c++; return c; }
static int EVALANS=0; // doc241 B6/T5 answer-line scoring flag (default 0 = bit-exact)
static int exactEval(const double*W,Item*set,int n){ if(EVALANS) return LOOPK>1?exactOnSetGAns(W,set,n):exactOnSetAns(W,set,n); return LOOPK>1?exactOnSetG(W,set,n):exactOnSet(W,set,n); }
static double tfLossDeliver(const double*W,const int*ids,int S,const int*lossPos,const int*lossTok,int nPos){
  double *lg=dalloc((size_t)S*V); forwardDeliverG(W,ids,S,lg);
  double loss=0,sumW=0;
  for(int k=0;k<nPos;k++){ int pos=lossPos[k],tok=lossTok[k]; double wk=posWeight(tok); sumW+=wk; double mx=-1e300;
    for(int t=0;t<V;t++) if(lg[pos*V+t]>mx) mx=lg[pos*V+t];
    double sum=0; for(int t=0;t<V;t++) sum+=exp(lg[pos*V+t]-mx);
    loss+=wk*(-(lg[pos*V+tok]-mx-log(sum))); }
  free(lg); return loss/sumW;
}
static double tfOnSetG(const double*W,Item*set,int n){
  double s=0;
  for(int i=0;i<n;i++){ int ids[512],lp[256],lt[256],S,pl,np; itemToIds(&set[i],ids,lp,lt,&S,&pl,&np); s+=tfLossDeliver(W,ids,S,lp,lt,np); }
  return s/n;
}
static double tfEval(const double*W,Item*set,int n){ return LOOPK>1?tfOnSetG(W,set,n):tfOnSet(W,set,n); }
static double ceOf(const double*logits,int pos,int tok){
  double mx=-1e300; for(int t=0;t<V;t++) if(logits[pos*V+t]>mx) mx=logits[pos*V+t];
  double sum=0; for(int t=0;t<V;t++) sum+=exp(logits[pos*V+t]-mx);
  return -(logits[pos*V+tok]-mx-log(sum));
}
static void tfBitsAccum(const double*W,Item*set,int n){ for(int i=0;i<n;i++){ int ids[512],lp[256],lt[256],S,pl,np; itemToIds(&set[i],ids,lp,lt,&S,&pl,&np); if(LOOPK>1){ double *lg=dalloc((size_t)S*V); forwardDeliverG(W,ids,S,lg); for(int k=0;k<np;k++){ LP_SUM+=ceOf(lg,lp[k],lt[k])/0.6931471805599453; LP_CNT++; } free(lg); } else { FwdCache fc; memset(&fc,0,sizeof(fc)); forwardAll(W,ids,S,&fc); for(int k=0;k<np;k++){ LP_SUM+=ceOf(fc.logits,lp[k],lt[k])/0.6931471805599453; LP_CNT++; } freeFwd(&fc); } } }
static double lossOnlyG(const double*W,const int*ids,int S,const int*lossPos,const int*lossTok,int nPos,const double*teachLogits){
  if(flagsOff187()) return lossOnly(W,ids,S,lossPos,lossTok,nPos);
  double *tca,*tsa; trigBuildG(ids,S,&tca,&tsa);
  double *x0=embedG(W,ids,S);
  double sumW=0; for(int k=0;k<nPos;k++) sumW+=posWeight(lossTok[k]);
  double loss=0;
  if(LOOPK>1){
    int K=LOOPK; if(K>4) K=4;
    double w[4]; loopWeights(K,w);
    PassCache pcs[4]; double *xins[4]; int p;
    double *xin=x0; xins[0]=x0;
    for(p=0;p<K;p++){ memset(&pcs[p],0,sizeof(pcs[p])); forwardPassG(W,xin,&pcs[p],tca,tsa,S);
      if(p<K-1){ double *nx=dalloc((size_t)S*E); for(int i=0;i<S*E;i++) nx[i]=pcs[p].xout[i]+x0[i]; if(CP_ON||CP_ABLATE) cpBoundApply(nx,pcs[p].xout,pcs[0].xout,S,p); xins[p+1]=nx; xin=nx; } /*doc401 boundary*/ }
    double *hd=dalloc((size_t)S*E);
    for(int i=0;i<S*E;i++) hd[i]=(1.0-LOOPA_CUR)*pcs[0].xout[i]+LOOPA_CUR*pcs[K-1].xout[i];
    double *xnF,*rF,*lgD; finalHeadG(W,hd,S,&xnF,&rF,&lgD);
    for(p=0;p<K-1;p++){
      double ce=0; for(int k=0;k<nPos;k++) ce+=posWeight(lossTok[k])*ceOf(pcs[p].logits,lossPos[k],lossTok[k]);
      loss+=w[p]*(ce/sumW);
    }
    { double ce=0; for(int k=0;k<nPos;k++) ce+=posWeight(lossTok[k])*ceOf(lgD,lossPos[k],lossTok[k]); loss+=w[K-1]*(ce/sumW); }
    free(xnF); free(rF); free(lgD); free(hd);
    for(p=0;p<K;p++){ freePassG(&pcs[p]); free(xins[p]); }
    x0=NULL;
  } else {
    PassCache pc; memset(&pc,0,sizeof(pc)); forwardPassG(W,x0,&pc,tca,tsa,S);
    double numH=0,auxSumW=0,numA=0,numAi=0;
    for(int k=0;k<nPos;k++){
      int pos=lossPos[k]; double wk=posWeight(lossTok[k]);
      numH+=wk*ceOf(pc.logits,pos,lossTok[k]);
      if(pos+2<S){ auxSumW+=wk; if(MTPBETA>0) numA+=wk*ceOf(pc.logits,pos,ids[pos+2]); }
    }
    if(IMTPBETA>0){
      double *lg2=dalloc((size_t)S*V);
      for(int p=0;p<S;p++) for(int t=0;t<V;t++){ double s=0; for(int e=0;e<E;e++) s+=pc.xnF[p*E+e]*W2G[t*E+e]; lg2[p*V+t]=s; }
      for(int k=0;k<nPos;k++){ int pos=lossPos[k]; if(pos+2<S) numAi+=posWeight(lossTok[k])*ceOf(lg2,pos,ids[pos+2]); }
      free(lg2);
    }
    double den=sumW + MTPBETA*auxSumW + IMTPBETA*auxSumW;
    double hard=(numH + MTPBETA*numA + IMTPBETA*numAi)/den;
    loss=hard;
    if(TEACHMODE){
      double numS=0; double T=TEACH_TEMP;
      for(int k=0;k<nPos;k++){
        int pos=lossPos[k]; double wk=posWeight(lossTok[k]);
        double pt[13],ps[13]; double mt=-1e300,ms=-1e300;
        for(int t=0;t<V;t++){ if(teachLogits[pos*V+t]/T>mt) mt=teachLogits[pos*V+t]/T; if(pc.logits[pos*V+t]/T>ms) ms=pc.logits[pos*V+t]/T; }
        double st=0,ss=0; for(int t=0;t<V;t++){ pt[t]=exp(teachLogits[pos*V+t]/T-mt); st+=pt[t]; ps[t]=exp(pc.logits[pos*V+t]/T-ms); ss+=ps[t]; }
        for(int t=0;t<V;t++) pt[t]/=st;
        double ces=0; for(int t=0;t<V;t++) ces+=-pt[t]*(pc.logits[pos*V+t]/T-ms-log(ss));
        numS+=wk*ces;
      }
      loss=(1.0-TEACH_ALPHA)*hard + TEACH_ALPHA*(numS/sumW);
    }
    freePassG(&pc);
  }
  free(x0); free(tca); free(tsa);
  return loss;
}
static double carryTargets(const int*ids,int S,const int*lossPos,const int*lossTok,int nPos,int*ct){
  for(int i=0;i<S;i++) ct[i]=-1;
  int eq=-1; for(int i=0;i<S;i++) if(ids[i]==12){eq=i;break;}
  if(eq<0) return 0;
  int nPlus=0,plusPos=-1;
  for(int i=0;i<eq;i++) if(ids[i]==1){nPlus++; plusPos=i;}
  if(nPlus!=1||plusPos<=0||plusPos>=eq-1) return 0;
  int la=plusPos, lb=eq-plusPos-1;
  if(la>15||lb>15) return 0;
  for(int i=0;i<la;i++) if(ids[i]<2||ids[i]>11) return 0;
  for(int i=0;i<lb;i++){ int t=ids[plusPos+1+i]; if(t<2||t>11) return 0; }
  int apos[32]; int nAns=0;
  int lastNl=-1; for(int i=S-1;i>eq;i--) if(ids[i]==0){lastNl=i;break;} int useFinal=(TEACH&&lastNl>=0)?1:0; for(int k=0;k<nPos;k++){ int p=lossPos[k]; if((useFinal?p>=lastNl:p>=eq) && lossTok[k]>=2 && lossTok[k]<=11 && nAns<32) apos[nAns++]=p; }
  if(nAns<=0) return 0;
  int carryOut[32]; int c=0;
  for(int j=0;j<nAns;j++){ int da=(j<la)?ids[la-1-j]-2:0; int db=(j<lb)?ids[eq-1-j]-2:0; int sm=da+db+c; carryOut[j]=(sm>=10)?1:0; c=carryOut[j]; }
  double sw=0;
  for(int k=0;k<nPos;k++){ int p=lossPos[k]; if((useFinal?p>=lastNl:p>=eq) && lossTok[k]>=2 && lossTok[k]<=11){ int idx=-1; for(int q=0;q<nAns;q++) if(apos[q]==p) idx=q; if(idx>=0){ int j=nAns-1-idx; ct[p]=2+carryOut[j]; sw+=posWeight(lossTok[k]); } } }
  return sw;
}
static double lossGradGInner(const double*W,const int*ids,int S,const int*lossPos,const int*lossTok,int nPos,double*grad,double*grad2,const double*teachLogits);
static double lossGradG(const double*W,const int*ids,int S,const int*lossPos,const int*lossTok,int nPos,double*grad,double*grad2,const double*teachLogits){ if(STOCHK){ if(!SKRNG_INIT){ SKRNG.s=33333u; SKRNG_INIT=1; } int Kd=1+(int)(rng_next(&SKRNG)*4.0); if(Kd>4)Kd=4; SKN[Kd]++; int savedK=LOOPK; LOOPK=Kd; double r=lossGradGInner(W,ids,S,lossPos,lossTok,nPos,grad,grad2,teachLogits); LOOPK=savedK; return r; } return lossGradGInner(W,ids,S,lossPos,lossTok,nPos,grad,grad2,teachLogits); }
static double lossGradGInner(const double*W,const int*ids,int S,const int*lossPos,const int*lossTok,int nPos,double*grad,double*grad2,const double*teachLogits){
  if(flagsOff187()||(HYBRID&&LOOPK==1&&MTPBETA==0&&IMTPBETA==0&&CARRYBETA==0&&AUXRAND==0&&!STOCHK&&REDOEVERY==0&&RELADDR==0&&RELADDRK==0&&RELADDRGS==0&&RPSIG==0)) return lossGrad(W,ids,S,lossPos,lossTok,nPos,grad);
  double *tca,*tsa; trigBuildG(ids,S,&tca,&tsa);
  double *x0=embedG(W,ids,S);
  double sumW=0; for(int k=0;k<nPos;k++) sumW+=posWeight(lossTok[k]);
  double loss=0;
  if(LOOPK>1){
    int K=LOOPK; if(K>4) K=4;
    double w[4]; loopWeights(K,w);
    PassCache pcs[4]; double *xins[4]; int p;
    double *xin=x0; xins[0]=x0;
    for(p=0;p<K;p++){ memset(&pcs[p],0,sizeof(pcs[p])); forwardPassG(W,xin,&pcs[p],tca,tsa,S);
      if(REDOEVERY>0){ for(int l=0;l<2;l++) for(int qa=0;qa<S;qa++) for(int qo=0;qo<F;qo++){ double av=fabs(pcs[p].lc[l].hid[qa*F+qo]);
#pragma omp atomic
        redoAcc[l][qo]+=av; } }
      if(p<K-1){ double *nx=dalloc((size_t)S*E); for(int i=0;i<S*E;i++) nx[i]=pcs[p].xout[i]+x0[i]; if(CP_ON||CP_ABLATE) cpBoundApply(nx,pcs[p].xout,pcs[0].xout,S,p); xins[p+1]=nx; xin=nx; } /*doc401 boundary*/ }
    double *hd=dalloc((size_t)S*E);
    for(int i=0;i<S*E;i++) hd[i]=(1.0-LOOPA_CUR)*pcs[0].xout[i]+LOOPA_CUR*pcs[K-1].xout[i];
    double *xnFd,*rFd,*lgD; finalHeadG(W,hd,S,&xnFd,&rFd,&lgD);
    double *dxout[4];
    for(p=0;p<K;p++){ dxout[p]=dalloc((size_t)S*E); memset(dxout[p],0,(size_t)S*E*sizeof(double)); }
    double invN=1.0/sumW;
    {
      double *dl=dalloc((size_t)S*V); memset(dl,0,(size_t)S*V*sizeof(double));
      double ce=0;
      for(int k=0;k<nPos;k++){ int pos=lossPos[k],tok=lossTok[k]; double wk=posWeight(tok)*invN*w[K-1];
        double mx=-1e300; for(int t=0;t<V;t++) if(lgD[pos*V+t]>mx) mx=lgD[pos*V+t];
        double ex[13]; double sum=0; for(int t=0;t<V;t++){ ex[t]=exp(lgD[pos*V+t]-mx); sum+=ex[t]; }
        ce+=posWeight(tok)* (-(lgD[pos*V+tok]-mx-log(sum)));
        for(int t=0;t<V;t++) dl[pos*V+t]+=(ex[t]/sum)*wk;
        dl[pos*V+tok]-=wk; }
      loss+=w[K-1]*(ce/sumW);
      double *dxnFd=dalloc((size_t)S*E); double *dh=dalloc((size_t)S*E);
      memset(dxnFd,0,(size_t)S*E*sizeof(double)); memset(dh,0,(size_t)S*E*sizeof(double));
      for(int pp=0;pp<S;pp++){ double dlr[13]; for(int t=0;t<V;t++) dlr[t]=dl[pp*V+t]; mvB(W,OFFV[2],E,V,xnFd,pp*E,dlr,grad,dxnFd,pp*E); }
      free(dl);
      for(int pp=0;pp<S;pp++) rmsB(W,OFFV[1],hd,pp*E,dxnFd,pp*E,rFd,pp,grad,dh,pp*E);
      free(dxnFd);
      for(int i=0;i<S*E;i++){ dxout[0][i]+=(1.0-LOOPA_CUR)*dh[i]; dxout[K-1][i]+=LOOPA_CUR*dh[i]; }
      free(dh);
    }
    for(p=0;p<K-1;p++){
      double *dl=dalloc((size_t)S*V); memset(dl,0,(size_t)S*V*sizeof(double));
      double ce=0;
      for(int k=0;k<nPos;k++){ int pos=lossPos[k],tok=lossTok[k]; double wk=posWeight(tok)*invN*w[p];
        double mx=-1e300; for(int t=0;t<V;t++) if(pcs[p].logits[pos*V+t]>mx) mx=pcs[p].logits[pos*V+t];
        double ex[13]; double sum=0; for(int t=0;t<V;t++){ ex[t]=exp(pcs[p].logits[pos*V+t]-mx); sum+=ex[t]; }
        ce+=posWeight(tok)* (-(pcs[p].logits[pos*V+tok]-mx-log(sum)));
        for(int t=0;t<V;t++) dl[pos*V+t]+=(ex[t]/sum)*wk;
        dl[pos*V+tok]-=wk; }
      loss+=w[p]*(ce/sumW);
      double *dxnFp=dalloc((size_t)S*E); memset(dxnFp,0,(size_t)S*E*sizeof(double));
      for(int pp=0;pp<S;pp++){ double dlr[13]; for(int t=0;t<V;t++) dlr[t]=dl[pp*V+t]; mvB(W,OFFV[2],E,V,pcs[p].xnF,pp*E,dlr,grad,dxnFp,pp*E); }
      free(dl);
      for(int pp=0;pp<S;pp++) rmsB(W,OFFV[1],pcs[p].xout,pp*E,dxnFp,pp*E,pcs[p].rF,pp,grad,dxout[p],pp*E);
      free(dxnFp);
    }
    free(xnFd); free(rFd); free(lgD); free(hd);
    for(p=K-1;p>=0;p--){
      double *dxin=blocksBackwardG(W,pcs[p].lc,tca,tsa,S,dxout[p],grad);
      for(int pp=0;pp<S;pp++) for(int i=0;i<E;i++) grad[OFFV[0]+ids[pp]*E+i]+=dxin[pp*E+i];
      if(p>0){ if(CP_ON){ for(int pp=0;pp<S;pp++){ double s=0; for(int i=0;i<E;i++) s+=dxin[pp*E+i]*CP_U[i]; for(int i=0;i<E;i++){ dxout[p-1][pp*E+i]+=dxin[pp*E+i]-s*CP_U[i]; dxout[0][pp*E+i]+=s*CP_U[i]; } } } else { for(int i=0;i<S*E;i++) dxout[p-1][i]+=dxin[i]; } } // doc401 patch Jacobian: (I-P) to prev pass, P to pass0
      free(dxin);
      free(xins[p]);
    }
    for(p=0;p<K;p++) freePassG(&pcs[p]);
    x0=NULL;
  } else {
    PassCache pc; memset(&pc,0,sizeof(pc)); forwardPassG(W,x0,&pc,tca,tsa,S);
    if(REDOEVERY>0){ for(int l=0;l<2;l++) for(int qa=0;qa<S;qa++) for(int qo=0;qo<F;qo++){ double av=fabs(pc.lc[l].hid[qa*F+qo]);
#pragma omp atomic
      redoAcc[l][qo]+=av; } }
    double auxSumW=0; for(int k=0;k<nPos;k++){ int pos=lossPos[k]; if(pos+2<S) auxSumW+=posWeight(lossTok[k]); }
    int *ct=NULL; double carrySumW=0;
    if(CARRYBETA>0||AUXRAND>0){ ct=(int*)malloc((size_t)S*sizeof(int)); if(!ct){fprintf(stderr,"OOM\n"); exit(2);} carrySumW=carryTargets(ids,S,lossPos,lossTok,nPos,ct); }
    double den=sumW + MTPBETA*auxSumW + IMTPBETA*auxSumW + (CARRYBETA+AUXRAND)*carrySumW;
    double invDen=1.0/den;
    double *dlogits=dalloc((size_t)S*V); memset(dlogits,0,(size_t)S*V*sizeof(double));
    double numH=0;
    for(int k=0;k<nPos;k++){
      int pos=lossPos[k],tok=lossTok[k]; double wk=posWeight(tok)*invDen; double mx=-1e300;
      for(int t=0;t<V;t++) if(pc.logits[pos*V+t]>mx) mx=pc.logits[pos*V+t];
      double ex[13]; double sum=0; for(int t=0;t<V;t++){ ex[t]=exp(pc.logits[pos*V+t]-mx); sum+=ex[t]; }
      numH+=posWeight(tok)*(-(pc.logits[pos*V+tok]-mx-log(sum)));
      for(int t=0;t<V;t++) dlogits[pos*V+t]+=(ex[t]/sum)*wk;
      dlogits[pos*V+tok]-=wk;
      if(MTPBETA>0 && pos+2<S){
        int tok2=ids[pos+2]; double wk2=posWeight(tok)*invDen*MTPBETA;
        for(int t=0;t<V;t++) dlogits[pos*V+t]+=(ex[t]/sum)*wk2;
        dlogits[pos*V+tok2]-=wk2;
      }
    }
    double *dxnF=dalloc((size_t)S*E); memset(dxnF,0,(size_t)S*E*sizeof(double));
    double numAi=0; double numAiC=0;
    if(IMTPBETA>0){
      double *lg2=dalloc((size_t)S*V);
      for(int p2=0;p2<S;p2++) for(int t=0;t<V;t++){ double s=0; for(int e=0;e<E;e++) s+=pc.xnF[p2*E+e]*W2G[t*E+e]; lg2[p2*V+t]=s; }
      for(int k=0;k<nPos;k++){
        int pos=lossPos[k]; if(pos+2>=S) continue;
        int tok2=ids[pos+2]; double wk=posWeight(lossTok[k]); double w2=wk*invDen*IMTPBETA;
        double mx=-1e300; for(int t=0;t<V;t++) if(lg2[pos*V+t]>mx) mx=lg2[pos*V+t];
        double ex[13]; double sum=0; for(int t=0;t<V;t++){ ex[t]=exp(lg2[pos*V+t]-mx); sum+=ex[t]; }
        numAi+=wk*(-(lg2[pos*V+tok2]-mx-log(sum)));
        for(int t=0;t<V;t++){
          double g=(ex[t]/sum)*w2;
          if(t==tok2) g-=w2;
          for(int e=0;e<E;e++) dxnF[pos*E+e]+=g*W2G[t*E+e];
          if(grad2){ double *gr2row=grad2+t*E; double *xrow=pc.xnF+pos*E; for(int e=0;e<E;e++) gr2row[e]+=g*xrow[e]; }
        }
      }
      free(lg2);
    }
    if((CARRYBETA>0||AUXRAND>0) && ct){
      double *lg2=dalloc((size_t)S*V);
      for(int p2=0;p2<S;p2++) for(int t=0;t<V;t++){ double s2=0; for(int e=0;e<E;e++) s2+=pc.xnF[p2*E+e]*W2G[t*E+e]; lg2[p2*V+t]=s2; }
      for(int k=0;k<nPos;k++){
        int pos=lossPos[k]; if(ct[pos]<0) continue;
        int tok2=ct[pos]; if(AUXRAND>0){ uint32_t hh=2166136261u; for(int pp=0;pp<S;pp++) hh=(hh^(uint32_t)ids[pp])*16777619u; hh^=(uint32_t)((uint32_t)pos*97u+11u); tok2=2+((hh>>13)&1); } double wk=posWeight(lossTok[k]); double w2=wk*invDen*(CARRYBETA+AUXRAND);
        double mx=-1e300; for(int t=0;t<V;t++) if(lg2[pos*V+t]>mx) mx=lg2[pos*V+t];
        double ex[13]; double sum=0; for(int t=0;t<V;t++){ ex[t]=exp(lg2[pos*V+t]-mx); sum+=ex[t]; }
        numAiC+=wk*(-(lg2[pos*V+tok2]-mx-log(sum)));
        for(int t=0;t<V;t++){
          double g=(ex[t]/sum)*w2;
          if(t==tok2) g-=w2;
          for(int e=0;e<E;e++) dxnF[pos*E+e]+=g*W2G[t*E+e];
          if(grad2){ double *gr2row=grad2+t*E; double *xrow=pc.xnF+pos*E; for(int e=0;e<E;e++) gr2row[e]+=g*xrow[e]; }
        }
      }
      free(lg2);
    }
    double numA=0;
    if(MTPBETA>0){ for(int k=0;k<nPos;k++){ int pos=lossPos[k]; if(pos+2<S) numA+=posWeight(lossTok[k])*ceOf(pc.logits,pos,ids[pos+2]); } }
    double hard=(numH + MTPBETA*numA + IMTPBETA*numAi + (CARRYBETA+AUXRAND)*numAiC)/den;
    loss=hard;
    if(ct) free(ct);
    if(TEACHMODE){
      double sca=(1.0-TEACH_ALPHA);
      for(int i=0;i<S*V;i++) dlogits[i]*=sca;
      for(int i=0;i<S*E;i++) dxnF[i]*=sca;
      if(grad2){ for(int i=0;i<NPARAM2;i++) grad2[i]*=sca; }
      double T=TEACH_TEMP; double numS=0;
      for(int k=0;k<nPos;k++){
        int pos=lossPos[k]; double wk=posWeight(lossTok[k]);
        double pt[13],ps[13]; double mt=-1e300,ms=-1e300;
        for(int t=0;t<V;t++){ if(teachLogits[pos*V+t]/T>mt) mt=teachLogits[pos*V+t]/T; if(pc.logits[pos*V+t]/T>ms) ms=pc.logits[pos*V+t]/T; }
        double st=0,ss=0; for(int t=0;t<V;t++){ pt[t]=exp(teachLogits[pos*V+t]/T-mt); st+=pt[t]; ps[t]=exp(pc.logits[pos*V+t]/T-ms); ss+=ps[t]; }
        for(int t=0;t<V;t++){ pt[t]/=st; ps[t]/=ss; }
        double ces=0; for(int t=0;t<V;t++) ces+=-pt[t]*(pc.logits[pos*V+t]/T-ms-log(ss));
        numS+=wk*ces;
        double cf=TEACH_ALPHA*wk/sumW/T;
        for(int t=0;t<V;t++) dlogits[pos*V+t]+=cf*(ps[t]-pt[t]);
      }
      loss=sca*hard + TEACH_ALPHA*(numS/sumW);
    }
    for(int pp=0;pp<S;pp++){ double dlr[13]; for(int t=0;t<V;t++) dlr[t]=dlogits[pp*V+t]; mvB(W,OFFV[2],E,V,pc.xnF,pp*E,dlr,grad,dxnF,pp*E); }
    free(dlogits);
    double *dx=dalloc((size_t)S*E);
    for(int pp=0;pp<S;pp++) rmsB(W,OFFV[1],pc.xout,pp*E,dxnF,pp*E,pc.rF,pp,grad,dx,pp*E);
    free(dxnF);
    double *dxIn=blocksBackwardG(W,pc.lc,tca,tsa,S,dx,grad);
    for(int pp=0;pp<S;pp++) for(int i=0;i<E;i++) grad[OFFV[0]+ids[pp]*E+i]+=dxIn[pp*E+i];
    free(dxIn);
    freePassG(&pc);
  }
  free(x0); free(tca); free(tsa);
  return loss;
}

// ---- cubic polar (mirror JS polarCubic) ----
static void mm(const double*A,int m,int k,const double*B,int n,double*C){
  for(int i=0;i<m*n;i++) C[i]=0;
  for(int i=0;i<m;i++){ int ao=i*k, co=i*n; for(int j=0;j<k;j++){ double a=A[ao+j]; if(a==0) continue; int bo=j*n; for(int t=0;t<n;t++) C[co+t]+=a*B[bo+t]; } }
}
static void polarCubic(const double*Xin,int rows0,int cols0,double*out){
  int trans=0, rows=rows0, cols=cols0;
  double *X=dalloc((size_t)rows0*cols0); memcpy(X,Xin,(size_t)rows0*cols0*sizeof(double));
  if(rows<cols){ trans=1; double *Y=dalloc((size_t)rows0*cols0);
    for(int i=0;i<rows;i++) for(int j=0;j<cols;j++) Y[j*rows+i]=X[i*cols+j];
    free(X); X=Y; int t=rows; rows=cols; cols=t; }
  double fro=0; for(int i=0;i<rows*cols;i++) fro+=X[i]*X[i]; fro=sqrt(fro); if(fro==0) fro=1;
  for(int i=0;i<rows*cols;i++) X[i]/=fro;
  double *Xt=dalloc((size_t)rows*cols), *G=dalloc((size_t)cols*cols), *XG=dalloc((size_t)rows*cols);
  for(int it=0;it<40;it++){
    for(int i=0;i<rows;i++) for(int j=0;j<cols;j++) Xt[j*rows+i]=X[i*cols+j];
    mm(Xt,cols,rows,X,cols,G);
    if(it%5==4){
      double res=0; for(int i=0;i<cols;i++) for(int j=0;j<cols;j++){ double d=G[i*cols+j]-(i==j?1.0:0.0); res+=d*d; }
      if(sqrt(res)<1e-12) break;
    }
    mm(X,rows,cols,G,cols,XG);
    for(int i=0;i<rows*cols;i++) X[i]=(3*X[i]-XG[i])/2;
  }
  free(Xt); free(G); free(XG);
  if(trans){ for(int i=0;i<rows0;i++) for(int j=0;j<cols0;j++) out[i*cols0+j]=X[j*rows0+i]; }
  else memcpy(out,X,(size_t)rows0*cols0*sizeof(double));
  free(X);
}


// ---- Jacobi SVD polar (rank-truncated; same math object as cubic, ~20x fewer flops) ----
// One-sided Jacobi orthogonalization on the tall orientation, then P = sum_{sigma_j > smax*1e-12} u_j v_j^T.
static void polarJacobiTall(const double*Xin,int m,int n,double*out){
  // Column-major work copies BC (n cols x m) and VC (n cols x n): contiguous dots/rotations.
  double *BC=dalloc((size_t)m*n), *VC=dalloc((size_t)n*n);
  for(int j=0;j<n;j++){ for(int i=0;i<m;i++) BC[j*m+i]=Xin[i*n+j]; }
  for(int i=0;i<n*n;i++) VC[i]=0; for(int j=0;j<n;j++) VC[j*n+j]=1.0;
  for(int sweep=0;sweep<20;sweep++){
    double maxOff=0;
    for(int p=0;p<n;p++) for(int q=p+1;q<n;q++){
      const double* restrict bp=BC+p*m; const double* restrict bq=BC+q*m;
      double alpha=0,beta=0,gamma=0;
      for(int i=0;i<m;i++){ double xp=bp[i], xq=bq[i]; alpha+=xp*xp; beta+=xq*xq; gamma+=xp*xq; }
      if(alpha==0||beta==0) continue;
      double ratio=fabs(gamma)/sqrt(alpha*beta);
      if(ratio>maxOff) maxOff=ratio;
      if(ratio<1e-14) continue;
      double tau=(beta-alpha)/(2*gamma);
      double t=(tau>=0?1.0:-1.0)/(fabs(tau)+sqrt(1+tau*tau));
      double cs=1.0/sqrt(1+t*t), sn=t*cs;
      double* restrict wp=BC+p*m; double* restrict wq=BC+q*m;
      for(int i=0;i<m;i++){ double xp=wp[i], xq=wq[i]; wp[i]=cs*xp-sn*xq; wq[i]=sn*xp+cs*xq; }
      double* restrict vp=VC+p*n; double* restrict vq=VC+q*n;
      for(int i=0;i<n;i++){ double xp=vp[i], xq=vq[i]; vp[i]=cs*xp-sn*xq; vq[i]=sn*xp+cs*xq; }
    }
    if(maxOff<1e-13) break;
  }
  double sig[512]; double smax=0;
  for(int j=0;j<n;j++){ double s=0; const double* restrict b=BC+j*m; for(int i=0;i<m;i++) s+=b[i]*b[i]; sig[j]=sqrt(s); if(sig[j]>smax) smax=sig[j]; }
  for(int i=0;i<m*n;i++) out[i]=0;
  if(smax>0){
    double tol=smax*1e-12;
    for(int j=0;j<n;j++){
      if(sig[j]<=tol) continue;
      double inv=1.0/sig[j];
      const double* restrict b=BC+j*m; const double* restrict v=VC+j*n;
      for(int i=0;i<m;i++){ double u=b[i]*inv; if(u==0) continue; double* restrict o=out+i*n; for(int k=0;k<n;k++) o[k]+=u*v[k]; }
    }
  }
  free(BC); free(VC);
}
// Warm-started Jacobi polar (doc171 v9): previous step's V per Normuon matrix is cached;
// init BC=A*Vprev, VC=Vprev, sweep to the SAME tolerances => same converged truncated object
// (tolerance-lossless), fewer sweeps. LAPACK dropped: runner has no liblapack (probe-verified).
static void polarJacobi(const double*Xin,int rows0,int cols0,double*out);
static double *VCACHE[16];
static int VCINIT[16];
static int COLDPOLAR=1; // doc172: DEFAULT COLD (warm V-cache poisoned stag recovery: 0/11 arms warm vs recovery cold, wall-equal). --warmpolar opts back in.
static void polarJacobiTallWarm(const double*Xin,int m,int n,double*out,double*Vcache,int useWarm){
  double *BC=dalloc((size_t)m*n), *VC=dalloc((size_t)n*n);
  if(useWarm && Vcache){
    for(int j=0;j<n;j++) for(int i=0;i<m;i++){ double s=0; for(int k=0;k<n;k++) s+=Xin[i*n+k]*Vcache[k*n+j]; BC[j*m+i]=s; }
    memcpy(VC,Vcache,(size_t)n*n*sizeof(double));
  } else {
    for(int j=0;j<n;j++) for(int i=0;i<m;i++) BC[j*m+i]=Xin[i*n+j];
    for(int i=0;i<n*n;i++) VC[i]=0; for(int j=0;j<n;j++) VC[j*n+j]=1.0;
  }
  for(int sweep=0;sweep<20;sweep++){
    double maxOff=0;
    for(int p=0;p<n;p++) for(int q=p+1;q<n;q++){
      const double* restrict bp=BC+p*m; const double* restrict bq=BC+q*m;
      double alpha=0,beta=0,gamma=0;
      for(int i=0;i<m;i++){ double xp=bp[i], xq=bq[i]; alpha+=xp*xp; beta+=xq*xq; gamma+=xp*xq; }
      if(alpha==0||beta==0) continue;
      double ratio=fabs(gamma)/sqrt(alpha*beta);
      if(ratio>maxOff) maxOff=ratio;
      if(ratio<1e-14) continue;
      double tau=(beta-alpha)/(2*gamma);
      double t=(tau>=0?1.0:-1.0)/(fabs(tau)+sqrt(1+tau*tau));
      double cs=1.0/sqrt(1+t*t), sn=t*cs;
      double* restrict wp=BC+p*m; double* restrict wq=BC+q*m;
      for(int i=0;i<m;i++){ double xp=wp[i], xq=wq[i]; wp[i]=cs*xp-sn*xq; wq[i]=sn*xp+cs*xq; }
      double* restrict vp=VC+p*n; double* restrict vq=VC+q*n;
      for(int i=0;i<n;i++){ double xp=vp[i], xq=vq[i]; vp[i]=cs*xp-sn*xq; vq[i]=sn*xp+cs*xq; }
    }
    if(maxOff<1e-13) break;
  }
  if(Vcache){ memcpy(Vcache,VC,(size_t)n*n*sizeof(double)); }
  double sig[512]; double smax=0;
  for(int j=0;j<n;j++){ double s=0; const double* restrict b=BC+j*m; for(int i=0;i<m;i++) s+=b[i]*b[i]; sig[j]=sqrt(s); if(sig[j]>smax) smax=sig[j]; }
  for(int i=0;i<m*n;i++) out[i]=0;
  if(smax>0){
    double tol=smax*1e-12;
    for(int j=0;j<n;j++){
      if(sig[j]<=tol) continue;
      double inv=1.0/sig[j];
      const double* restrict b=BC+j*m; const double* restrict v=VC+j*n;
      for(int i=0;i<m;i++){ double u=b[i]*inv; if(u==0) continue; double* restrict o=out+i*n; for(int k=0;k<n;k++) o[k]+=u*v[k]; }
    }
  }
  free(BC); free(VC);
}
// ---- derived spectral filter (doc187 rung4 fits, HR194): polar gains 1 -> phi(sigma)=sigma/(a*sigma^b+mu) per matrix (specIdx-keyed, measured on grad blocks mega9201 batch16). Downstream NorMuon row-norm + RMS rescale unchanged (absolute scale cancels). Cold Jacobi only.
static int FILTMODE=0;
static double FILTSIGDIV=1.0; // doc189 filt v2: divide momentum sigma by this inside phi (fits measured on grad sigma; mom ~20x grad)
static int TEACH_HOLD=0;
static void filtFit(int specIdx,double*fa,double*fb,double*fmu){
  switch(specIdx){
    case 4: *fa=1.2095; *fb=1.421; *fmu=0.3592; break;
    case 5: *fa=0.5196; *fb=1.936; *fmu=0.0561; break;
    case 7: *fa=0.51477; *fb=1.967; *fmu=0.0545; break;
    case 8: *fa=0.049353; *fb=1.062; *fmu=0.0106; break;
    case 9: *fa=0.18591; *fb=1.319; *fmu=0.0254; break;
    case 11: *fa=0.30897; *fb=1.753; *fmu=0.0751; break;
    case 12: *fa=0.68171; *fb=1.841; *fmu=0.0122; break;
    case 14: *fa=0.14425; *fb=1.221; *fmu=0.0132; break;
    case 15: *fa=0.27282; *fb=1.994; *fmu=0.0063; break;
    case 16: *fa=0.048136; *fb=0.556; *fmu=0.0083; break;
    default: *fa=0.5; *fb=1.5; *fmu=0.05; break;
  }
}
static void filtJacobiTall(const double*Xin,int m,int n,double*out,double fa,double fb,double fmu){
  double *BC=dalloc((size_t)m*n), *VC=dalloc((size_t)n*n);
  for(int j=0;j<n;j++){ for(int i=0;i<m;i++) BC[j*m+i]=Xin[i*n+j]; }
  for(int i=0;i<n*n;i++) VC[i]=0; for(int j=0;j<n;j++) VC[j*n+j]=1.0;
  for(int sweep=0;sweep<20;sweep++){
    double maxOff=0;
    for(int p=0;p<n;p++) for(int q=p+1;q<n;q++){
      const double* restrict bp=BC+p*m; const double* restrict bq=BC+q*m;
      double alpha=0,beta=0,gamma=0;
      for(int i=0;i<m;i++){ double xp=bp[i], xq=bq[i]; alpha+=xp*xp; beta+=xq*xq; gamma+=xp*xq; }
      if(alpha==0||beta==0) continue;
      double ratio=fabs(gamma)/sqrt(alpha*beta);
      if(ratio>maxOff) maxOff=ratio;
      if(ratio<1e-14) continue;
      double tau=(beta-alpha)/(2*gamma);
      double t=(tau>=0?1.0:-1.0)/(fabs(tau)+sqrt(1+tau*tau));
      double cs=1.0/sqrt(1+t*t), sn=t*cs;
      double* restrict wp=BC+p*m; double* restrict wq=BC+q*m;
      for(int i=0;i<m;i++){ double xp=wp[i], xq=wq[i]; wp[i]=cs*xp-sn*xq; wq[i]=sn*xp+cs*xq; }
      double* restrict vp=VC+p*n; double* restrict vq=VC+q*n;
      for(int i=0;i<n;i++){ double xp=vp[i], xq=vq[i]; vp[i]=cs*xp-sn*xq; vq[i]=sn*xp+cs*xq; }
    }
    if(maxOff<1e-13) break;
  }
  double sig[512]; double smax=0;
  for(int j=0;j<n;j++){ double s=0; const double* restrict b=BC+j*m; for(int i=0;i<m;i++) s+=b[i]*b[i]; sig[j]=sqrt(s); if(sig[j]>smax) smax=sig[j]; }
  for(int i=0;i<m*n;i++) out[i]=0;
  if(smax>0){
    double tol=smax*1e-12;
    for(int j=0;j<n;j++){
      if(sig[j]<=tol) continue;
      double sg=sig[j]/FILTSIGDIV;
      double phi=sg/(fa*pow(sg,fb)+fmu);
      if(!(phi>0)) continue;
      double cf=phi/sig[j];
      const double* restrict b=BC+j*m; const double* restrict v=VC+j*n;
      for(int i=0;i<m;i++){ double u=b[i]*cf; if(u==0) continue; double* restrict o=out+i*n; for(int k=0;k<n;k++) o[k]+=u*v[k]; }
    }
  }
  free(BC); free(VC);
}
static void filtJacobi(const double*Xin,int rows0,int cols0,double*out,double fa,double fb,double fmu){
  if(rows0>=cols0){ filtJacobiTall(Xin,rows0,cols0,out,fa,fb,fmu); return; }
  double *T=dalloc((size_t)rows0*cols0), *P=dalloc((size_t)rows0*cols0);
  for(int i=0;i<rows0;i++) for(int j=0;j<cols0;j++) T[j*rows0+i]=Xin[i*cols0+j];
  filtJacobiTall(T,cols0,rows0,P,fa,fb,fmu);
  for(int i=0;i<rows0;i++) for(int j=0;j<cols0;j++) out[i*cols0+j]=P[j*rows0+i];
  free(T); free(P);
}
static void polarWarm(int mi,const double*Xin,int rows0,int cols0,double*out){
  double *Vc=VCACHE[mi]; int useWarm=COLDPOLAR?0:VCINIT[mi];
  if(rows0>=cols0){ polarJacobiTallWarm(Xin,rows0,cols0,out,Vc,useWarm); VCINIT[mi]=1; return; }
  double *T=dalloc((size_t)rows0*cols0), *P=dalloc((size_t)rows0*cols0);
  for(int i=0;i<rows0;i++) for(int j=0;j<cols0;j++) T[j*rows0+i]=Xin[i*cols0+j];
  polarJacobiTallWarm(T,cols0,rows0,P,Vc,useWarm); VCINIT[mi]=1;
  for(int i=0;i<rows0;i++) for(int j=0;j<cols0;j++) out[i*cols0+j]=P[j*rows0+i];
  free(T); free(P);
}
static void polarJacobi(const double*Xin,int rows0,int cols0,double*out){
  if(rows0>=cols0){ polarJacobiTall(Xin,rows0,cols0,out); return; }
  double *T=dalloc((size_t)rows0*cols0), *P=dalloc((size_t)rows0*cols0);
  for(int i=0;i<rows0;i++) for(int j=0;j<cols0;j++) T[j*rows0+i]=Xin[i*cols0+j];
  polarJacobiTall(T,cols0,rows0,P);
  for(int i=0;i<rows0;i++) for(int j=0;j<cols0;j++) out[i*cols0+j]=P[j*rows0+i];
  free(T); free(P);
}

// ---- optimizer state ----
static double PROF_FB=0, PROF_POLAR=0, PROF_OPT=0;
static double nowSec(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); return ts.tv_sec+ts.tv_nsec*1e-9; }
typedef struct { int off, rows, cols, specIdx; } Mat;
static Mat MATS[16]; static int NMATS=0;
static uint8_t *ISHID=NULL;
static double *BUFs=NULL, *mA=NULL, *vA=NULL;
static double VROW[16][192];
static void init_opt_state(void){
  ISHID=(uint8_t*)calloc(NPARAM,1);
  NMATS=0;
  for(int k=0;k<17;k++){
    if(SPEC[k].o>1 && SPEC[k].i>1 && k!=0 && k!=2){
      MATS[NMATS++]=(Mat){OFFV[k],SPEC[k].o,SPEC[k].i,k};
      for(int t=0;t<LENV[k];t++) ISHID[OFFV[k]+t]=1;
    }
  }
  BUFs=dalloc(NPARAM); mA=dalloc(NPARAM); vA=dalloc(NPARAM);
  memset(VROW,0,sizeof(VROW));
  for(int mi=0;mi<16;mi++){ int nn=MATS[mi].cols<MATS[mi].rows?MATS[mi].cols:MATS[mi].rows; VCACHE[mi]= nn>0? dalloc((size_t)nn*nn):NULL; }
}
static void adamNonHidden(const double*g,int step,double lr,double*W){
  double b1c=1.0-pow(0.9,step), b2c=1.0-pow(0.999,step);
  for(int i=0;i<NPARAM;i++){ if(ISHID[i]) continue;
    mA[i]=0.9*mA[i]+0.1*g[i]; vA[i]=0.999*vA[i]+0.001*g[i]*g[i];
    double mh=mA[i]/b1c, vh=vA[i]/b2c;
    W[i]-=lr*mh/(sqrt(vh)+1e-8);
    if(WDVAL>0) W[i]-=lr*WDVAL*W[i];
  }
}
static void adamAll(const double*g,int step,double lr,double*W){
  double b1c=1.0-pow(0.9,step), b2c=1.0-pow(0.999,step);
  for(int i=0;i<NPARAM;i++){
    mA[i]=0.9*mA[i]+0.1*g[i]; vA[i]=0.999*vA[i]+0.001*g[i]*g[i];
    double mh=mA[i]/b1c, vh=vA[i]/b2c;
    W[i]-=lr*mh/(sqrt(vh)+1e-8);
    if(WDVAL>0) W[i]-=lr*WDVAL*W[i];
  }
}
static void lionAll(const double*g,int step,double lr,double*W){ // doc176 S2: Lion sign update, state in mA; beta1=0.9 beta2=0.99 wd=0
  (void)step;
  for(int i=0;i<NPARAM;i++){
    double c=0.9*mA[i]+0.1*g[i];
    W[i]-=lr*(c>0?1.0:(c<0?-1.0:0.0));
    mA[i]=0.99*mA[i]+0.01*g[i];
  }
}
static void normonStep(const double*g,int step,double lr,double*W){
  adamNonHidden(g,step,lr,W);
  double bc=1.0-pow(0.95,step);
  double _tpn=nowSec();
#pragma omp parallel for schedule(dynamic,1)
  for(int mi=0;mi<NMATS;mi++){
    Mat *mt=&MATS[mi]; int nE=mt->rows*mt->cols;
    double *mom=dalloc(nE);
    for(int k=0;k<nE;k++){ int ix=mt->off+k; BUFs[ix]=0.95*BUFs[ix]+g[ix]; mom[k]=g[ix]+0.95*BUFs[ix]; }
    double *O=dalloc(nE);
    if(FILTMODE){ double fa,fb,fmu; filtFit(mt->specIdx,&fa,&fb,&fmu); filtJacobi(mom,mt->rows,mt->cols,O,fa,fb,fmu); }
    else polarWarm(mi,mom,mt->rows,mt->cols,O);
    free(mom);
    double *vr=VROW[mi];
    for(int i=0;i<mt->rows;i++){ double s=0; for(int j=0;j<mt->cols;j++){ double v=O[i*mt->cols+j]; s+=v*v; } vr[i]=0.95*vr[i]+0.05*(s/mt->cols); }
    double *U=dalloc(nE);
    for(int i=0;i<mt->rows;i++){ double sc=1.0/sqrt(vr[i]/bc+1e-10); for(int j=0;j<mt->cols;j++) U[i*mt->cols+j]=O[i*mt->cols+j]*sc; }
    double so=0,su=0; for(int k=0;k<nE;k++){ so+=O[k]*O[k]; su+=U[k]*U[k]; }
    double rs=sqrt((so?so:1.0)/(su?su:1.0));
    for(int k=0;k<nE;k++) U[k]*=rs;
    double scale=lr*sqrt((double)(mt->rows>mt->cols?mt->rows:mt->cols));
    for(int k=0;k<nE;k++) W[mt->off+k]-=scale*U[k];
    for(int k=0;k<nE;k++) if(WDVAL>0) W[mt->off+k]-=lr*WDVAL*W[mt->off+k];
    free(O); free(U);
  }
  PROF_POLAR+=nowSec()-_tpn;
}
static void clipRows(double*W){ if(CLIPTHR<=0) return; for(int mi=0;mi<NMATS;mi++){ Mat*mt=&MATS[mi]; for(int i=0;i<mt->rows;i++){ double s=0; double*row=W+mt->off+(size_t)i*mt->cols; for(int j=0;j<mt->cols;j++) s+=row[j]*row[j]; double nn=sqrt(s); if(nn>CLIPTHR){ double sc=CLIPTHR/nn; for(int j=0;j<mt->cols;j++) row[j]*=sc; } } } }
static double clipGrad(double*g){
  double gn=0; for(int i=0;i<NPARAM;i++) gn+=g[i]*g[i]; gn=sqrt(gn);
  double clip = gn>1.0 ? 1.0/gn : 1.0;
  if(clip!=1.0) for(int i=0;i<NPARAM;i++) g[i]*=clip;
  return gn;
}

// ---- IO ----
static void hybridGateEnsure(void){ if(GBUF) return; GBUF=dalloc(256); GGRAD=dalloc(256); for(int l=0;l<2;l++){ for(int i=0;i<64;i++){ GBUF[l*128+i]=0.05; GBUF[l*128+64+i]=0.0; } } }
static void hybridGateLoad(const char*path){ hybridGateEnsure(); FILE*f=fopen(path,"rb"); if(!f) return; if(fseek(f,(long)NPARAM*sizeof(float),SEEK_SET)!=0){ fclose(f); return; } float *bf=malloc(256*sizeof(float)); size_t rd=fread(bf,sizeof(float),256,f); fclose(f); if(rd==256){ for(int i=0;i<256;i++) GBUF[i]=(double)bf[i]; } free(bf); }
static int loadWarm(const char*path,double*W){
  FILE*f=fopen(path,"rb"); if(!f) return -1;
  float *buf=(float*)malloc((size_t)NPARAM*sizeof(float));
  size_t rd=fread(buf,sizeof(float),NPARAM,f); fclose(f);
  if(rd!=(size_t)NPARAM){ free(buf); return -1; }
  for(int i=0;i<NPARAM;i++) W[i]=(double)buf[i];
  if(HYBRID) hybridGateLoad(path);
  free(buf); return 0;
}
static void freshInit(double*W,uint32_t seed){
  Rng r={seed*2654435761u+12345u};
  for(int k=0;k<17;k++){
    if(SPEC[k].i==1){ for(int i=0;i<LENV[k];i++) W[OFFV[k]+i]=1.0; }
    else {
      int n=LENV[k];
      for(int i=0;i<n;i+=2){
        double u1=rng_next(&r); if(u1<=0) u1=1e-12; double u2=rng_next(&r);
        double z1=sqrt(-2.0*log(u1))*cos(2*3.14159265358979323846*u2), z2=sqrt(-2.0*log(u1))*sin(2*3.14159265358979323846*u2);
        W[OFFV[k]+i]=0.02*z1; if(i+1<n) W[OFFV[k]+i+1]=0.02*z2;
      }
    }
  }
}
static void writeBinF32(const char*path,const double*W){
  float *buf=(float*)malloc((size_t)NPARAM*sizeof(float));
  for(int i=0;i<NPARAM;i++) buf[i]=(float)W[i];
  FILE*f=fopen(path,"wb"); if(f){ fwrite(buf,sizeof(float),NPARAM,f); if(HYBRID&&GBUF){ float *gf=malloc(256*sizeof(float)); for(int i=0;i<256;i++) gf[i]=(float)GBUF[i]; fwrite(gf,sizeof(float),256,f); free(gf); } fclose(f);} free(buf);
}
// item -> ids/lossPos arrays
static void itemToIds(const Item*it,int*ids,int*lossPos,int*lossTok,int*outS,int*outPLen,int*outNPos){
  int pl=strlen(it->prompt), tl=strlen(it->target);
  for(int i=0;i<pl;i++) ids[i]=tok_of_char(it->prompt[i]);
  for(int i=0;i<tl-1;i++) ids[pl+i]=tok_of_char(it->target[i]);
  *outS=pl+tl-1; *outPLen=pl; *outNPos=tl;
  for(int s=0;s<tl;s++){ lossPos[s]=pl-1+s; lossTok[s]=tok_of_char(it->target[s]); } if(POSABACUS && !AB_PRESET){ CUR_OFFSET=AB_DRAW?abDrawOffset():0; }
}
static int greedyExact(const double*W,const Item*it){ CUR_OFFSET=0;
  int ids[512]; int S=0;
  for(int i=0;it->prompt[i];i++) ids[S++]=tok_of_char(it->prompt[i]);
  int tl=strlen(it->target);
  for(int s=0;s<tl;s++){
    FwdCache fc; memset(&fc,0,sizeof(fc)); forwardAll(W,ids,S,&fc);
    int row=(S-1)*V, best=0; double bv=fc.logits[row];
    for(int t=1;t<V;t++) if(fc.logits[row+t]>bv){ bv=fc.logits[row+t]; best=t; }
    if(EMITLP&&!LP_TF_ONLY && VOCAB_STR[best]==it->target[s]){ double sm=0; for(int tt=0;tt<V;tt++) sm+=exp(fc.logits[row+tt]-bv); LP_SUM += -(fc.logits[row+best]-(bv+log(sm)))/0.6931471805599453; LP_CNT++; }
    freeFwd(&fc);
    if(VOCAB_STR[best]!=it->target[s]) return 0;
    ids[S++]=best;
  }
  return 1;
}
static int exactOnSet(const double*W,Item*set,int n){ int c=0; for(int i=0;i<n;i++) if(greedyExact(W,&set[i])) c++; return c; }
static int greedyExactAns(const double*W,const Item*it){ // doc241 B6: rollout tl steps, compare only answer line (suffix after last newline)
  int ids[512]; int S=0; char gen[512];
  for(int i=0;it->prompt[i];i++) ids[S++]=tok_of_char(it->prompt[i]);
  int tl=strlen(it->target);
  for(int s=0;s<tl;s++){
    FwdCache fc; memset(&fc,0,sizeof(fc)); forwardAll(W,ids,S,&fc);
    int row=(S-1)*V, best=0; double bv=fc.logits[row];
    for(int t=1;t<V;t++) if(fc.logits[row+t]>bv){ bv=fc.logits[row+t]; best=t; }
    if(EMITLP&&!LP_TF_ONLY && VOCAB_STR[best]==it->target[s]){ double sm=0; for(int tt=0;tt<V;tt++) sm+=exp(fc.logits[row+tt]-bv); LP_SUM += -(fc.logits[row+best]-(bv+log(sm)))/0.6931471805599453; LP_CNT++; }
    freeFwd(&fc);
    gen[s]=VOCAB_STR[best]; ids[S++]=best;
  }
  gen[tl]=0;
  const char*ga=gen; const char*ta=it->target;
  for(int s=0;s<tl;s++) if(gen[s]=='\n') ga=gen+s+1;
  int ttl=strlen(it->target);
  for(int s=0;s<ttl;s++) if(it->target[s]=='\n') ta=it->target+s+1;
  return strcmp(ga,ta)==0;
}
static int exactOnSetAns(const double*W,Item*set,int n){ int c=0; for(int i=0;i<n;i++) if(greedyExactAns(W,&set[i])) c++; return c; }
static double tfOnSet(const double*W,Item*set,int n){
  double s=0;
  for(int i=0;i<n;i++){ int ids[512],lp[256],lt[256],S,pl,np; itemToIds(&set[i],ids,lp,lt,&S,&pl,&np); s+=lossOnly(W,ids,S,lp,lt,np); }
  return s/n;
}

// ================= TESTS =================
static const int GCIDX[11]={0,17,64,65,900,5000,12345,40000,77777,99999,100031};
typedef struct { const char*name; int ids[24]; int S; int lossPos[12]; int tgt[12]; int nPos; double lossExp; } FixItem;
static const FixItem FIXITEMS[3]={
  {"bin44",{5,4,4,3,1,6,3,6,10,12,9,5,8},13,{9,10,11,12},{9,5,8,11},4,14.291986984512846},
  {"bin55",{3,4,5,6,7,1,8,9,10,11,2,12,10,2,4,5},16,{11,12,13,14,15},{10,2,4,5,7},5,10.575291397155832},
  {"tern",{3,4,5,1,6,7,8,1,9,10,11,12,11,9,7,2,0,10,8,5},20,{11,12,13,14,15,16,17,18,19},{11,9,7,2,0,10,8,5,3},9,0.000026292194255273107}
};
static int test_counts(void){
  int fail=0;
  printf("sizeof(double)=%zu NPARAM=%d hiddenMats=%d\n",sizeof(double),NPARAM,NMATS);
  if(sizeof(double)!=8) fail=1;
  if(NPARAM!=100032) fail=1;
  int off=0; for(int k=0;k<17;k++){ if(OFFV[k]!=off){ printf("OFFSET GAP at %s\n",NAMES[k]); fail=1; } off+=LENV[k]; }
  if(off!=NPARAM) fail=1;
  long hid=0; for(int i=0;i<NPARAM;i++) if(ISHID[i]) hid++;
  printf("hiddenParams=%ld (expect 98048)\n",hid);
  if(hid!=98048) fail=1;
  for(int k=0;k<17;k++) printf("tensor %s off=%d len=%d\n",NAMES[k],OFFV[k],LENV[k]);
  printf("test-counts %s\n", fail?"FAIL":"PASS");
  return fail;
}
static int test_fixture(const char*warmPath,const char*dumpPath){
  double *W=dalloc(NPARAM);
  if(loadWarm(warmPath,W)!=0){ printf("loadWarm FAIL\n"); return 1; }
  for(int j=0;j<16;j++) ALPHA[j]=0.0;
  QKNORM=0;
  FILE*df=fopen(dumpPath,"w"); if(!df){ printf("dump open FAIL\n"); return 1; }
  double *grad=dalloc(NPARAM);
  for(int it=0;it<3;it++){
    const FixItem*fi=&FIXITEMS[it];
    FwdCache fc; memset(&fc,0,sizeof(fc)); forwardAll(W,fi->ids,fi->S,&fc);
    fprintf(df,"ITEM %s\n",fi->name);
    fprintf(df,"LOGITS"); for(int i=0;i<fi->S*V;i++) fprintf(df," %.17g",fc.logits[i]); fprintf(df,"\n");
    freeFwd(&fc);
    zeroGrad(grad);
    double loss=lossGrad(W,fi->ids,fi->S,fi->lossPos,fi->tgt,fi->nPos,grad);
    fprintf(df,"LOSS %.17g\n",loss);
    fprintf(df,"GRADS"); for(int g=0;g<11;g++) fprintf(df," %d %.17g",GCIDX[g],grad[GCIDX[g]]); fprintf(df,"\n");
    printf("item %s loss %.17g (fixture %.17g)\n",fi->name,loss,fi->lossExp);
  }
  fclose(df); free(grad); free(W);
  printf("test-fixture dump written %s (gated by hr166-c-compare.py)\n",dumpPath);
  return 0;
}
static int test_accum(const char*warmPath){
  double *W=dalloc(NPARAM); if(loadWarm(warmPath,W)!=0){ printf("loadWarm FAIL\n"); return 1; }
  for(int j=0;j<16;j++) ALPHA[j]=0.0; QKNORM=0;
  double *G1=dalloc(NPARAM), *G2=dalloc(NPARAM), *G3=dalloc(NPARAM);
  const FixItem*A=&FIXITEMS[0], *B=&FIXITEMS[1];
  int fail=0;
  // (a) accumulated-then-fresh: sensitivity + exact reproducibility
  zeroGrad(G1);
  lossGrad(W,A->ids,A->S,A->lossPos,A->tgt,A->nPos,G1);
  lossGrad(W,B->ids,B->S,B->lossPos,B->tgt,B->nPos,G1); // accumulate B on top (no zero)
  zeroGrad(G2);
  lossGrad(W,B->ids,B->S,B->lossPos,B->tgt,B->nPos,G2);
  double dAcc=0; for(int i=0;i<NPARAM;i++){ double d=fabs(G1[i]-G2[i]); if(d>dAcc) dAcc=d; }
  zeroGrad(G3);
  lossGrad(W,B->ids,B->S,B->lossPos,B->tgt,B->nPos,G3);
  double dFresh=0; for(int i=0;i<NPARAM;i++){ double d=fabs(G3[i]-G2[i]); if(d>dFresh) dFresh=d; }
  printf("accum: accumulatedVsFresh=%.6g (must be >1e-9, proves sensitivity) freshVsFreshRecompute=%.6g (must be 0)\n",dAcc,dFresh);
  if(!(dAcc>1e-9)) fail=1;
  if(dFresh!=0.0) fail=1;
  // (b) zeroGrad really zeroes bytes
  memset(G1,0xAB,(size_t)NPARAM*sizeof(double)); zeroGrad(G1);
  double *z=dalloc(NPARAM); int zIsZero = (memcmp(G1,z,(size_t)NPARAM*sizeof(double))==0); free(z);
  printf("accum: zeroGradByteExact=%d\n",zIsZero);
  if(!zIsZero) fail=1;
  // (c) cross-step: after one normon step, zeroed grads == fresh grads at new W (no stale accumulation)
  zeroGrad(G2); lossGrad(W,B->ids,B->S,B->lossPos,B->tgt,B->nPos,G2);
  double gn=0; for(int i=0;i<NPARAM;i++) gn+=G2[i]*G2[i]; gn=sqrt(gn);
  if(gn>1) for(int i=0;i<NPARAM;i++) G2[i]*=(1.0/gn);
  normonStep(G2,1,0.003,W);
  zeroGrad(G1); lossGrad(W,B->ids,B->S,B->lossPos,B->tgt,B->nPos,G1); // G1 was poisoned then zeroed above
  dFresh=0; for(int i=0;i<NPARAM;i++){ G3[i]=G1[i]; }
  zeroGrad(G2); lossGrad(W,B->ids,B->S,B->lossPos,B->tgt,B->nPos,G2);
  for(int i=0;i<NPARAM;i++){ double d=fabs(G3[i]-G2[i]); if(d>dFresh) dFresh=d; }
  printf("accum: postStepFreshVsFresh=%.6g (must be 0)\n",dFresh);
  if(dFresh!=0.0) fail=1;
  free(G1); free(G2); free(G3); free(W);
  printf("test-accum %s\n", fail?"FAIL":"PASS");
  return fail;
}
// cyclic Jacobi eigenvalues of symmetric n x n (n<=64), eigenvalues written ascending into out[]
static void jacobiEigen(double*Ain,int n,double*out){
  double *A=dalloc((size_t)n*n); memcpy(A,Ain,(size_t)n*n*sizeof(double));
  for(int sweep=0;sweep<100;sweep++){
    double off=0; for(int i=0;i<n;i++) for(int j=i+1;j<n;j++) off+=A[i*n+j]*A[i*n+j];
    if(sqrt(off)<1e-14) break;
    for(int p=0;p<n;p++) for(int q=p+1;q<n;q++){
      double apq=A[p*n+q]; if(fabs(apq)<1e-16) continue;
      double app=A[p*n+p], aqq=A[q*n+q];
      double tau=(aqq-app)/(2*apq);
      double t=(tau>=0?1.0:-1.0)/(fabs(tau)+sqrt(1+tau*tau));
      double c=1.0/sqrt(1+t*t), s=t*c;
      for(int k=0;k<n;k++){ double akp=A[k*n+p], akq=A[k*n+q]; A[k*n+p]=c*akp-s*akq; A[k*n+q]=s*akp+c*akq; }
      for(int k=0;k<n;k++){ double apk=A[p*n+k], aqk=A[q*n+k]; A[p*n+k]=c*apk-s*aqk; A[q*n+k]=s*apk+c*aqk; }
    }
  }
  for(int i=0;i<n;i++) out[i]=A[i*n+i];
  free(A);
  for(int i=0;i<n;i++) for(int j=i+1;j<n;j++) if(out[j]<out[i]){ double t=out[i]; out[i]=out[j]; out[j]=t; }
}
static int test_polar(const char*fixtureBin){
  int fail=0;
  double *data=dalloc(24576);
  FILE*f=fopen(fixtureBin,"rb");
  if(!f){ printf("polar fixture open FAIL %s\n",fixtureBin); return 1; }
  size_t rd=fread(data,sizeof(double),24576,f); fclose(f);
  if(rd!=24576){ printf("polar fixture short\n"); return 1; }
  const double *Min=data, *Pexp=data+12288;
  double *P=dalloc(12288);
  polarJacobi(Min,192,64,P);
  double *Pcub=dalloc(12288); polarCubic(Min,192,64,Pcub);
  double mdCub=0; for(int i=0;i<12288;i++){ double d=fabs(P[i]-Pcub[i]); if(d>mdCub) mdCub=d; }
  printf("polar-JacobiVsCubic maxAbsDiff=%.6g (gate <1e-9)\n",mdCub);
  if(!(mdCub<1e-9)) fail=1;
  free(Pcub);
  double md=0; for(int i=0;i<12288;i++){ double d=fabs(P[i]-Pexp[i]); if(d>md) md=d; }
  // ortho resid ||P^T P - I64||_F
  double *G=dalloc(64*64);
  for(int i=0;i<64;i++) for(int j=0;j<64;j++){ double s=0; for(int k=0;k<192;k++) s+=P[k*64+i]*P[k*64+j]; G[i*64+j]=s-(i==j?1.0:0.0); }
  double resid=0; for(int i=0;i<4096;i++) resid+=G[i]*G[i]; resid=sqrt(resid);
  printf("polar-fixture: maxAbsDiffVsJS=%.6g (gate <1e-10) orthoResidFro=%.6g (gate <1e-12)\n",md,resid);
  if(!(md<1e-10)) fail=1;
  if(!(resid<1e-12)) fail=1;
  // rank-13 synthetic: A = L(192x13) R(13x64), deterministic LCG
  Rng r={777};
  double *L=dalloc(192*13), *R=dalloc(13*64), *A=dalloc(12288);
  for(int i=0;i<192*13;i++) L[i]=rng_next(&r)*2-1;
  for(int i=0;i<13*64;i++) R[i]=rng_next(&r)*2-1;
  for(int i=0;i<192;i++) for(int j=0;j<64;j++){ double s=0; for(int k=0;k<13;k++) s+=L[i*13+k]*R[k*64+j]; A[i*64+j]=s; }
  double *P2=dalloc(12288); polarJacobi(A,192,64,P2);
  double fro=0; for(int i=0;i<12288;i++) fro+=P2[i]*P2[i]; fro=sqrt(fro);
  for(int i=0;i<64;i++) for(int j=0;j<64;j++){ double s=0; for(int k=0;k<192;k++) s+=P2[k*64+i]*P2[k*64+j]; G[i*64+j]=s; }
  double eig[64]; jacobiEigen(G,64,eig);
  int nOne=0,nZero=0; for(int i=0;i<64;i++){ if(fabs(eig[i]-1.0)<1e-6) nOne++; else if(fabs(eig[i])<1e-8) nZero++; }
  double resid2=0; for(int i=0;i<64;i++) for(int j=0;j<64;j++){ double d=G[i*64+j]-(i==j?1.0:0.0); resid2+=d*d; } resid2=sqrt(resid2);
  printf("polar-rank13: fro(P)=%.9g (expect sqrt13=%.9g) eigCount~1=%d (expect 13) eigCount~0=%d (expect 51) residFroVsI64=%.9g (expect sqrt51=%.9g)\n",
         fro,sqrt(13.0),nOne,nZero,resid2,sqrt(51.0));
  if(nOne!=13) fail=1;
  if(nZero!=51) fail=1;
  if(fabs(fro-sqrt(13.0))>1e-6) fail=1;
  if(fabs(resid2-sqrt(51.0))>1e-4) fail=1;
  printf("test-polar %s\n", fail?"FAIL":"PASS");
  free(data); free(P); free(G); free(L); free(R); free(A); free(P2);
  return fail;
}
static const char*EXP_T1[4][2]={{"8566+2783=","11349"},{"90+91+76+27=","1810\n7520\n4820"},{"023+057+722+925=","0800\n2080\n7271"},{"361+980+626+935=","1431\n7691\n2092"}};
static const char*EXP_T2[4][2]={{"8566+2783=","90\n41\n31\n11\n11349"},{"90+91+76+27=","10\n81\n10\n00\n1810\n70\n51\n20\n00\n7520\n41\n80\n20\n00\n4820"},{"023+057+722+925=","01\n80\n00\n00\n0800\n20\n01\n80\n00\n2080\n70\n20\n71\n10\n7271"},{"361+980+626+935=","10\n41\n31\n10\n1431\n70\n60\n90\n10\n7691\n21\n01\n91\n20\n2092"}};
static const char*EXP_T3[4][2]={{"8566+2783=","11349"},{"90+91+76+27=","10\n81\n10\n00\n1810\n70\n51\n20\n00\n7520\n41\n80\n20\n00\n4820"},{"023+057+722+925=","01\n80\n00\n00\n0800\n20\n01\n80\n00\n2080\n70\n20\n71\n10\n7271"},{"361+980+626+935=","10\n41\n31\n10\n1431\n70\n60\n90\n10\n7691\n21\n01\n91\n20\n2092"}};
static int test_streams(void){
  int fail=0;
  const char*arms[3]={"T1","T2","T3"};
  const char*(*exps[3])[2]={(const char*(*)[2])EXP_T1,(const char*(*)[2])EXP_T2,(const char*(*)[2])EXP_T3};
  for(int a=0;a<3;a++){
    Rng r={2718};
    for(int k=0;k<4;k++){ Item it; drawAllT(&r,arms[a],&it);
      if(strcmp(it.prompt,exps[a][k][0])!=0 || strcmp(it.target,exps[a][k][1])!=0){
        printf("streams MISMATCH %s[%d]: got [%s|%s] expect [%s|%s]\n",arms[a],k,it.prompt,it.target,exps[a][k][0],exps[a][k][1]); fail=1; }
    }
  }
  double av[16];
  alphaVec(1,600,"stag",av);
  if(fabs(av[14]-1.0/300.0)>1e-15) fail=1;
  alphaVec(300,600,"stag",av);
  printf("streams: alpha@1[14]=%.17g (expect %.17g) alpha@300[0]=%.17g (expect 0.0625)\n",1.0/300.0,1.0/300.0,av[0]);
  if(fabs(av[0]-0.0625)>1e-15) fail=1;
  if(fabs(av[1]-0.1875)>1e-15) fail=1;
  if(fabs(av[2]-0.125)>1e-15) fail=1;
  printf("test-streams %s\n", fail?"FAIL":"PASS");
  return fail;
}
static int test_gradcheck(const char*warmPath){
  double *W=dalloc(NPARAM); if(loadWarm(warmPath,W)!=0){ printf("loadWarm FAIL\n"); return 1; }
  int fail=0;
  double *grad=dalloc(NPARAM);
  double *grad2=dalloc(NPARAM2); memset(grad2,0,(size_t)NPARAM2*sizeof(double));
  if(!W2G){ W2G=dalloc(NPARAM2); Rng r2={777}; for(int i=0;i<NPARAM2;i++) W2G[i]=rng_next(&r2)*0.04-0.02; }
  const char*cfgs[9]={"alpha0","alpha300stag","alpha300stag+qknorm","alpha300stag+wdigit8","loopK3a05","loopK3a0","mtpB03","imtpB03","teachA03T2"};
  for(int cfg=0;cfg<9;cfg++){
    LOOPK=1; LOOPA_CUR=1.0; MTPBETA=0; IMTPBETA=0; TEACHMODE=0; WDIGIT=1.0;
    if(cfg==0){ for(int j=0;j<16;j++) ALPHA[j]=0.0; QKNORM=0; }
    else if(cfg==1){ alphaVec(300,600,"stag",ALPHA); QKNORM=0; }
    else if(cfg==2){ alphaVec(300,600,"stag",ALPHA); QKNORM=1; }
    else if(cfg==3){ alphaVec(300,600,"stag",ALPHA); QKNORM=0; WDIGIT=8.0; }
    else if(cfg==4){ alphaVec(300,600,"stag",ALPHA); QKNORM=0; LOOPK=3; LOOPA_CUR=0.5; }
    else if(cfg==5){ alphaVec(300,600,"stag",ALPHA); QKNORM=0; LOOPK=3; LOOPA_CUR=0.0; }
    else if(cfg==6){ alphaVec(300,600,"stag",ALPHA); QKNORM=0; MTPBETA=0.3; }
    else if(cfg==7){ alphaVec(300,600,"stag",ALPHA); QKNORM=0; IMTPBETA=0.3; }
    else { alphaVec(300,600,"stag",ALPHA); QKNORM=0; TEACHMODE=1; TEACH_ALPHA=0.3; TEACH_TEMP=2.0;
      if(!WtG) WtG=dalloc(NPARAM); memcpy(WtG,W,(size_t)NPARAM*sizeof(double)); }
    double worst=0;
    for(int it=0;it<3;it+=2){ // bin44 and tern
      const FixItem*fi=&FIXITEMS[it];
      double *teachBuf=NULL;
      if(TEACHMODE){
        FwdCache fct; memset(&fct,0,sizeof(fct)); forwardAll(WtG,fi->ids,fi->S,&fct);
        teachBuf=dalloc((size_t)fi->S*V); memcpy(teachBuf,fct.logits,(size_t)fi->S*V*sizeof(double)); freeFwd(&fct);
      }
      zeroGrad(grad); memset(grad2,0,(size_t)NPARAM2*sizeof(double));
      lossGradG(W,fi->ids,fi->S,fi->lossPos,fi->tgt,fi->nPos,grad,grad2,teachBuf);
      double h=1e-6;
      for(int gi=0;gi<11;gi++){
        int ix=GCIDX[gi]; double orig=W[ix];
        W[ix]=orig+h; double lp=lossOnlyG(W,fi->ids,fi->S,fi->lossPos,fi->tgt,fi->nPos,teachBuf);
        W[ix]=orig-h; double lm=lossOnlyG(W,fi->ids,fi->S,fi->lossPos,fi->tgt,fi->nPos,teachBuf);
        W[ix]=orig;
        double fd=(lp-lm)/(2*h);
        double scaled=fabs(grad[ix]-fd)/(1e-7+1e-4*fabs(fd));
        if(scaled>worst) worst=scaled;
      }
      free(teachBuf);
      if(cfg==7){
        int ix2s[3]={0,400,831};
        for(int gi=0;gi<3;gi++){
          int ix=ix2s[gi]; double orig=W2G[ix];
          W2G[ix]=orig+h; double lp=lossOnlyG(W,fi->ids,fi->S,fi->lossPos,fi->tgt,fi->nPos,NULL);
          W2G[ix]=orig-h; double lm=lossOnlyG(W,fi->ids,fi->S,fi->lossPos,fi->tgt,fi->nPos,NULL);
          W2G[ix]=orig;
          double fd=(lp-lm)/(2*h);
          double scaled=fabs(grad2[ix]-fd)/(1e-7+1e-4*fabs(fd));
          if(scaled>worst) worst=scaled;
        }
      }
    }
    printf("gradcheck %s: scaledMax=%.6g (gate <1.0)\n",cfgs[cfg],worst);
    if(!(worst<1.0)) fail=1;
  }
  QKNORM=0; WDIGIT=1.0;
  LOOPK=1; LOOPA_CUR=1.0; MTPBETA=0; IMTPBETA=0; TEACHMODE=0;
  free(grad); free(W);
  printf("test-gradcheck %s\n", fail?"FAIL":"PASS");
  return fail;
}
// JS trainC 1-step oracle samples (generated 2026-12-18 from hr166-sweep.js, seed2718 T1 stag600)
static const int OPT_IDX[111]={0,17,64,65,900,997,1994,2991,3988,4985,5000,5982,6979,7976,8973,9970,10967,11964,12345,12961,13958,14955,15952,16949,17946,18943,19940,20937,21934,22931,23928,24925,25922,26919,27916,28913,29910,30907,31904,32901,33898,34895,35892,36889,37886,38883,39880,40000,40877,41874,42871,43868,44865,45862,46859,47856,48853,49850,50847,51844,52841,53838,54835,55832,56829,57826,58823,59820,60817,61814,62811,63808,64805,65802,66799,67796,68793,69790,70787,71784,72781,73778,74775,75772,76769,77766,77777,78763,79760,80757,81754,82751,83748,84745,85742,86739,87736,88733,89730,90727,91724,92721,93718,94715,95712,96709,97706,98703,99700,99999,100031};
static const double OPT_VAL[111]={0.19916427293886516,-0.3016393460531835,-0.2118329151147513,0.004371818726558573,0.7307651880870736,3.7040124239277534,-0.23373712466136426,0.045679287356520965,-0.34275595267432973,0.006980888097372433,-0.18768929636664256,-0.28702838973198735,-0.009175299194662978,0.09192599379363989,0.005292904522488865,-0.024843963464300334,-0.04293098763944051,0.10108171711937504,0.026651113864059855,-0.40096401706955725,0.000005896066165344931,0.16085280289255213,-0.05851247424036723,-0.01254810821528761,-0.2714519289562634,0.1321854846720265,-0.24891024732127637,-0.003140671147599237,0.14243337560749614,0.2475886509690159,0.5536032668650637,0.21114080567901408,0.14483412409120658,0.294583540727398,0.1307256815870433,-0.05612533554674804,-0.23242568417721488,-0.19333125278594487,-0.3761160814661535,0.033656240110578314,0.11975492243032297,-0.32182593792888764,0.3197181548997897,-0.43598094763529144,-0.7019727714157953,0.0395141730162763,0.4397559510623592,-0.4924564493004218,0.2193129663184851,0.2409066529133309,-0.8987880516198493,0.04041907261551559,-0.2582562542191371,-0.28552731188922253,0.07762566088750111,0.40093297885914897,0.5096825336992455,-0.07295829441127887,-0.016082356553941655,0.10954502062883278,0.2114779373585993,-0.28586047634005457,-0.029289034489034724,0.08786831163259441,-0.020224509875877983,-0.24912194211045968,-0.18969549518649143,-0.4784363951653089,-0.4952209609780817,-0.14216288994125328,-0.23373423454345746,-0.4367584115995227,-0.129622616426637,0.31080761334748075,-0.1639816001560671,-0.5877936883950885,0.11851750435073265,-0.19672537395162104,0.10266378107438352,-0.12551067080866324,0.48947132188803083,-0.9210857985693933,-0.2870640426194507,0.2531163956373709,-0.1482639650835663,0.09379503644141457,-0.2028301348859111,0.9474247304636741,0.9105640561778572,0.22427293892142083,0.09325096754335348,0.5349875117536502,-0.1237068932557895,-0.2525415492763782,-0.5696599121683247,0.3420773019495575,0.3258084049793718,0.01744227771637237,-0.03656199314434369,0.2017962751422002,-0.2953886554034579,-0.022592464645845245,0.2947497922302893,-0.5494405912503427,-0.18056733898546032,0.6512525707355822,-0.0761359396023368,-0.12364782502151384,0.013188537780198583,0.08669622646343784,-0.1872099581464482};
static int test_optstep(const char*warmPath){
  double *W=dalloc(NPARAM); if(loadWarm(warmPath,W)!=0){ printf("loadWarm FAIL\n"); return 1; }
  QKNORM=0;
  alphaVec(1,600,"stag",ALPHA);
  Rng rng={2718};
  double *gAcc=dalloc(NPARAM); zeroGrad(gAcc);
  double *gi=dalloc(NPARAM);
  for(int b=0;b<16;b++){
    Item it; drawAllT(&rng,"T1",&it);
    int ids[512],lp[256],lt[256],S,pl,np; itemToIds(&it,ids,lp,lt,&S,&pl,&np);
    zeroGrad(gi);
    lossGrad(W,ids,S,lp,lt,np,gi);
    for(int i=0;i<NPARAM;i++) gAcc[i]+=gi[i]/16.0;
  }
  free(gi);
  clipGrad(gAcc);
  normonStep(gAcc,1,0.003,W);
  double md=0; int worstIx=-1;
  for(int k=0;k<111;k++){ double d=fabs(W[OPT_IDX[k]]-OPT_VAL[k]); if(d>md){md=d; worstIx=OPT_IDX[k];} }
  double checksum=0; for(int i=0;i<NPARAM;i++) checksum+=W[i];
  printf("optstep: maxAbsDiffVsJS1Step=%.6g at idx %d (gate <1e-8) checksum=%.17g (oracle 345.68067985034753)\n",md,worstIx,checksum);
  int fail=0;
  if(!(md<1e-8)) fail=1;
  if(fabs(checksum-345.68067985034753)>1e-6) fail=1;
  free(gAcc); free(W);
  printf("test-optstep %s\n", fail?"FAIL":"PASS");
  return fail;
}

// ================= TRAIN =================
static const char* getArg(int argc,char**argv,const char*name,const char*def){
  for(int i=0;i+1<argc;i++) if(strcmp(argv[i],name)==0) return argv[i+1];
  return def;
}
static int hasArg(int argc,char**argv,const char*name){ for(int i=0;i<argc;i++) if(strcmp(argv[i],name)==0) return 1; return 0; }
// ---- doc392 abst discriminator (eval-only): minimal-pair block0 activation patch, T5 ----
// Pairs: columns>=k shared (digit pairs 5..9 -> carry propagates, chain>=3 by construction check);
// lower columns force carry-in(k)=0 (it0, sums<=6) vs 1 (it1, 9+9). Sham itS: carry0, different lower digits.
static void abstMakePair(Rng*rng,int Wd,int k,Item*it0,Item*it1,Item*itSh){
  int da0[8]={0},db0[8]={0},da1[8]={0},db1[8]={0},das[8]={0},dbs[8]={0};
  for(int j=k;j<Wd;j++){ int x=5+(int)(rng_next(rng)*5.0); int y=5+(int)(rng_next(rng)*5.0); da0[j]=da1[j]=das[j]=x; db0[j]=db1[j]=dbs[j]=y; }
  for(int j=0;j<k;j++){
    da0[j]=(int)(rng_next(rng)*4.0); db0[j]=(int)(rng_next(rng)*4.0);
    da1[j]=9; db1[j]=9;
    das[j]=1+(int)(rng_next(rng)*3.0); dbs[j]=1+(int)(rng_next(rng)*3.0);
  }
  int a0=0,b0=0,a1=0,b1=0,as=0,bs=0,p=1;
  for(int j=0;j<Wd;j++){ a0+=da0[j]*p; b0+=db0[j]*p; a1+=da1[j]*p; b1+=db1[j]*p; as+=das[j]*p; bs+=dbs[j]*p; p*=10; }
  snprintf(it0->prompt,sizeof(it0->prompt),"%0*d+%0*d=",Wd,a0,Wd,b0); encBin("T5",a0,b0,Wd,it0->target);
  snprintf(it1->prompt,sizeof(it1->prompt),"%0*d+%0*d=",Wd,a1,Wd,b1); encBin("T5",a1,b1,Wd,it1->target);
  snprintf(itSh->prompt,sizeof(itSh->prompt),"%0*d+%0*d=",Wd,as,Wd,bs); encBin("T5",as,bs,Wd,itSh->target);
}
static double* abstLc0(const double*W,const char*prompt){
  int ids[512],S=0; for(int i=0;prompt[i];i++) ids[S++]=tok_of_char(prompt[i]);
  double *tca,*tsa; trigBuildG(ids,S,&tca,&tsa);
  double *x0=embedG(W,ids,S);
  PassCache pc; memset(&pc,0,sizeof(pc)); forwardPassG(W,x0,&pc,tca,tsa,S);
  double *out=dalloc((size_t)S*E); memcpy(out,pc.lc[0].xOut,(size_t)S*E*sizeof(double));
  freePassG(&pc); free(x0); free(tca); free(tsa); return out;
}
static void abstCalibU(const double*W,int lo,double*uOut){ // dir from disjoint-seed calibration pairs, frozen before scored pairs
  memset(uOut,0,(size_t)E*sizeof(double));
  Rng rng={555001};
  for(int it=0;it<40;it++){
    int Wd=(it%2?5:4); int span=Wd-2; if(span<1) span=1;
    int k=1+(int)(rng_next(&rng)*(double)span); if(k>Wd-1) k=Wd-1;
    Item i0,i1,iS; abstMakePair(&rng,Wd,k,&i0,&i1,&iS);
    double *r0=abstLc0(W,i0.prompt); double *r1=abstLc0(W,i1.prompt); int S=(int)strlen(i0.prompt);
    for(int p=lo;p<S;p++) for(int i=0;i<E;i++) uOut[i]+=r1[p*E+i]-r0[p*E+i];
    free(r0); free(r1);
  }
  double nrm=0; for(int i=0;i<E;i++) nrm+=uOut[i]*uOut[i]; nrm=sqrt(nrm);
  if(nrm>0) for(int i=0;i<E;i++) uOut[i]/=nrm;
}
static void r3CalibU(const double*W,double*uOut){
  double *s0=dalloc((size_t)E); double *s1=dalloc((size_t)E);
  for(int i=0;i<E;i++){ s0[i]=0; s1[i]=0; }
  long c0=0,c1=0;
  for(int Wd=4;Wd<=5;Wd++){
    Item *set=(Item*)malloc(sizeof(Item)*60); armSetBin("T5",Wd,60,555001,set);
    for(int iti=0;iti<60;iti++){
      int ids[512],lp[256],lt[256],S,pl,np; itemToIds(&set[iti],ids,lp,lt,&S,&pl,&np);
      int a=0,b=0; if(sscanf(set[iti].prompt,"%d+%d=",&a,&b)!=2) continue;
      int cOut[16]; { int c=0; for(int k=0;k<Wd;k++){ int p10=1; for(int t=0;t<k;t++)p10*=10; int sm=((a/p10)%10)+((b/p10)%10)+c; c=(sm>=10)?1:0; cOut[k]=c; } }
      int eq=-1; for(int i=0;i<S;i++) if(ids[i]==12){eq=i;break;}
      if(eq<0) continue;
      double *tca,*tsa; trigBuildG(ids,S,&tca,&tsa);
      double *x0=embedG(W,ids,S);
      PassCache pc; memset(&pc,0,sizeof(pc)); forwardPassG(W,x0,&pc,tca,tsa,S);
      for(int tt=0;tt<4*Wd-1;tt++){
        int col,dig=0;
        if(tt<3){ col=0; dig=(tt==1); } else { int q=tt-3; col=1+q/4; dig=(q%4==2); }
        if(!dig) continue;
        int pp=eq+1+tt; if(pp<0||pp>=S) continue;
        const double*row=pc.lc[1].xOut+pp*E;
        if(cOut[col]){ for(int i=0;i<E;i++) s1[i]+=row[i]; c1++; } else { for(int i=0;i<E;i++) s0[i]+=row[i]; c0++; }
      }
      freePassG(&pc); free(x0); free(tca); free(tsa);
    }
    free(set);
  }
  for(int i=0;i<E;i++) uOut[i]=(c1>0?s1[i]/(double)c1:0)-(c0>0?s0[i]/(double)c0:0);
  free(s0); free(s1);
  double nrm=0; for(int i=0;i<E;i++) nrm+=uOut[i]*uOut[i]; nrm=sqrt(nrm);
  if(nrm>0) for(int i=0;i<E;i++) uOut[i]/=nrm;
}
static void abstGenR3(const double*W,const Item*recip,double*uVec,int slot,int lo,char*gen){
  int ids[512]; int S=0;
  for(int i=0;recip->prompt[i];i++) ids[S++]=tok_of_char(recip->prompt[i]);
  int tl=(int)strlen(recip->target);
  double *lg=dalloc((size_t)512*V);
  ABST1_EQ=S-1; ABST1_WD=(S-1)/2;
  for(int s=0;s<tl;s++){
    ABST1_ON=1; ABST1_MODE=2; ABST1_U=uVec; ABST1_SLOT=slot; ABST1_LO=lo;
    forwardDeliverG(W,ids,S,lg);
    ABST1_ON=0;
    int row=(S-1)*V,best=0; double bv=lg[row];
    for(int t=1;t<V;t++) if(lg[row+t]>bv){ bv=lg[row+t]; best=t; }
    gen[s]=VOCAB_STR[best]; ids[S++]=best;
  }
  gen[tl]=0; free(lg);
}
static void abstGen(const double*W,const Item*recip,const Item*donor,int mode,double*uVec,int lo,char*gen){
  int ids[512],dids[512]; int S=0;
  for(int i=0;recip->prompt[i];i++) ids[S++]=tok_of_char(recip->prompt[i]);
  int tl=(int)strlen(recip->target);
  double *lg=dalloc((size_t)512*V);
  for(int s=0;s<tl;s++){
    if(donor){
      int Sd=0; for(int i=0;donor->prompt[i];i++) dids[Sd++]=tok_of_char(donor->prompt[i]);
      for(int i=0;i<s;i++) dids[Sd++]=tok_of_char(gen[i]); // lockstep: donor prefix = recip generated so far
      double *tca,*tsa; trigBuildG(dids,Sd,&tca,&tsa);
      double *x0d=embedG(W,dids,Sd);
      PassCache pcD; memset(&pcD,0,sizeof(pcD)); forwardPassG(W,x0d,&pcD,tca,tsa,Sd);
      ABST_DONOR=pcD.lc[0].xOut; ABST_U=uVec; ABST_MODE=mode; ABST_LO=lo; ABST_ON=1;
      double *tca2,*tsa2; trigBuildG(ids,S,&tca2,&tsa2);
      double *x0=embedG(W,ids,S);
      PassCache pcR; memset(&pcR,0,sizeof(pcR)); forwardPassG(W,x0,&pcR,tca2,tsa2,S);
      ABST_ON=0; ABST_DONOR=NULL;
      memcpy(lg,pcR.logits,(size_t)S*V*sizeof(double));
      freePassG(&pcR); free(x0); free(tca2); free(tsa2);
      freePassG(&pcD); free(x0d); free(tca); free(tsa);
    } else if(mode==2){
      ABST_ON=1; ABST_MODE=2; ABST_U=uVec; ABST_DONOR=NULL; ABST_LO=lo;
      forwardDeliverG(W,ids,S,lg);
      ABST_ON=0; ABST_DONOR=NULL;
    } else {
      forwardDeliverG(W,ids,S,lg);
    }
    int row=(S-1)*V,best=0; double bv=lg[row];
    for(int t=1;t<V;t++) if(lg[row+t]>bv){ bv=lg[row+t]; best=t; }
    gen[s]=VOCAB_STR[best]; ids[S++]=best;
  }
  gen[tl]=0; free(lg);
}
static void abstScoreR(const char*recipT,const char*donorT,const char*gen,int lo,int hi,long*nSc,long*nFD,long*nFO){ // doc396 v2: scored positions in [lo,hi)
  int tl=(int)strlen(recipT); if(hi>tl) hi=tl;
  for(int s=lo;s<hi;s++){
    if(recipT[s]==donorT[s]) continue;
    (*nSc)++;
    if(gen[s]==donorT[s]) (*nFD)++;
    else if(gen[s]!=recipT[s]) (*nFO)++;
  }
}
static void attnRun(const double*W,int argc,char**argv){ // doc411 queuebuild: block attention prev/self mass by position x width (eval-only)
  const char*arm=getArg(argc,argv,"--arm","T5");
  int nWant=atoi(getArg(argc,argv,"--attnn","60"));
  printf(",\"attn\":{\"arm\":\"%s\",\"heads\":%d,\"widths\":{",arm,H);
  int firstW=1;
  for(int Wd=4;Wd<=7;Wd++){
    Item *set=(Item*)malloc(sizeof(Item)*(size_t)nWant); armSetBin(arm,Wd,nWant,2026,set);
    double sumP[2][64]={0},sumS[2][64]={0}; long cnt[64]={0}; int maxS=0; double sumO[2][17]={0}; long cntO[17]={0};
    for(int iti=0;iti<nWant;iti++){
      int ids[512],lp[256],lt[256],S,pl,np; itemToIds(&set[iti],ids,lp,lt,&S,&pl,&np);
      if(S>60) continue; if(S>maxS)maxS=S;
      double *tca,*tsa; trigBuildG(ids,S,&tca,&tsa);
      double *x0=embedG(W,ids,S);
      PassCache pc; memset(&pc,0,sizeof(pc)); forwardPassG(W,x0,&pc,tca,tsa,S);
      for(int b=0;b<2;b++) for(int i=0;i<S;i++){
        double mp=0,ms=0;
        for(int h=0;h<H;h++){ const double*am=pc.lc[b].attn+(h*S+i)*S; ms+=am[i]; if(i>0) mp+=am[i-1]; }
        sumS[b][i]+=ms/H; if(i>0) sumP[b][i]+=mp/H; for(int off=1;off<=16;off++) if(i>=off){ double mo=0; for(int h=0;h<H;h++){ const double*am2=pc.lc[b].attn+(h*S+i)*S; mo+=am2[i-off]; } sumO[b][off]+=mo/H; }
      }
      for(int i=0;i<S;i++) cnt[i]++; for(int off=1;off<=16;off++) if(S>off) cntO[off]+=S-off;
      freePassG(&pc); free(x0); free(tca); free(tsa);
    }
    printf("%s\"W%d\":{\"blk0Prev\":[",firstW?"":",",Wd); firstW=0;
    for(int b=0;b<2;b++){ if(b) printf("],\"blk%dPrev\":[",b); for(int i=0;i<maxS;i++) printf("%s%.4f",i?",":"",cnt[i]?sumP[b][i]/cnt[i]:0); }
    printf("],\"blk0Self\":["); for(int i=0;i<maxS;i++) printf("%s%.4f",i?",":"",cnt[i]?sumS[0][i]/cnt[i]:0);
    printf("],\"blk1Self\":["); for(int i=0;i<maxS;i++) printf("%s%.4f",i?",":"",cnt[i]?sumS[1][i]/cnt[i]:0);
    printf(",\"offMass\":["); for(int b=0;b<2;b++){ printf("%s[",b?",":""); for(int off=1;off<=16;off++) printf("%s%.4f",off>1?",":"",cntO[off]?sumO[b][off]/(double)cntO[off]:0.0); printf("]"); } printf("]"); printf(",\"maxS\":%d,\"n\":%d}",maxS,nWant);
    free(set);
  }
  printf("}}");
}
static void attnQRun(const double*W,const char*outPath){
  FILE*tf=outPath&&outPath[0]?fopen(outPath,"w"):stdout; if(!tf) return;
  int savedK=LOOPK; LOOPK=1; LOOPA_CUR=1.0; int gsx=TEACH?3:2;
  static const int WSx[3]={6,7,9}; static const int CSx[3]={0,5,6};
  for(int wi=0;wi<3;wi++){ int Wd=WSx[wi];
    Item*set=(Item*)malloc(sizeof(Item)*4); armSetBin("T5",Wd,4,2026,set);
    for(int iti=0;iti<4;iti++){
      int ids[512],lp[256],lt[256],S,pl,np; itemToIds(&set[iti],ids,lp,lt,&S,&pl,&np);
      int eq=-1; for(int i=0;i<S;i++) if(ids[i]==12){eq=i;break;} if(eq<0) continue;
      double*tca,*tsa; trigBuildG(ids,S,&tca,&tsa); double*x0=embedG(W,ids,S);
      PassCache pc; memset(&pc,0,sizeof(pc)); forwardPassG(W,x0,&pc,tca,tsa,S);
      for(int ci=0;ci<3;ci++){ int col=CSx[ci]; if(col>=Wd) continue;
        int qi=eq+gsx*col+3; if(qi<0||qi>=S) continue; double sigi=posSig(qi,ids,S);
        for(int b=0;b<2;b++) for(int h=0;h<H;h++){
          const double*am=pc.lc[b].attn+(h*S+qi)*S;
          int top[3]={-1,-1,-1}; double tw[3]={0,0,0};
          for(int j=0;j<=qi;j++){ double w=am[j]; for(int k=0;k<3;k++){ if(w>tw[k]){ for(int m=2;m>k;m--){ top[m]=top[m-1]; tw[m]=tw[m-1]; } top[k]=j; tw[k]=w; break; } } }
          fprintf(tf,"{\"q\":1,\"W\":%d,\"item\":%d,\"col\":%d,\"blk\":%d,\"head\":%d,\"top\":[",Wd,iti,col,b,h);
          for(int k=0;k<3;k++){ int j=top[k]; if(j<0) continue; double sg=posSig(j,ids,S); char tc=VOCAB_STR[ids[j]]; if(tc=='\n') tc='n'; fprintf(tf,"%s{\"tok\":\"%c\",\"idx\":%d,\"sig\":%.0f,\"dsig\":%.0f,\"w\":%.4f}",k?",":"",tc,j,sg,sigi-sg,tw[k]); }
          fprintf(tf,"]}\n");
        }
      }
      freePassG(&pc); free(x0); free(tca); free(tsa);
    }
    free(set);
  }
  LOOPK=savedK; if(tf!=stdout) fclose(tf);
}
static void tfEmitRun(const double*W){
  int savedK=LOOPK; LOOPK=1; LOOPA_CUR=1.0;
  printf(",\"tfEmit\":{\"widths\":{");
  for(int Wd=4;Wd<=7;Wd++){
    Item *set=(Item*)malloc(sizeof(Item)*60); armSetBin("T5",Wd,60,2026,set);
    long tfN[4]={0,0,0,0}, tfC[4]={0,0,0,0}; long frErr[4]={0,0,0,0}; long frExact=0;
    for(int iti=0;iti<60;iti++){
      int ids[512],lp[256],lt[256],S,pl,np; itemToIds(&set[iti],ids,lp,lt,&S,&pl,&np);
      int eq=-1; for(int i=0;i<S;i++) if(ids[i]==12){eq=i;break;}
      if(eq<0) continue;
      double *tca,*tsa; trigBuildG(ids,S,&tca,&tsa);
      double *x0=embedG(W,ids,S);
      PassCache pc; memset(&pc,0,sizeof(pc)); forwardPassG(W,x0,&pc,tca,tsa,S);
      for(int tt=0;tt<4*Wd-1;tt++){
        int pp=eq+1+tt; if(pp<1||pp>=S) continue;
        int slot; if(tt<3){ slot=(tt==0?1:(tt==1?0:2)); } else { int cy=(tt-3)%4; slot=(cy==0?3:(cy==1?1:(cy==2?0:2))); }
        int best=0; double bv=pc.logits[(pp-1)*V];
        for(int v=1;v<V;v++){ double vv=pc.logits[(pp-1)*V+v]; if(vv>bv){bv=vv;best=v;} }
        tfN[slot]++; if(best==ids[pp]) tfC[slot]++;
      }
      freePassG(&pc); free(x0); free(tca); free(tsa);
      {
        int gids[512]; int GS=0;
        for(int i=0;set[iti].prompt[i];i++) gids[GS++]=tok_of_char(set[iti].prompt[i]);
        int tl=(int)strlen(set[iti].target);
        double *lg=dalloc((size_t)512*V);
        int firstErr=-1;
        for(int s=0;s<tl;s++){
          forwardDeliverG(W,gids,GS,lg);
          int row=(GS-1)*V,best=0; double bv=lg[row];
          for(int v=1;v<V;v++) if(lg[row+v]>bv){ bv=lg[row+v]; best=v; }
          char gc=VOCAB_STR[best]; gids[GS++]=best;
          if(firstErr<0&&s<4*Wd-1&&gc!=set[iti].target[s]) firstErr=s;
        }
        free(lg);
        if(firstErr<0) frExact++; else { int tt=firstErr; int slot; if(tt<3){ slot=(tt==0?1:(tt==1?0:2)); } else { int cy=(tt-3)%4; slot=(cy==0?3:(cy==1?1:(cy==2?0:2))); } frErr[slot]++; }
      }
    }
    free(set);
    printf("%s\"%d\":{\"tfDigit\":[%ld,%ld],\"tfCin\":[%ld,%ld],\"tfCarry\":[%ld,%ld],\"tfSep\":[%ld,%ld],\"freeExact\":%ld,\"freeErrDigit\":%ld,\"freeErrCin\":%ld,\"freeErrCarry\":%ld,\"freeErrSep\":%ld}",Wd>4?",":"",Wd,tfC[0],tfN[0],tfC[1],tfN[1],tfC[2],tfN[2],tfC[3],tfN[3],frExact,frErr[0],frErr[1],frErr[2],frErr[3]);
  }
  printf("}}");
  LOOPK=savedK;
}
static void rawEsc(const char*s){
  for(int i=0;s[i];i++){ char c=s[i]; if(c==10) printf("\\n"); else if(c==34) printf("\\\""); else if(c==92) printf("\\\\"); else putchar(c); }
}
static int greedyRawStr(const double*W,const Item*it,char*gen){
  int ids[512]; int S=0;
  for(int i=0;it->prompt[i];i++) ids[S++]=tok_of_char(it->prompt[i]);
  int tl=(int)strlen(it->target);
  for(int s=0;s<tl;s++){
    FwdCache fc; memset(&fc,0,sizeof(fc)); forwardAll(W,ids,S,&fc);
    int row=(S-1)*V, best=0; double bv=fc.logits[row];
    for(int t=1;t<V;t++) if(fc.logits[row+t]>bv){ bv=fc.logits[row+t]; best=t; }
    freeFwd(&fc);
    gen[s]=VOCAB_STR[best]; ids[S++]=best;
  }
  gen[tl]=0;
  return strcmp(gen,it->target)==0;
}
static void rawPrintItem(const double*W,const char*kind,int Wd,int a,int b,const Item*it){
  char gen[512];
  int ex=greedyRawStr(W,it,gen);
  int fe=-1;
  for(int i=0;it->target[i];i++) if(gen[i]!=it->target[i]){ fe=i; break; }
  printf("{\"raw\":1,\"kind\":\"%s\",\"Wd\":%d,\"a\":%d,\"b\":%d,\"prompt\":\"",kind,Wd,a,b);
  rawEsc(it->prompt);
  printf("\",\"target\":\"");
  rawEsc(it->target);
  printf("\",\"gen\":\"");
  rawEsc(gen);
  printf("\",\"exact\":%d,\"fePos\":%d}\n",ex,fe);
}
static void rawAnsRun(const double*W){
  static const int cust[][3]={{5,99999,1},{6,99999,1},{6,999999,1},{5,99999,99999},{6,555555,555555},{6,100000,1},{4,9999,1},{5,9999,1},{6,123456,654321},{5,12345,54321},{6,999999,999999},{7,9999999,1},{5,89999,1},{6,899999,1},{7,999999,1},{6,100000,999999},{7,9999999,9999999},{7,1234567,7654321},{7,5000000,5000000},{7,1000000,1},{7,2222222,8888888},{7,8999999,1},{8,99999999,1},{8,12345678,87654321}};
  int nc=(int)(sizeof(cust)/sizeof(cust[0]));
  for(int i=0;i<nc;i++){ Item it; memset(&it,0,sizeof(it)); snprintf(it.prompt,sizeof(it.prompt),"%0*d+%0*d=",cust[i][0],cust[i][1],cust[i][0],cust[i][2]); encBin("T5",cust[i][1],cust[i][2],cust[i][0],it.target); rawPrintItem(W,"custom",cust[i][0],cust[i][1],cust[i][2],&it); }
  for(int Wd=4;Wd<=8;Wd++){
    Item *set=(Item*)malloc(sizeof(Item)*60); armSetBin("T5",Wd,60,2026,set);
    for(int i=0;i<60;i++){ int a=0,b=0; sscanf(set[i].prompt,"%d+%d=",&a,&b); rawPrintItem(W,"std",Wd,a,b,&set[i]); }
    free(set);
  }
}
static void tripEsc(FILE*f,const char*s){ for(int i=0;s[i];i++){ char c=s[i]; if(c==10) fprintf(f,"\\n"); else if(c==34) fprintf(f,"\\\""); else if(c==92) fprintf(f,"\\\\"); else fputc(c,f); } }
static void tripleRun(const double*W,const char*outPath){ CUR_OFFSET=0;
  FILE*tf=outPath&&outPath[0]?fopen(outPath,"w"):stdout; if(!tf) return;
  for(int Wd=4;Wd<=10;Wd++){
    Item*set=(Item*)malloc(sizeof(Item)*60); armSetBin("T5",Wd,60,2026,set);
    int quota[3]={4,3,3}; int took[3]={0,0,0}; int gs2=TEACH?3:2; int trLen=gs2*Wd;
    for(int i=0;i<60;i++){
      int a=0,b=0; if(sscanf(set[i].prompt,"%d+%d=",&a,&b)!=2) continue;
      int cm=carryChainLen(a,b); int bk=cm==0?0:(cm<=2?1:2); if(took[bk]>=quota[bk]) continue; took[bk]++;
      int ids[512]; int S=0; char gen[512];
      for(int t2=0;set[i].prompt[t2];t2++) ids[S++]=tok_of_char(set[i].prompt[t2]);
      int tl=(int)strlen(set[i].target); double*lg=dalloc((size_t)512*V);
      for(int s=0;s<tl;s++){ forwardDeliverG(W,ids,S,lg); int row=(S-1)*V,best=0; double bv=lg[row]; for(int t3=1;t3<V;t3++) if(lg[row+t3]>bv){ bv=lg[row+t3]; best=t3; } gen[s]=VOCAB_STR[best]; ids[S++]=best; }
      free(lg); gen[tl]=0;
      char tgTr[128],prTr[128],tgAn[32],prAn[32];
      snprintf(tgTr,sizeof(tgTr),"%.*s",trLen,set[i].target); snprintf(prTr,sizeof(prTr),"%.*s",trLen,gen);
      snprintf(tgAn,sizeof(tgAn),"%s",set[i].target+trLen); snprintf(prAn,sizeof(prAn),"%s",gen+trLen);
      const char*err="digit"; int tOk=strcmp(tgTr,prTr)==0, aOk=strcmp(tgAn,prAn)==0;
      if(tOk&&aOk) err="ok"; else if(!tOk) err="trace";
      else { int cntT[256]={0},cntP[256]={0}; for(int k=0;tgAn[k];k++) cntT[(unsigned char)tgAn[k]]++; for(int k=0;prAn[k];k++) cntP[(unsigned char)prAn[k]]++; int same=1; for(int k=0;k<256;k++) if(cntT[k]!=cntP[k]) same=0; int msdOnly=1; int la=(int)strlen(tgAn)-1; for(int k=0;tgAn[k];k++) if(tgAn[k]!=prAn[k]&&k!=la) msdOnly=0; if(tgAn[la]==prAn[la]) msdOnly=0; if(same&&!aOk) err="copy"; else if(msdOnly) err="msd"; }
      fprintf(tf,"{\"triple\":1,\"w\":%d,\"off\":0,\"cmax\":%d,\"in\":\"",Wd,cm); tripEsc(tf,set[i].prompt);
      fprintf(tf,"\",\"tgt_tr\":\""); tripEsc(tf,tgTr); fprintf(tf,"\",\"pred_tr\":\""); tripEsc(tf,prTr);
      fprintf(tf,"\",\"tgt_ans\":\""); tripEsc(tf,tgAn); fprintf(tf,"\",\"pred_ans\":\""); tripEsc(tf,prAn);
      fprintf(tf,"\",\"err\":\"%s\"}\n",err);
    }
    free(set);
  }
  if(tf!=stdout) fclose(tf);
}
static void q2OrthoVec(const double*u3,int sd,double*out){ Rng r={(uint32_t)sd}; double d=0,n=0; for(int i=0;i<E;i++) out[i]=redoGauss(&r); for(int i=0;i<E;i++) d+=out[i]*u3[i]; for(int i=0;i<E;i++) out[i]-=d*u3[i]; for(int i=0;i<E;i++) n+=out[i]*out[i]; n=sqrt(n); if(n>0) for(int i=0;i<E;i++) out[i]/=n; }
static void abstRun(const double*W,int argc,char**argv){
  const char*modeS=getArg(argc,argv,"--abstmode","full");
  int r3slot=(strcmp(modeS,"r3d")==0||strcmp(modeS,"r3o")==0?2:(strcmp(modeS,"r3c")==0?1:0));
  int mode=strcmp(modeS,"dir")==0?1:(strcmp(modeS,"abl")==0?2:((strcmp(modeS,"r3d")==0||strcmp(modeS,"r3c")==0||strcmp(modeS,"r3a")==0)?3:(strcmp(modeS,"r3o")==0?4:0)));
  int lo=atoi(getArg(argc,argv,"--abstlo","0"));
  int nPairs=atoi(getArg(argc,argv,"--abstn","60"));
  int seed=atoi(getArg(argc,argv,"--abstseed","99173"));
  int savedK=LOOPK; LOOPK=1; LOOPA_CUR=1.0;
  double *uVec=NULL,*uRand=NULL;
  if(mode>=1){
    uVec=dalloc(E); abstCalibU(W,lo,uVec);
    uRand=dalloc(E); Rng rr={(uint32_t)(seed+777)}; double nrm=0;
    for(int i=0;i<E;i++){ uRand[i]=redoGauss(&rr); nrm+=uRand[i]*uRand[i]; }
    nrm=sqrt(nrm); if(nrm>0) for(int i=0;i<E;i++) uRand[i]/=nrm;
  }
  double *u3Vec=NULL; double *uOrtho=NULL; if(mode==3||mode==4){ u3Vec=dalloc(E); r3CalibU(W,u3Vec); } if(mode==4){ uOrtho=dalloc(E); }
  Rng rng={(uint32_t)seed};
  long scT=0,fdT=0,foT=0,scF=0,fdF=0,foF=0; // doc396 v2: trace/final split per condition
  long rScT=0,rFdT=0,rFoT=0,rScF=0,rFdF=0,rFoF=0;
  long sScT=0,sFdT=0,sFoT=0,sScF=0,sFdF=0,sFoF=0;
  long sdScT=0,sdFdT=0,sdFoT=0; // doc411 queuebuild: sham patch scored on true-donor trace positions (non-vacuous control)
  long rdScT=0,rdFdT=0,rdFoT=0,rdScF=0,rdFdF=0,rdFoF=0;
  int plainR=0,plainD=0,done=0,att=0; int ablExactR=0,ablExactD=0,ablShamR=0,ablShamD=0; int r3ExactR=0,r3ExactD=0,r3ShamR=0; int orthoExactR=0,orthoExactD=0,orthoShamR=0; double orthoMaxDot=0;
  char gR[512],gD[512],gP[512],gRec[512],gS[512],gRand[512],gAbl[512],gAblR[512],gAblS[512],gR3[512],gR3R[512],gR3S[512]; char gOrtho[512],gOrthoR[512];
  while(done<nPairs&&att<nPairs*30){
    att++;
    int Wd=(rng_next(&rng)<0.5?4:5);
    int kmax=Wd-3; if(kmax<1) continue;
    int k=1+(int)(rng_next(&rng)*(double)kmax);
    Item it0,it1,itS; abstMakePair(&rng,Wd,k,&it0,&it1,&itS);
    int a0=0,b0=0,a1=0,b1=0; if(sscanf(it0.prompt,"%d+%d=",&a0,&b0)!=2) continue; if(sscanf(it1.prompt,"%d+%d=",&a1,&b1)!=2) continue;
    if(carryChainLen(a0,b0)<3||carryChainLen(a1,b1)<3) continue;
    done++;
    abstGen(W,&it0,NULL,0,NULL,0,gR);
    abstGen(W,&it1,NULL,0,NULL,0,gD);
    if(strcmp(gR,it0.target)==0) plainR++;
    if(strcmp(gD,it1.target)==0) plainD++;
    abstGen(W,&it0,&it1,mode,uVec,lo,gP);
    abstGen(W,&it1,&it0,mode,uVec,lo,gRec);
    abstGen(W,&it0,&itS,mode,uVec,lo,gS);
    { int tl2=(int)strlen(it0.target); int tLo=3*k,tHi=3*Wd-1,fLo=3*Wd; // doc396 v2 trace [3k,3Wd-1) final [3Wd,tl)
      abstScoreR(it0.target,it1.target,gP,tLo,tHi,&scT,&fdT,&foT); abstScoreR(it0.target,it1.target,gP,fLo,tl2,&scF,&fdF,&foF);
      abstScoreR(it1.target,it0.target,gRec,tLo,tHi,&rScT,&rFdT,&rFoT); abstScoreR(it1.target,it0.target,gRec,fLo,tl2,&rScF,&rFdF,&rFoF);
      abstScoreR(it0.target,itS.target,gS,tLo,tHi,&sScT,&sFdT,&sFoT); abstScoreR(it0.target,itS.target,gS,fLo,tl2,&sScF,&sFdF,&sFoF); abstScoreR(it0.target,it1.target,gS,tLo,tHi,&sdScT,&sdFdT,&sdFoT);
      if(mode==1){ abstGen(W,&it0,&it1,1,uRand,lo,gRand); abstScoreR(it0.target,it1.target,gRand,tLo,tHi,&rdScT,&rdFdT,&rdFoT); abstScoreR(it0.target,it1.target,gRand,fLo,tl2,&rdScF,&rdFdF,&rdFoF); }
      if(mode==2){ abstGen(W,&it0,NULL,2,uVec,lo,gAbl); abstGen(W,&it1,NULL,2,uVec,lo,gAblR); abstGen(W,&it0,NULL,2,uRand,lo,gAblS); if(strcmp(gAbl,it0.target)==0) ablExactR++; if(strcmp(gAblR,it1.target)==0) ablExactD++; if(strcmp(gAblS,it0.target)==0) ablShamR++; }
      if(mode==3){ abstGenR3(W,&it0,u3Vec,r3slot,lo,gR3); abstGenR3(W,&it1,u3Vec,r3slot,lo,gR3R); abstGenR3(W,&it0,uRand,r3slot,lo,gR3S); if(strcmp(gR3,it0.target)==0) r3ExactR++; if(strcmp(gR3R,it1.target)==0) r3ExactD++; if(strcmp(gR3S,it0.target)==0) r3ShamR++; }
      if(mode==4){ q2OrthoVec(u3Vec,seed+1000003+done*7919,uOrtho); double dd2=0; for(int i=0;i<E;i++) dd2+=uOrtho[i]*u3Vec[i]; if(fabs(dd2)>orthoMaxDot) orthoMaxDot=fabs(dd2); abstGenR3(W,&it0,uOrtho,r3slot,lo,gOrtho); abstGenR3(W,&it1,uOrtho,r3slot,lo,gOrthoR); abstGenR3(W,&it0,uRand,r3slot,lo,gR3S); if(strcmp(gOrtho,it0.target)==0) orthoExactR++; if(strcmp(gOrthoR,it1.target)==0) orthoExactD++; if(strcmp(gR3S,it0.target)==0) orthoShamR++; }
    }
  }
  printf("{\"abstR3\":{\"mode\":\"%s\",\"slot\":%d,\"nPairs\":%d,\"r3ExactR\":%d,\"r3ExactD\":%d,\"r3ShamR\":%d,\"plainR\":%d,\"plainD\":%d}}\n",modeS,r3slot,done,r3ExactR,r3ExactD,r3ShamR,plainR,plainD);
  printf("{\"abstOrtho\":{\"mode\":\"%s\",\"slot\":%d,\"nPairs\":%d,\"orthoExactR\":%d,\"orthoExactD\":%d,\"orthoShamR\":%d,\"plainR\":%d,\"plainD\":%d,\"orthoMaxDot\":%.3g}}\n",modeS,r3slot,done,orthoExactR,orthoExactD,orthoShamR,plainR,plainD,orthoMaxDot);
  printf("{\"abstAbl\":{\"mode\":\"%s\",\"nPairs\":%d,\"ablExactR\":%d,\"ablExactD\":%d,\"ablShamR\":%d,\"plainR\":%d,\"plainD\":%d}}\n",modeS,done,ablExactR,ablExactD,ablShamR,plainR,plainD);
  printf(",\"abst\":{\"mode\":\"%s\",\"nPairs\":%d,\"attempts\":%d,\"scored\":%ld,\"flipDonor\":%ld,\"flipOther\":%ld,\"traceScored\":%ld,\"flipDonorTrace\":%ld,\"flipOtherTrace\":%ld,\"flipDonorFinal\":%ld,\"flipOtherFinal\":%ld,\"recipTraceScored\":%ld,\"recipFlipDonorTrace\":%ld,\"recipFlipDonorFinal\":%ld,\"shamTraceScored\":%ld,\"shamFlipDonorTrace\":%ld,\"shamFlipDonorFinal\":%ld,\"shamFlipOtherTrace\":%ld,\"shamOnDirTraceScored\":%ld,\"shamOnDirFlipDonorTrace\":%ld,\"shamOnDirFlipOtherTrace\":%ld,\"randFlipDonorTrace\":%ld,\"randFlipDonorFinal\":%ld,\"plainRecipExact\":%d,\"plainDonorExact\":%d,\"lo\":%d}",modeS,done,att,scT+scF,fdT+fdF,foT+foF,scT,fdT,foT,fdF,foF,rScT,rFdT,rFdF,sScT,sFdT,sFdF,sFoT,sdScT,sdFdT,sdFoT,rdFdT,rdFdF,plainR,plainD,lo);
  LOOPK=savedK; free(uVec); free(uRand); free(uOrtho);
}
static void cpFitRun(const double*W,int argc,char**argv){ // doc401 phase-A: mean-diff carry direction from block0 outputs on chain<=2 items ONLY (doc389c), frozen to text vector
  const char*path=getArg(argc,argv,"--cpfit","cpfit.txt");
  int nWant=atoi(getArg(argc,argv,"--cpn","300"));
  double *s0=(double*)calloc(E,sizeof(double)),*s1=(double*)calloc(E,sizeof(double)); long c0=0,c1=0,att=0;
  Rng rng={771001}; int acc=0;
  while(acc<nWant&&att<nWant*40){
    att++; int Wd=(acc%2?5:4); int hi=1; for(int k=0;k<Wd;k++) hi*=10;
    int a=(int)floor(rng_next(&rng)*hi), b=(int)floor(rng_next(&rng)*hi);
    if(carryChainLen(a,b)>2) continue;
    Item it; snprintf(it.prompt,sizeof(it.prompt),"%0*d+%0*d=",Wd,a,Wd,b); encBin("T5",a,b,Wd,it.target);
    int ids[512],lp[256],lt[256],S,pl,np; itemToIds(&it,ids,lp,lt,&S,&pl,&np);
    int *ct=(int*)malloc(sizeof(int)*(size_t)S); carryTargets(ids,S,lp,lt,np,ct);
    FwdCache fc; memset(&fc,0,sizeof(fc)); forwardAll(W,ids,S,&fc);
    for(int k=0;k<np;k++){ int p=lp[k]; if(ct[p]>=2){ int lab=ct[p]-2; double*dst=lab?s1:s0; const double*row=fc.lc[0].xOut+p*E; for(int i=0;i<E;i++) dst[i]+=row[i]; if(lab)c1++;else c0++; } }
    free(ct); freeFwd(&fc); acc++;
  }
  FILE*f=fopen(path,"w"); double u[64]; double nrm=0;
  for(int i=0;i<E;i++){ u[i]=(c1?s1[i]/(double)c1:0)-(c0?s0[i]/(double)c0:0); nrm+=u[i]*u[i]; }
  nrm=sqrt(nrm); if(nrm>0) for(int i=0;i<E;i++) u[i]/=nrm;
  if(f){ for(int i=0;i<E;i++) fprintf(f,"%.10g\n",u[i]); fclose(f); }
  printf("{\"cpfit\":{\"path\":\"%s\",\"accepted\":%d,\"attempts\":%ld,\"nCarry0\":%ld,\"nCarry1\":%ld,\"unit\":%d}}\n",path,acc,att,c0,c1,nrm>0?1:0);
  free(s0); free(s1);
}
static void patchProbeRun(const double*W,int argc,char**argv){
  const char*path=getArg(argc,argv,"--patchout","patchprobe.jsonl");
  double pscale=atof(getArg(argc,argv,"--patchscale","1"));
  int prand=atoi(getArg(argc,argv,"--patchrand","0"));
  const char*arm=getArg(argc,argv,"--arm","T5");
  int savedK=LOOPK; LOOPK=1; double savedA=LOOPA_CUR; LOOPA_CUR=1.0;
  FILE*f=fopen(path,"w"); if(!f){ printf("patchprobe open FAIL\n"); return; }
  int widths[2]={6,7};
  int slots[4]={10,13,16,19};
  const char*cellNames[6]={"W7n19","W7n16","W7n13","W6n16","SHAM10to19","X16to19"};
  int cellWd[6]={7,7,7,6,7,7};
  int cellT[6]={3,2,1,2,3,3};
  int cellS[6]={3,2,1,2,0,2};
  int cellColT[6]={6,5,4,5,6,6};
  int cellColS[6]={6,5,4,5,3,5};
  int cellColD[6]={6,5,4,5,3,5};
  static double rows[60][4][64];
  static double lgrow[60][4][13];
  static int cOutA[60][8];
  double uhat[64];
  for(int wi=0;wi<2;wi++){
    int Wd=widths[wi];
    Item *set=(Item*)malloc(sizeof(Item)*60); armSetBin(arm,Wd,60,2026,set);
    for(int iti=0;iti<60;iti++){
      for(int k=0;k<8;k++) cOutA[iti][k]=0;
      int ids[512],lp[256],lt[256],S,pl,np; itemToIds(&set[iti],ids,lp,lt,&S,&pl,&np);
      int a=0,b=0; if(sscanf(set[iti].prompt,"%d+%d=",&a,&b)!=2) continue;
      int c=0; for(int k=0;k<Wd;k++){ int p10=1; for(int t=0;t<k;t++)p10*=10; int sm=((a/p10)%10)+((b/p10)%10)+c; c=(sm>=10)?1:0; cOutA[iti][k]=c; }
      int eq=-1; for(int i=0;i<S;i++) if(ids[i]==12){eq=i;break;}
      FwdCache fc; memset(&fc,0,sizeof(fc)); forwardAll(W,ids,S,&fc);
      int cntNL=0;
      for(int sp=eq+1;sp<S;sp++){
        int ni; if(ids[sp]==0){ ni=cntNL; } else { ni=cntNL; cntNL++; }
        if(ids[sp]==0) continue;
        for(int s2=0;s2<4;s2++) if(ni==slots[s2]){ memcpy(rows[iti][s2],fc.xFinal+sp*E,sizeof(double)*E); memcpy(lgrow[iti][s2],fc.logits+sp*V,sizeof(double)*V); }
      }
      freeFwd(&fc);
    }
    free(set);
    for(int ci=0;ci<6;ci++){
      if(cellWd[ci]!=Wd) continue;
      int tS=cellT[ci], sS=cellS[ci], colT=cellColT[ci], colS=cellColS[ci], colD=cellColD[ci];
      double m0[64],m1[64]; int n0=0,n1=0;
      for(int d=0;d<E;d++){ m0[d]=0; m1[d]=0; }
      for(int iti=0;iti<60;iti++){ if(cOutA[iti][colS]==1){ n1++; for(int d=0;d<E;d++) m1[d]+=rows[iti][sS][d]; } else { n0++; for(int d=0;d<E;d++) m0[d]+=rows[iti][sS][d]; } }
      double nrm=0; for(int d=0;d<E;d++){ m0[d]/=(n0?n0:1); m1[d]/=(n1?n1:1); uhat[d]=m1[d]-m0[d]; nrm+=uhat[d]*uhat[d]; } nrm=sqrt(nrm); if(nrm<1e-12) continue;
      for(int d=0;d<E;d++) uhat[d]/=nrm;
      if(prand>0 && (ci==0||ci==5)){ uint32_t rs=(uint32_t)(prand*2654435761u+12345u); double rn=0; for(int d=0;d<E;d++){ rs=rs*1664525u+1013904223u; uhat[d]=((double)(rs>>8)/16777216.0)*2.0-1.0; rn+=uhat[d]*uhat[d]; } rn=sqrt(rn); if(rn>1e-12) for(int d=0;d<E;d++) uhat[d]/=rn; }
      for(int iti=0;iti<60;iti++){
        int donor=-1; for(int j=0;j<60;j++){ if(j!=iti && cOutA[j][colD]!=cOutA[iti][colT]){ donor=j; break; } }
        if(donor<0) continue;
        double projR=0,projD=0; for(int d=0;d<E;d++){ projR+=rows[iti][tS][d]*uhat[d]; projD+=rows[donor][sS][d]*uhat[d]; }
        double prow[64]; for(int d=0;d<E;d++) prow[d]=rows[iti][tS][d]+(projD-projR)*pscale*uhat[d];
        double xn[64],lg[13],rr[1]; rmsF(W,OFFV[1],prow,0,xn,0,rr,0); mvF(W,OFFV[2],E,V,xn,0,lg,0);
        int best=0; for(int t=1;t<V;t++) if(lg[t]>lg[best]) best=t;
        int rtok=2+cOutA[iti][colT], dtok=2+cOutA[donor][colD];
        int flip=(best==dtok)?1:0;
        double dlogit=lg[rtok]-lgrow[iti][tS][rtok];
        double dlogitD=lg[dtok]-lgrow[iti][tS][dtok];
        fprintf(f,"{\"patch\":1,\"Wd\":%d,\"cell\":\"%s\",\"iti\":%d,\"donor\":%d,\"flip\":%d,\"dlogit\":%.6f,\"dlogitD\":%.6f,\"rlab\":%d,\"dlab\":%d,\"scale\":%g,\"rand\":%d}\n",Wd,cellNames[ci],iti,donor,flip,dlogit,dlogitD,cOutA[iti][colT],cOutA[donor][colD],pscale,prand);
      }
    }
  }
  fclose(f);
  printf("{\"patchprobe\":\"%s\",\"done\":1}\n",path);
  LOOPK=savedK; LOOPA_CUR=savedA;
}
static void st1PatchRun(const double*W,int argc,char**argv){
  const char*path=getArg(argc,argv,"--patchout","patchprobe.jsonl");
  double pscale=atof(getArg(argc,argv,"--patchscale","1"));
  int prand=atoi(getArg(argc,argv,"--patchrand","0"));
  const char*arm=getArg(argc,argv,"--arm","T5");
  int savedK=LOOPK; LOOPK=1; double savedA=LOOPA_CUR; LOOPA_CUR=1.0;
  FILE*f=fopen(path,"w"); if(!f){ printf("st1patch open FAIL\n"); return; }
  int Wd=7;
  Item *set=(Item*)malloc(sizeof(Item)*60); armSetBin(arm,Wd,60,2026,set);
  static double row16[60][64];
  static double row19[60][64];
  static double base19[60][13];
  static int sp19A[60];
  static int cOutA[60][8];
  int idsAll[60][512];
  int sAll[60];
  for(int iti=0;iti<60;iti++){
    for(int k=0;k<8;k++) cOutA[iti][k]=0;
    int ids[512],lp[256],lt[256],S,pl,np; itemToIds(&set[iti],ids,lp,lt,&S,&pl,&np);
    memcpy(idsAll[iti],ids,sizeof(int)*(size_t)S); sAll[iti]=S;
    int a=0,b=0; if(sscanf(set[iti].prompt,"%d+%d=",&a,&b)!=2) continue;
    int c=0; for(int k=0;k<Wd;k++){ int p10=1; for(int t=0;t<k;t++)p10*=10; int sm=((a/p10)%10)+((b/p10)%10)+c; c=(sm>=10)?1:0; cOutA[iti][k]=c; }
    int eq=-1; for(int i=0;i<S;i++) if(ids[i]==12){eq=i;break;}
    FwdCache fc; memset(&fc,0,sizeof(fc)); forwardAll(W,ids,S,&fc);
    int cntNL=0; sp19A[iti]=-1;
    for(int sp=eq+1;sp<S;sp++){
      int ni; if(ids[sp]==0){ ni=cntNL; } else { ni=cntNL; cntNL++; }
      if(ids[sp]==0) continue;
      if(ni==16) memcpy(row16[iti],fc.lc[0].xOut+sp*E,sizeof(double)*E);
      if(ni==19){ memcpy(row19[iti],fc.lc[0].xOut+sp*E,sizeof(double)*E); memcpy(base19[iti],fc.logits+sp*V,sizeof(double)*V); sp19A[iti]=sp; }
    }
    freeFwd(&fc);
  }
  free(set);
  double uhat[64];
  { double m0[64],m1[64]; int n0=0,n1=0;
    for(int d=0;d<E;d++){ m0[d]=0; m1[d]=0; }
    for(int iti=0;iti<60;iti++){ if(cOutA[iti][5]==1){ n1++; for(int d=0;d<E;d++) m1[d]+=row16[iti][d]; } else { n0++; for(int d=0;d<E;d++) m0[d]+=row16[iti][d]; } }
    double nrm=0; for(int d=0;d<E;d++){ m0[d]/=(n0?n0:1); m1[d]/=(n1?n1:1); uhat[d]=m1[d]-m0[d]; nrm+=uhat[d]*uhat[d]; } nrm=sqrt(nrm); if(nrm<1e-12){ fclose(f); LOOPK=savedK; LOOPA_CUR=savedA; return; }
    for(int d=0;d<E;d++) uhat[d]/=nrm;
  }
  if(prand>0){ uint32_t rs=(uint32_t)(prand*2654435761u+999u); double rn=0; for(int d=0;d<E;d++){ rs=rs*1664525u+1013904223u; uhat[d]=((double)(rs>>8)/16777216.0)*2.0-1.0; rn+=uhat[d]*uhat[d]; } rn=sqrt(rn); if(rn>1e-12) for(int d=0;d<E;d++) uhat[d]/=rn; }
  for(int iti=0;iti<60;iti++){
    if(sp19A[iti]<0) continue;
    int donor=-1; for(int j=0;j<60;j++){ if(j!=iti && cOutA[j][5]!=cOutA[iti][6]){ donor=j; break; } }
    if(donor<0) continue;
    double projR=0,projD=0; for(int d=0;d<E;d++){ projR+=row19[iti][d]*uhat[d]; projD+=row16[donor][d]*uhat[d]; }
    PATCHST1_ON=1; PATCHST1_SP=sp19A[iti]; PATCHST1_DELTA=(projD-projR)*pscale; for(int d=0;d<E;d++) PATCHST1_U[d]=uhat[d];
    FwdCache fc; memset(&fc,0,sizeof(fc)); forwardAll(W,idsAll[iti],sAll[iti],&fc);
    PATCHST1_ON=0;
    const double*lg=fc.logits+sp19A[iti]*V;
    int best=0; for(int t=1;t<V;t++) if(lg[t]>lg[best]) best=t;
    int rtok=2+cOutA[iti][6], dtok=2+cOutA[donor][5];
    int flip=(best==dtok)?1:0;
    double dlogit=lg[rtok]-base19[iti][rtok];
    double dlogitD=lg[dtok]-base19[iti][dtok];
    fprintf(f,"{\"patch\":1,\"Wd\":7,\"cell\":\"ST1X16to19\",\"iti\":%d,\"donor\":%d,\"flip\":%d,\"dlogit\":%.6f,\"dlogitD\":%.6f,\"rlab\":%d,\"dlab\":%d,\"scale\":%g,\"rand\":%d}\n",iti,donor,flip,dlogit,dlogitD,cOutA[iti][6],cOutA[donor][5],pscale,prand);
    freeFwd(&fc);
  }
  fclose(f);
  printf("{\"st1patch\":\"%s\",\"done\":1}\n",path);
  LOOPK=savedK; LOOPA_CUR=savedA;
}
static void x1PatchRun(const double*W,int argc,char**argv){
  const char*path=getArg(argc,argv,"--patchout","patchprobe.jsonl");
  double pscale=atof(getArg(argc,argv,"--patchscale","1"));
  int prand=atoi(getArg(argc,argv,"--patchrand","0"));
  const char*arm=getArg(argc,argv,"--arm","T5");
  int savedK=LOOPK; LOOPK=1; double savedA=LOOPA_CUR; LOOPA_CUR=1.0;
  FILE*f=fopen(path,"w"); if(!f){ printf("x1patch open FAIL\n"); return; }
  int Wd=7;
  Item *set=(Item*)malloc(sizeof(Item)*60); armSetBin(arm,Wd,60,2026,set);
  static double row16[60][64];
  static double row19[60][64];
  static double base19[60][13];
  static int sp19A[60];
  static int cOutA[60][8];
  int idsAll[60][512];
  int sAll[60];
  for(int iti=0;iti<60;iti++){
    for(int k=0;k<8;k++) cOutA[iti][k]=0;
    int ids[512],lp[256],lt[256],S,pl,np; itemToIds(&set[iti],ids,lp,lt,&S,&pl,&np);
    memcpy(idsAll[iti],ids,sizeof(int)*(size_t)S); sAll[iti]=S;
    int a=0,b=0; if(sscanf(set[iti].prompt,"%d+%d=",&a,&b)!=2) continue;
    int c=0; for(int k=0;k<Wd;k++){ int p10=1; for(int t=0;t<k;t++)p10*=10; int sm=((a/p10)%10)+((b/p10)%10)+c; c=(sm>=10)?1:0; cOutA[iti][k]=c; }
    int eq=-1; for(int i=0;i<S;i++) if(ids[i]==12){eq=i;break;}
    FwdCache fc; memset(&fc,0,sizeof(fc)); forwardAll(W,ids,S,&fc);
    int cntNL=0; sp19A[iti]=-1;
    for(int sp=eq+1;sp<S;sp++){
      int ni; if(ids[sp]==0){ ni=cntNL; } else { ni=cntNL; cntNL++; }
      if(ids[sp]==0) continue;
      if(ni==16) memcpy(row16[iti],fc.lc[1].x1+sp*E,sizeof(double)*E);
      if(ni==19){ memcpy(row19[iti],fc.lc[1].x1+sp*E,sizeof(double)*E); memcpy(base19[iti],fc.logits+sp*V,sizeof(double)*V); sp19A[iti]=sp; }
    }
    freeFwd(&fc);
  }
  free(set);
  double uhat[64];
  { double m0[64],m1[64]; int n0=0,n1=0;
    for(int d=0;d<E;d++){ m0[d]=0; m1[d]=0; }
    for(int iti=0;iti<60;iti++){ if(cOutA[iti][5]==1){ n1++; for(int d=0;d<E;d++) m1[d]+=row16[iti][d]; } else { n0++; for(int d=0;d<E;d++) m0[d]+=row16[iti][d]; } }
    double nrm=0; for(int d=0;d<E;d++){ m0[d]/=(n0?n0:1); m1[d]/=(n1?n1:1); uhat[d]=m1[d]-m0[d]; nrm+=uhat[d]*uhat[d]; } nrm=sqrt(nrm); if(nrm<1e-12){ fclose(f); LOOPK=savedK; LOOPA_CUR=savedA; return; }
    for(int d=0;d<E;d++) uhat[d]/=nrm;
  }
  if(prand>0){ uint32_t rs=(uint32_t)(prand*2654435761u+999u); double rn=0; for(int d=0;d<E;d++){ rs=rs*1664525u+1013904223u; uhat[d]=((double)(rs>>8)/16777216.0)*2.0-1.0; rn+=uhat[d]*uhat[d]; } rn=sqrt(rn); if(rn>1e-12) for(int d=0;d<E;d++) uhat[d]/=rn; }
  for(int iti=0;iti<60;iti++){
    if(sp19A[iti]<0) continue;
    int donor=-1; for(int j=0;j<60;j++){ if(j!=iti && cOutA[j][5]!=cOutA[iti][6]){ donor=j; break; } }
    if(donor<0) continue;
    double projR=0,projD=0; for(int d=0;d<E;d++){ projR+=row19[iti][d]*uhat[d]; projD+=row16[donor][d]*uhat[d]; }
    PATCHX1_ON=1; PATCHX1_SP=sp19A[iti]; PATCHX1_DELTA=(projD-projR)*pscale; for(int d=0;d<E;d++) PATCHX1_U[d]=uhat[d];
    FwdCache fc; memset(&fc,0,sizeof(fc)); forwardAll(W,idsAll[iti],sAll[iti],&fc);
    PATCHX1_ON=0;
    const double*lg=fc.logits+sp19A[iti]*V;
    int best=0; for(int t=1;t<V;t++) if(lg[t]>lg[best]) best=t;
    int rtok=2+cOutA[iti][6], dtok=2+cOutA[donor][5];
    int flip=(best==dtok)?1:0;
    double dlogit=lg[rtok]-base19[iti][rtok];
    double dlogitD=lg[dtok]-base19[iti][dtok];
    fprintf(f,"{\"patch\":1,\"Wd\":7,\"cell\":\"X1X16to19\",\"iti\":%d,\"donor\":%d,\"flip\":%d,\"dlogit\":%.6f,\"dlogitD\":%.6f,\"rlab\":%d,\"dlab\":%d,\"scale\":%g,\"rand\":%d}\n",iti,donor,flip,dlogit,dlogitD,cOutA[iti][6],cOutA[donor][5],pscale,prand);
    freeFwd(&fc);
  }
  fclose(f);
  printf("{\"x1patch\":\"%s\",\"done\":1}\n",path);
  LOOPK=savedK; LOOPA_CUR=savedA;
}
static void ynPatchRun(const double*W,int argc,char**argv){
  const char*path=getArg(argc,argv,"--patchout","patchprobe.jsonl");
  double pscale=atof(getArg(argc,argv,"--patchscale","1"));
  int prand=atoi(getArg(argc,argv,"--patchrand","0"));
  const char*arm=getArg(argc,argv,"--arm","T5");
  int savedK=LOOPK; LOOPK=1; double savedA=LOOPA_CUR; LOOPA_CUR=1.0;
  FILE*f=fopen(path,"w"); if(!f){ printf("ynpatch open FAIL\n"); return; }
  int Wd=7;
  Item *set=(Item*)malloc(sizeof(Item)*60); armSetBin(arm,Wd,60,2026,set);
  static double row16[60][64];
  static double row19[60][64];
  static double base19[60][13];
  static int sp19A[60];
  static int cOutA[60][8];
  int idsAll[60][512];
  int sAll[60];
  for(int iti=0;iti<60;iti++){
    for(int k=0;k<8;k++) cOutA[iti][k]=0;
    int ids[512],lp[256],lt[256],S,pl,np; itemToIds(&set[iti],ids,lp,lt,&S,&pl,&np);
    memcpy(idsAll[iti],ids,sizeof(int)*(size_t)S); sAll[iti]=S;
    int a=0,b=0; if(sscanf(set[iti].prompt,"%d+%d=",&a,&b)!=2) continue;
    int c=0; for(int k=0;k<Wd;k++){ int p10=1; for(int t=0;t<k;t++)p10*=10; int sm=((a/p10)%10)+((b/p10)%10)+c; c=(sm>=10)?1:0; cOutA[iti][k]=c; }
    int eq=-1; for(int i=0;i<S;i++) if(ids[i]==12){eq=i;break;}
    FwdCache fc; memset(&fc,0,sizeof(fc)); forwardAll(W,ids,S,&fc);
    int cntNL=0; sp19A[iti]=-1;
    for(int sp=eq+1;sp<S;sp++){
      int ni; if(ids[sp]==0){ ni=cntNL; } else { ni=cntNL; cntNL++; }
      if(ids[sp]==0) continue;
      if(ni==16) memcpy(row16[iti],fc.lc[1].yn+sp*E,sizeof(double)*E);
      if(ni==19){ memcpy(row19[iti],fc.lc[1].yn+sp*E,sizeof(double)*E); memcpy(base19[iti],fc.logits+sp*V,sizeof(double)*V); sp19A[iti]=sp; }
    }
    freeFwd(&fc);
  }
  free(set);
  double uhat[64];
  { double m0[64],m1[64]; int n0=0,n1=0;
    for(int d=0;d<E;d++){ m0[d]=0; m1[d]=0; }
    for(int iti=0;iti<60;iti++){ if(cOutA[iti][5]==1){ n1++; for(int d=0;d<E;d++) m1[d]+=row16[iti][d]; } else { n0++; for(int d=0;d<E;d++) m0[d]+=row16[iti][d]; } }
    double nrm=0; for(int d=0;d<E;d++){ m0[d]/=(n0?n0:1); m1[d]/=(n1?n1:1); uhat[d]=m1[d]-m0[d]; nrm+=uhat[d]*uhat[d]; } nrm=sqrt(nrm); if(nrm<1e-12){ fclose(f); LOOPK=savedK; LOOPA_CUR=savedA; return; }
    for(int d=0;d<E;d++) uhat[d]/=nrm;
  }
  if(prand>0){ uint32_t rs=(uint32_t)(prand*2654435761u+999u); double rn=0; for(int d=0;d<E;d++){ rs=rs*1664525u+1013904223u; uhat[d]=((double)(rs>>8)/16777216.0)*2.0-1.0; rn+=uhat[d]*uhat[d]; } rn=sqrt(rn); if(rn>1e-12) for(int d=0;d<E;d++) uhat[d]/=rn; }
  for(int iti=0;iti<60;iti++){
    if(sp19A[iti]<0) continue;
    int donor=-1; for(int j=0;j<60;j++){ if(j!=iti && cOutA[j][5]!=cOutA[iti][6]){ donor=j; break; } }
    if(donor<0) continue;
    double projR=0,projD=0; for(int d=0;d<E;d++){ projR+=row19[iti][d]*uhat[d]; projD+=row16[donor][d]*uhat[d]; }
    PATCHYN_ON=1; PATCHYN_SP=sp19A[iti]; PATCHYN_DELTA=(projD-projR)*pscale; for(int d=0;d<E;d++) PATCHYN_U[d]=uhat[d];
    FwdCache fc; memset(&fc,0,sizeof(fc)); forwardAll(W,idsAll[iti],sAll[iti],&fc);
    PATCHYN_ON=0;
    const double*lg=fc.logits+sp19A[iti]*V;
    int best=0; for(int t=1;t<V;t++) if(lg[t]>lg[best]) best=t;
    int rtok=2+cOutA[iti][6], dtok=2+cOutA[donor][5];
    int flip=(best==dtok)?1:0;
    double dlogit=lg[rtok]-base19[iti][rtok];
    double dlogitD=lg[dtok]-base19[iti][dtok];
    fprintf(f,"{\"patch\":1,\"Wd\":7,\"cell\":\"YNX16to19\",\"iti\":%d,\"donor\":%d,\"flip\":%d,\"dlogit\":%.6f,\"dlogitD\":%.6f,\"rlab\":%d,\"dlab\":%d,\"scale\":%g,\"rand\":%d}\n",iti,donor,flip,dlogit,dlogitD,cOutA[iti][6],cOutA[donor][5],pscale,prand);
    freeFwd(&fc);
  }
  fclose(f);
  printf("{\"ynpatch\":\"%s\",\"done\":1}\n",path);
  LOOPK=savedK; LOOPA_CUR=savedA;
}
static void hidPatchRun(const double*W,int argc,char**argv){
  const char*path=getArg(argc,argv,"--patchout","patchprobe.jsonl");
  int pfull=atoi(getArg(argc,argv,"--patchfull","0"));
  double pscale=atof(getArg(argc,argv,"--patchscale","1"));
  int prand=atoi(getArg(argc,argv,"--patchrand","0"));
  const char*arm=getArg(argc,argv,"--arm","T5");
  int savedK=LOOPK; LOOPK=1; double savedA=LOOPA_CUR; LOOPA_CUR=1.0;
  FILE*f=fopen(path,"w"); if(!f){ printf("hidpatch open FAIL\n"); return; }
  int Wd=7;
  Item *set=(Item*)malloc(sizeof(Item)*60); armSetBin(arm,Wd,60,2026,set);
  static double row16[60][170];
  static double row19[60][170];
  static double base19[60][13];
  static int sp19A[60];
  static int cOutA[60][8];
  int idsAll[60][512];
  int sAll[60];
  for(int iti=0;iti<60;iti++){
    for(int k=0;k<8;k++) cOutA[iti][k]=0;
    int ids[512],lp[256],lt[256],S,pl,np; itemToIds(&set[iti],ids,lp,lt,&S,&pl,&np);
    memcpy(idsAll[iti],ids,sizeof(int)*(size_t)S); sAll[iti]=S;
    int a=0,b=0; if(sscanf(set[iti].prompt,"%d+%d=",&a,&b)!=2) continue;
    int c=0; for(int k=0;k<Wd;k++){ int p10=1; for(int t=0;t<k;t++)p10*=10; int sm=((a/p10)%10)+((b/p10)%10)+c; c=(sm>=10)?1:0; cOutA[iti][k]=c; }
    int eq=-1; for(int i=0;i<S;i++) if(ids[i]==12){eq=i;break;}
    FwdCache fc; memset(&fc,0,sizeof(fc)); forwardAll(W,ids,S,&fc);
    int cntNL=0; sp19A[iti]=-1;
    for(int sp=eq+1;sp<S;sp++){
      int ni; if(ids[sp]==0){ ni=cntNL; } else { ni=cntNL; cntNL++; }
      if(ids[sp]==0) continue;
      if(ni==16) memcpy(row16[iti],fc.lc[1].hid+sp*F,sizeof(double)*F);
      if(ni==19){ memcpy(row19[iti],fc.lc[1].hid+sp*F,sizeof(double)*F); memcpy(base19[iti],fc.logits+sp*V,sizeof(double)*V); sp19A[iti]=sp; }
    }
    freeFwd(&fc);
  }
  free(set);
  double uhat[170];
  { double m0[170],m1[170]; int n0=0,n1=0;
    for(int d=0;d<F;d++){ m0[d]=0; m1[d]=0; }
    for(int iti=0;iti<60;iti++){ if(cOutA[iti][5]==1){ n1++; for(int d=0;d<F;d++) m1[d]+=row16[iti][d]; } else { n0++; for(int d=0;d<F;d++) m0[d]+=row16[iti][d]; } }
    double nrm=0; for(int d=0;d<F;d++){ m0[d]/=(n0?n0:1); m1[d]/=(n1?n1:1); uhat[d]=m1[d]-m0[d]; nrm+=uhat[d]*uhat[d]; } nrm=sqrt(nrm); if(nrm<1e-12){ fclose(f); LOOPK=savedK; LOOPA_CUR=savedA; return; }
    for(int d=0;d<F;d++) uhat[d]/=nrm;
  }
  if(prand>0){ uint32_t rs=(uint32_t)(prand*2654435761u+999u); double rn=0; for(int d=0;d<F;d++){ rs=rs*1664525u+1013904223u; uhat[d]=((double)(rs>>8)/16777216.0)*2.0-1.0; rn+=uhat[d]*uhat[d]; } rn=sqrt(rn); if(rn>1e-12) for(int d=0;d<F;d++) uhat[d]/=rn; }
  for(int iti=0;iti<60;iti++){
    if(sp19A[iti]<0) continue;
    int donor=-1; for(int j=0;j<60;j++){ if(j!=iti && cOutA[j][5]!=cOutA[iti][6]){ donor=j; break; } }
    if(donor<0) continue;
    double projR=0,projD=0; for(int d=0;d<F;d++){ projR+=row19[iti][d]*uhat[d]; projD+=row16[donor][d]*uhat[d]; }
    PATCHHID_ON=1; PATCHHID_SP=sp19A[iti]; PATCHHID_DELTA=(projD-projR)*pscale; PATCHHID_FULL=pfull; if(pfull){ for(int d=0;d<F;d++) PATCHHID_ROW[d]=row16[donor][d]; } for(int d=0;d<F;d++) PATCHHID_U[d]=uhat[d];
    FwdCache fc; memset(&fc,0,sizeof(fc)); forwardAll(W,idsAll[iti],sAll[iti],&fc);
    PATCHHID_ON=0; PATCHHID_FULL=0;
    const double*lg=fc.logits+sp19A[iti]*V;
    int best=0; for(int t=1;t<V;t++) if(lg[t]>lg[best]) best=t;
    int rtok=2+cOutA[iti][6], dtok=2+cOutA[donor][5];
    int flip=(best==dtok)?1:0;
    double dlogit=lg[rtok]-base19[iti][rtok];
    double dlogitD=lg[dtok]-base19[iti][dtok];
    fprintf(f,"{\"patch\":1,\"Wd\":7,\"cell\":\"HIDX16to19\",\"iti\":%d,\"donor\":%d,\"flip\":%d,\"dlogit\":%.6f,\"dlogitD\":%.6f,\"rlab\":%d,\"dlab\":%d,\"scale\":%g,\"rand\":%d}\n",iti,donor,flip,dlogit,dlogitD,cOutA[iti][6],cOutA[donor][5],pscale,prand);
    freeFwd(&fc);
  }
  fclose(f);
  printf("{\"hidpatch\":\"%s\",\"done\":1}\n",path);
  LOOPK=savedK; LOOPA_CUR=savedA;
}
static void x1CrossRun(const double*W,int argc,char**argv){
  const char*path=getArg(argc,argv,"--patchout","patchprobe.jsonl");
  const char*arm=getArg(argc,argv,"--arm","T5");
  int savedK=LOOPK; LOOPK=1; double savedA=LOOPA_CUR; LOOPA_CUR=1.0;
  FILE*f=fopen(path,"w"); if(!f){ printf("x1cross open FAIL\n"); return; }
  int Wd=7;
  Item *set=(Item*)malloc(sizeof(Item)*60); armSetBin(arm,Wd,60,2026,set);
  static double row16[60][64];
  static double row19[60][64];
  static double xrow16[60][64];
  static double base19[60][13];
  static int sp19A[60];
  static int cOutA[60][8];
  int idsAll[60][512];
  int sAll[60];
  for(int iti=0;iti<60;iti++){
    for(int k=0;k<8;k++) cOutA[iti][k]=0;
    int ids[512],lp[256],lt[256],S,pl,np; itemToIds(&set[iti],ids,lp,lt,&S,&pl,&np);
    memcpy(idsAll[iti],ids,sizeof(int)*(size_t)S); sAll[iti]=S;
    int a=0,b=0; if(sscanf(set[iti].prompt,"%d+%d=",&a,&b)!=2) continue;
    int c=0; for(int k=0;k<Wd;k++){ int p10=1; for(int t=0;t<k;t++)p10*=10; int sm=((a/p10)%10)+((b/p10)%10)+c; c=(sm>=10)?1:0; cOutA[iti][k]=c; }
    int eq=-1; for(int i=0;i<S;i++) if(ids[i]==12){eq=i;break;}
    int sp16=-1,sp19=-1; int cntNL=0;
    for(int sp=eq+1;sp<S;sp++){
      int ni; if(ids[sp]==0){ ni=cntNL; } else { ni=cntNL; cntNL++; }
      if(ids[sp]==0) continue;
      if(ni==16) sp16=sp;
      if(ni==19) sp19=sp;
    }
    sp19A[iti]=sp19;
    if(sp16<0||sp19<0) continue;
    PATCHMLP_CAPSP=sp16; PATCHX1R_CAPSP=sp16;
    { FwdCache fc; memset(&fc,0,sizeof(fc)); forwardAll(W,ids,S,&fc); memcpy(row16[iti],PATCHMLP_CAP,sizeof(double)*E); memcpy(xrow16[iti],PATCHX1R_CAP,sizeof(double)*E); freeFwd(&fc); }
    PATCHMLP_CAPSP=sp19; PATCHX1R_CAPSP=sp19; PATCHATTN_CAPSP=sp19;
    { FwdCache fc; memset(&fc,0,sizeof(fc)); forwardAll(W,ids,S,&fc); memcpy(row19[iti],PATCHMLP_CAP,sizeof(double)*E); memcpy(base19[iti],fc.logits+sp19*V,sizeof(double)*V); freeFwd(&fc); }
    PATCHMLP_CAPSP=-1; PATCHX1R_CAPSP=-1; PATCHATTN_CAPSP=-1;
  }
  free(set);
  for(int iti=0;iti<60;iti++){
    if(sp19A[iti]<0) continue;
    int donor=-1; for(int j=0;j<60;j++){ if(j!=iti && cOutA[j][5]!=cOutA[iti][6]){ donor=j; break; } }
    if(donor<0) continue;
    PATCHMLP_ON=1; PATCHX1R_ON=1; PATCHMLP_SP=sp19A[iti]; PATCHX1R_SP=sp19A[iti]; for(int d=0;d<E;d++){ PATCHMLP_ROW[d]=row16[donor][d]; PATCHX1R_ROW[d]=xrow16[donor][d]; }
    FwdCache fc; memset(&fc,0,sizeof(fc)); forwardAll(W,idsAll[iti],sAll[iti],&fc);
    PATCHMLP_ON=0; PATCHX1R_ON=0;
    const double*lg=fc.logits+sp19A[iti]*V;
    int best=0; for(int t=1;t<V;t++) if(lg[t]>lg[best]) best=t;
    int rtok=2+cOutA[iti][6], dtok=2+cOutA[donor][5];
    int flip=(best==dtok)?1:0;
    int drank=1; for(int t=0;t<V;t++) if(lg[t]>lg[dtok]) drank++;
    double mWD=lg[best]-lg[dtok];
    double dlogit=lg[rtok]-base19[iti][rtok];
    double dlogitD=lg[dtok]-base19[iti][dtok];
    fprintf(f,"{\"patch\":1,\"Wd\":7,\"cell\":\"X1MLPX16to19\",\"iti\":%d,\"donor\":%d,\"flip\":%d,\"dlogit\":%.6f,\"dlogitD\":%.6f,\"rlab\":%d,\"dlab\":%d,\"scale\":1,\"rand\":0,\"win\":%d,\"drank\":%d,\"mWD\":%.6f}\n",iti,donor,flip,dlogit,dlogitD,cOutA[iti][6],cOutA[donor][5],best,drank,mWD);
    freeFwd(&fc);
  }
  fclose(f);
  printf("{\"x1cross\":\"%s\",\"done\":1}\n",path);
  LOOPK=savedK; LOOPA_CUR=savedA;
}
static void mlpPatchRun(const double*W,int argc,char**argv){
  const char*path=getArg(argc,argv,"--patchout","patchprobe.jsonl");
  double pbeta=atof(getArg(argc,argv,"--patchbeta","1.0"));
  double pmscale=atof(getArg(argc,argv,"--patchmlpscale","1.0"));
  int rowdump=hasArg(argc,argv,"--rowdump");
  int droptk=atoi(getArg(argc,argv,"--droptopk","0"));
  int dsign=atoi(getArg(argc,argv,"--dropsign","0"));
  int droprank=atoi(getArg(argc,argv,"--droprank","-1"));
  int droprank2=atoi(getArg(argc,argv,"--droprank2","-1"));
  int droprank3=atoi(getArg(argc,argv,"--droprank3","-1")); double dscale3=atof(getArg(argc,argv,"--dropscale3","1.0")); int hasrank3=hasArg(argc,argv,"--droprank3")||hasArg(argc,argv,"--dropscale3");
  int droprank4=atoi(getArg(argc,argv,"--droprank4","-1")); double dscale4=atof(getArg(argc,argv,"--dropscale4","1.0")); int hasrank4=hasArg(argc,argv,"--droprank4")||hasArg(argc,argv,"--dropscale4");
  double dscale=atof(getArg(argc,argv,"--dropscale","1.0")); double dscale2=atof(getArg(argc,argv,"--dropscale2","1.0")); int hasdscale=hasArg(argc,argv,"--dropscale")||hasArg(argc,argv,"--dropscale2");
  const char*arm=getArg(argc,argv,"--arm","T5");
  int savedK=LOOPK; LOOPK=1; double savedA=LOOPA_CUR; LOOPA_CUR=1.0;
  FILE*f=fopen(path,"w"); if(!f){ printf("mlppatch open FAIL\n"); return; }
  if(rowdump){ fprintf(f,"{\"headrows\":{"); for(int t=0;t<V;t++){ fprintf(f,"\"%d\":[",t); for(int i2=0;i2<E;i2++) fprintf(f,"%s%.8g",i2?",":"",W[OFFV[2]+t*E+i2]); fprintf(f,"]%s",t<V-1?",":""); } fprintf(f,"},\"gain\":["); for(int i2=0;i2<E;i2++) fprintf(f,"%s%.8g",i2?",":"",W[OFFV[1]+i2]); fprintf(f,"]"); fprintf(f,",\"emb\":{"); for(int t=0;t<V;t++){ fprintf(f,"\"%d\":[",t); for(int i2=0;i2<E;i2++) fprintf(f,"%s%.8g",i2?",":"",W[OFFV[0]+t*E+i2]); fprintf(f,"]%s",t<V-1?",":""); } fprintf(f,"},\"wdown1\":["); for(int o2=0;o2<E;o2++) for(int j2=0;j2<F;j2++) fprintf(f,"%s%.8g",(o2*F+j2)?",":"",W[OFFV[16]+o2*F+j2]); fprintf(f,"],\"wdown0\":["); for(int o2=0;o2<E;o2++) for(int j2=0;j2<F;j2++) fprintf(f,"%s%.8g",(o2*F+j2)?",":"",W[OFFV[9]+o2*F+j2]); fprintf(f,"],\"qkv0\":["); for(int o2=0;o2<12288;o2++) fprintf(f,"%s%.8g",o2?",":"",W[OFFV[4]+o2]); fprintf(f,"],\"out0\":["); for(int o2=0;o2<4096;o2++) fprintf(f,"%s%.8g",o2?",":"",W[OFFV[5]+o2]); fprintf(f,"],\"qkv1\":["); for(int o2=0;o2<12288;o2++) fprintf(f,"%s%.8g",o2?",":"",W[OFFV[11]+o2]); fprintf(f,"],\"out1\":["); for(int o2=0;o2<4096;o2++) fprintf(f,"%s%.8g",o2?",":"",W[OFFV[12]+o2]); fprintf(f,"],\"ln10\":["); for(int o2=0;o2<64;o2++) fprintf(f,"%s%.8g",o2?",":"",W[OFFV[3]+o2]); fprintf(f,"],\"ln20\":["); for(int o2=0;o2<64;o2++) fprintf(f,"%s%.8g",o2?",":"",W[OFFV[6]+o2]); fprintf(f,"],\"ln11\":["); for(int o2=0;o2<64;o2++) fprintf(f,"%s%.8g",o2?",":"",W[OFFV[10]+o2]); fprintf(f,"],\"ln21\":["); for(int o2=0;o2<64;o2++) fprintf(f,"%s%.8g",o2?",":"",W[OFFV[13]+o2]); fprintf(f,"],\"gate0\":["); for(int o2=0;o2<10880;o2++) fprintf(f,"%s%.8g",o2?",":"",W[OFFV[7]+o2]); fprintf(f,"],\"up0w\":["); for(int o2=0;o2<10880;o2++) fprintf(f,"%s%.8g",o2?",":"",W[OFFV[8]+o2]); fprintf(f,"],\"gate1\":["); for(int o2=0;o2<10880;o2++) fprintf(f,"%s%.8g",o2?",":"",W[OFFV[14]+o2]); fprintf(f,"],\"up1w\":["); for(int o2=0;o2<10880;o2++) fprintf(f,"%s%.8g",o2?",":"",W[OFFV[15]+o2]); fprintf(f,"]}\n"); }
  int Wd=7;
  Item *set=(Item*)malloc(sizeof(Item)*60); armSetBin(arm,Wd,60,2026,set);
  static double row16[60][64];
  static double row19[60][64];
  static double xrow19[60][64];
  static double attnrow19[60][64];
  static double b0row19[60][64];
  static double parow19[60][64];
  static double hid0row19[60][170];
  static double yn0row19[60][64];
  static double g0row19[60][170]; static double u0row19[60][170];
  static double hidrow16[60][170];
  static double base19[60][13];
  static int sp19A[60];
  static int cOutA[60][8];
  int idsAll[60][512];
  int sAll[60];
  for(int iti=0;iti<60;iti++){
    for(int k=0;k<8;k++) cOutA[iti][k]=0;
    int ids[512],lp[256],lt[256],S,pl,np; itemToIds(&set[iti],ids,lp,lt,&S,&pl,&np);
    memcpy(idsAll[iti],ids,sizeof(int)*(size_t)S); sAll[iti]=S;
    int a=0,b=0; if(sscanf(set[iti].prompt,"%d+%d=",&a,&b)!=2) continue;
    int c=0; for(int k=0;k<Wd;k++){ int p10=1; for(int t=0;t<k;t++)p10*=10; int sm=((a/p10)%10)+((b/p10)%10)+c; c=(sm>=10)?1:0; cOutA[iti][k]=c; }
    int eq=-1; for(int i=0;i<S;i++) if(ids[i]==12){eq=i;break;}
    int sp16=-1,sp19=-1; int cntNL=0;
    for(int sp=eq+1;sp<S;sp++){
      int ni; if(ids[sp]==0){ ni=cntNL; } else { ni=cntNL; cntNL++; }
      if(ids[sp]==0) continue;
      if(ni==16) sp16=sp;
      if(ni==19) sp19=sp;
    }
    sp19A[iti]=sp19;
    if(sp16<0||sp19<0) continue;
    PATCHMLP_CAPSP=sp16; PATCHHID_CAPSP=sp16;
    { FwdCache fc; memset(&fc,0,sizeof(fc)); forwardAll(W,ids,S,&fc); memcpy(row16[iti],PATCHMLP_CAP,sizeof(double)*E); memcpy(hidrow16[iti],PATCHHID_CAP,sizeof(double)*F); freeFwd(&fc); }
    PATCHMLP_CAPSP=sp19; PATCHX1R_CAPSP=sp19; PATCHATTN_CAPSP=sp19; PATCHB0_CAPSP=sp19; PATCHPA0_CAPSP=sp19; PATCHHID0_CAPSP=sp19; PATCHYN0_CAPSP=sp19; PATCHG0_CAPSP=sp19; PATCHU0_CAPSP=sp19;
    { FwdCache fc; memset(&fc,0,sizeof(fc)); forwardAll(W,ids,S,&fc); memcpy(row19[iti],PATCHMLP_CAP,sizeof(double)*E); memcpy(xrow19[iti],PATCHX1R_CAP,sizeof(double)*E); memcpy(attnrow19[iti],PATCHATTN_CAP,sizeof(double)*E); memcpy(b0row19[iti],PATCHB0_CAP,sizeof(double)*E); memcpy(parow19[iti],PATCHPA0_CAP,sizeof(double)*E); memcpy(hid0row19[iti],PATCHHID0_CAP,sizeof(double)*F); memcpy(yn0row19[iti],PATCHYN0_CAP,sizeof(double)*E); memcpy(g0row19[iti],PATCHG0_CAP,sizeof(double)*F); memcpy(u0row19[iti],PATCHU0_CAP,sizeof(double)*F); memcpy(base19[iti],fc.logits+sp19*V,sizeof(double)*V); freeFwd(&fc); }
    PATCHMLP_CAPSP=-1; PATCHX1R_CAPSP=-1; PATCHATTN_CAPSP=-1; PATCHB0_CAPSP=-1; PATCHPA0_CAPSP=-1; PATCHHID0_CAPSP=-1; PATCHYN0_CAPSP=-1; PATCHG0_CAPSP=-1; PATCHU0_CAPSP=-1; PATCHHID_CAPSP=-1;
  }
  free(set);
  for(int iti=0;iti<60;iti++){
    if(sp19A[iti]<0) continue;
    int donor=-1; for(int j=0;j<60;j++){ if(j!=iti && cOutA[j][5]!=cOutA[iti][6]){ donor=j; break; } }
    if(donor<0) continue;
    PATCHMLP_ON=1; PATCHBETA=pbeta; PATCHMLP_SCALE=pmscale; PATCHMLP_SP=sp19A[iti]; for(int d=0;d<E;d++) PATCHMLP_ROW[d]=row16[donor][d];
    int top1n=-1; int dropids[170]; int ndrop=0;
    if(droptk>0){ double dirv[64]; double ssx=0; for(int d=0;d<E;d++){ double xv=xrow19[iti][d]+row16[donor][d]; ssx+=xv*xv; } double rX=1.0/sqrt(ssx/E+1e-6); int dtok2=2+cOutA[donor][5];
      for(int o=0;o<E;o++) dirv[o]=(W[OFFV[2]+4*E+o]-W[OFFV[2]+dtok2*E+o])*W[OFFV[1]+o]*rX;
      double cval[170]; int perm[170]; for(int j=0;j<F;j++){ double u=0; for(int o=0;o<E;o++) u+=dirv[o]*W[OFFV[16]+o*F+j]; cval[j]=hidrow16[donor][j]*u; if(dsign<0&&hidrow16[donor][j]>=0)cval[j]=-1e18; if(dsign>0&&hidrow16[donor][j]<=0)cval[j]=-1e18; perm[j]=j; }
      for(int a=0;a<F;a++) for(int b=a+1;b<F;b++) if(cval[perm[b]]>cval[perm[a]]){ int tmp=perm[a]; perm[a]=perm[b]; perm[b]=tmp; }
      top1n=perm[0];
      int ranks2[170]; int nr2=0; if(droprank>=0) ranks2[nr2++]=droprank; if(droprank2>=0&&(droprank<0||droprank2!=droprank)) ranks2[nr2++]=droprank2; if(droprank3>=0&&droprank3!=droprank&&droprank3!=droprank2) ranks2[nr2++]=droprank3; if(droprank4>=0&&droprank4!=droprank&&droprank4!=droprank2&&droprank4!=droprank3) ranks2[nr2++]=droprank4; if(nr2==0){ for(int kk=0;kk<droptk&&kk<F;kk++) ranks2[nr2++]=kk; } for(int ri=0;ri<nr2;ri++){ int kk=ranks2[ri]; if(kk<0||kk>=F) continue; int j=perm[kk]; dropids[ndrop++]=j; double sc=(kk==droprank4&&droprank4>=0)?dscale4:((kk==droprank3&&droprank3>=0)?dscale3:((kk==droprank2&&droprank2>=0)?dscale2:((kk==droprank)?dscale:1.0))); for(int d=0;d<E;d++) PATCHMLP_ROW[d]-=sc*hidrow16[donor][j]*W[OFFV[16]+d*F+j]; } }
    FwdCache fc; memset(&fc,0,sizeof(fc)); forwardAll(W,idsAll[iti],sAll[iti],&fc);
    PATCHMLP_ON=0; PATCHBETA=1.0; PATCHMLP_SCALE=1.0;
    const double*lg=fc.logits+sp19A[iti]*V;
    int best=0; for(int t=1;t<V;t++) if(lg[t]>lg[best]) best=t;
    int rtok=2+cOutA[iti][6], dtok=2+cOutA[donor][5];
    int flip=(best==dtok)?1:0;
    int drank=1; for(int t=0;t<V;t++) if(lg[t]>lg[dtok]) drank++;
    double mWD=lg[best]-lg[dtok];
    double dlogit=lg[rtok]-base19[iti][rtok];
    double dlogitD=lg[dtok]-base19[iti][dtok];
    fprintf(f,"{\"patch\":1,\"Wd\":7,\"cell\":\"MLPX16to19\",\"iti\":%d,\"donor\":%d,\"flip\":%d,\"dlogit\":%.6f,\"dlogitD\":%.6f,\"rlab\":%d,\"dlab\":%d,\"scale\":1,\"rand\":0,\"beta\":%g,\win\:%d,\drank\:%d,\mWD\:%.6f,\"alpha\":%g,\"dropk\":%d,\"top1\":%d,\"dsign\":%d",iti,donor,flip,dlogit,dlogitD,cOutA[iti][6],cOutA[donor][5],pbeta,best,drank,mWD,pmscale,droptk,top1n,dsign);
    if(droptk>0||droprank>=0||droprank2>=0||droprank3>=0||droprank4>=0){ if(droprank>=0) fprintf(f,",\"droprank\":%d",droprank); if(droprank2>=0) fprintf(f,",\"droprank2\":%d",droprank2); if(hasdscale) fprintf(f,",\"dscale\":%g,\"dscale2\":%g",dscale,dscale2); if(hasrank3) fprintf(f,",\"droprank3\":%d,\"dscale3\":%g",droprank3,dscale3); if(hasrank4) fprintf(f,",\"droprank4\":%d,\"dscale4\":%g",droprank4,dscale4); fprintf(f,",\"dropped\":[%d",dropids[0]); for(int kk=1;kk<ndrop;kk++) fprintf(f,",%d",dropids[kk]); fprintf(f,"]"); } fprintf(f,"}\n");
    if(rowdump){ fprintf(f,"{\"rowdump\":1,\"iti\":%d,\"xn2\":[",iti); for(int i2=0;i2<E;i2++) fprintf(f,"%s%.8g",i2?",":"",fc.xFinal[sp19A[iti]*E+i2]); fprintf(f,"],\"x1r\":["); for(int i2=0;i2<E;i2++) fprintf(f,"%s%.8g",i2?",":"",xrow19[iti][i2]); fprintf(f,"],\"mD\":["); for(int i2=0;i2<E;i2++) fprintf(f,"%s%.8g",i2?",":"",PATCHMLP_ROW[i2]); fprintf(f,"],\"mR\":["); for(int i2=0;i2<E;i2++) fprintf(f,"%s%.8g",i2?",":"",row19[iti][i2]); fprintf(f,"],\"attn1\":["); for(int i2=0;i2<E;i2++) fprintf(f,"%s%.8g",i2?",":"",attnrow19[iti][i2]); fprintf(f,"],\"b0out\":["); for(int i2=0;i2<E;i2++) fprintf(f,"%s%.8g",i2?",":"",b0row19[iti][i2]); fprintf(f,"],\"pa0\":["); for(int i2=0;i2<E;i2++) fprintf(f,"%s%.8g",i2?",":"",parow19[iti][i2]); fprintf(f,"],\"hid0\":["); for(int i2=0;i2<F;i2++) fprintf(f,"%s%.8g",i2?",":"",hid0row19[iti][i2]); fprintf(f,"],\"yn0\":["); for(int i2=0;i2<E;i2++) fprintf(f,"%s%.8g",i2?",":"",yn0row19[iti][i2]); fprintf(f,"],\"gate0\":["); for(int i2=0;i2<F;i2++) fprintf(f,"%s%.8g",i2?",":"",g0row19[iti][i2]); fprintf(f,"],\"up0\":["); for(int i2=0;i2<F;i2++) fprintf(f,"%s%.8g",i2?",":"",u0row19[iti][i2]); fprintf(f,"],\"hidD\":["); for(int i2=0;i2<F;i2++) fprintf(f,"%s%.8g",i2?",":"",hidrow16[iti][i2]); fprintf(f,"]}\n"); }
    freeFwd(&fc);
  }
  fclose(f);
  printf("{\"mlppatch\":\"%s\",\"done\":1}\n",path);
  LOOPK=savedK; LOOPA_CUR=savedA;
}
static void cpActDumpFA(const double*W,int argc,char**argv){
  const char*path=getArg(argc,argv,"--actdump","actdump.json");
  const char*arm=getArg(argc,argv,"--arm","T5");
  int savedK=LOOPK; LOOPK=1; double savedA=LOOPA_CUR; LOOPA_CUR=1.0;
  FILE*f=fopen(path,"w"); if(!f){ printf("actdumpFA open FAIL\n"); return; }
  fprintf(f,"{\"meta\":{\"arm\":\"%s\",\"loopK\":1,\"cpOn\":%d,\"cpMode\":%d,\"cpAblate\":%d,\"cpMaskGe3\":%d,\"fa\":1},\"rows\":[",arm,CP_ON,CP_MODE,CP_ABLATE,CP_MASK_GE3);
  int first=1;
  for(int Wd=4;Wd<=7;Wd++){
    Item *set=(Item*)malloc(sizeof(Item)*60); armSetBin(arm,Wd,60,2026,set);
    for(int iti=0;iti<60;iti++){
      int ids[512],lp[256],lt[256],S,pl,np; itemToIds(&set[iti],ids,lp,lt,&S,&pl,&np);
      int a=0,b=0; if(sscanf(set[iti].prompt,"%d+%d=",&a,&b)!=2) continue;
      int cOut[16]; { int c=0; for(int k=0;k<Wd;k++){ int p10=1; for(int t=0;t<k;t++)p10*=10; int sm=((a/p10)%10)+((b/p10)%10)+c; c=(sm>=10)?1:0; cOut[k]=c; } }
      int eq=-1; for(int i=0;i<S;i++) if(ids[i]==12){eq=i;break;}
      FwdCache fc; memset(&fc,0,sizeof(fc)); forwardAll(W,ids,S,&fc);
      { int cntNL=0;
      for(int sp=eq+1;sp<S;sp++){
        int ni; if(ids[sp]==0){ ni=cntNL; } else { ni=cntNL; cntNL++; }
        int kk,slotIdx,lab;
        if(ni<3*Wd){ kk=ni/3; slotIdx=ni%3; lab=cOut[kk]; }
        else { kk=Wd; slotIdx=(ni==3*Wd)?3:4; lab=cOut[Wd-1]; }
        if(ni>3*Wd+1) continue;
        const double* srow[4]; srow[0]=fc.lc[0].xIn+sp*E; srow[1]=fc.lc[0].xOut+sp*E; srow[2]=fc.lc[1].xOut+sp*E; srow[3]=fc.xFinal+sp*E;
        for(int st=0;st<=3;st++){
          const double*row=srow[st];
          fprintf(f,"%s[%d,%d,%d,%d,%d,%d,[",first?"":",",Wd,iti,st+4*slotIdx,kk,sp,lab); first=0;
          for(int i=0;i<E;i++) fprintf(f,"%s%.5f",i?",":"",row[i]); fprintf(f,"]]");
        }
      } }
      freeFwd(&fc);
    }
    free(set);
  }
  fprintf(f,"]}\n"); fclose(f);
  printf("{\"actdumpFA\":\"%s\",\"done\":1}\n",path);
  LOOPK=savedK; LOOPA_CUR=savedA;
}
static void cpActDump(const double*W,int argc,char**argv){ if(hasArg(argc,argv,"--locdump")) LOCDUMP=1; // doc424 locbuild // doc401: block0 outputs at trace-digit positions per pass (teacher-forced, patch-aware chaining) for R2 signatures
  const char*path=getArg(argc,argv,"--actdump","actdump.json");
  const char*arm=getArg(argc,argv,"--arm","T5");
  int K=LOOPK; if(K>4)K=4; if(K<1)K=1;
  FILE*f=fopen(path,"w"); if(!f){ printf("actdump open FAIL\n"); return; }
  fprintf(f,"{\"meta\":{\"arm\":\"%s\",\"loopK\":%d,\"cpOn\":%d,\"cpMode\":%d,\"cpAblate\":%d,\"cpMaskGe3\":%d},\"rows\":[",arm,K,CP_ON,CP_MODE,CP_ABLATE,CP_MASK_GE3);
  int first=1;
  for(int Wd=4;Wd<=(LOCDUMP?7:5);Wd++){
    Item *set=(Item*)malloc(sizeof(Item)*60); armSetBin(arm,Wd,60,2026,set);
    for(int iti=0;iti<60;iti++){
      int ids[512],lp[256],lt[256],S,pl,np; itemToIds(&set[iti],ids,lp,lt,&S,&pl,&np);
      int a=0,b=0; if(sscanf(set[iti].prompt,"%d+%d=",&a,&b)!=2) continue;
      int cOut[16]; { int c=0; for(int k=0;k<Wd;k++){ int p10=1; for(int t=0;t<k;t++)p10*=10; int sm=((a/p10)%10)+((b/p10)%10)+c; c=(sm>=10)?1:0; cOut[k]=c; } }
      int eq=-1; for(int i=0;i<S;i++) if(ids[i]==12){eq=i;break;}
      double *tca,*tsa; trigBuildG(ids,S,&tca,&tsa);
      double *x0=embedG(W,ids,S);
      PassCache pcs[4]; memset(pcs,0,sizeof(pcs)); double *xins[4]; double *xin=x0; xins[0]=x0;
      for(int p=0;p<K;p++){ forwardPassG(W,xin,&pcs[p],tca,tsa,S);
        for(int k=0;k<Wd;k++){ int sp=eq+1+3*k; if(sp<0||sp>=S) continue; const double* srow[4]; srow[0]=x0+sp*E; srow[1]=pcs[p].lc[0].xOut+sp*E; srow[2]=pcs[p].lc[1].xOut+sp*E; srow[3]=pcs[p].xout+sp*E; int st0=LOCDUMP?0:1, st1=LOCDUMP?3:1; for(int st=st0;st<=st1;st++){ if(st==0&&p>0) continue; const double*row=srow[st]; int pEnc=LOCDUMP?p*10+st:p;
          fprintf(f,"%s[%d,%d,%d,%d,%d,%d,[",first?"":",",Wd,iti,pEnc,k,sp,cOut[k]); first=0;
          for(int i=0;i<E;i++) fprintf(f,"%s%.5f",i?",":"",row[i]); fprintf(f,"]]"); } }
        if(p<K-1){ double*nx=dalloc((size_t)S*E); for(int i=0;i<S*E;i++) nx[i]=pcs[p].xout[i]+x0[i]; if(CP_ON||CP_ABLATE) cpBoundApply(nx,pcs[p].xout,pcs[0].xout,S,p); xins[p+1]=nx; xin=nx; } }
      for(int p=0;p<K;p++){ freePassG(&pcs[p]); free(xins[p]); }
      free(tca); free(tsa); // x0 already freed via xins[0] in loop above (doc401 fix: was double-free)
    }
    free(set);
  }
  fprintf(f,"]}\n"); fclose(f);
  printf("{\"actdump\":\"%s\",\"done\":1}\n",path);
}
static void colBitsRun(const double*W,int argc,char**argv){ // doc607 hybrid7: TF per-column bits + argmax accuracy via forwardAll
  const char*path=getArg(argc,argv,"--colbits","colbits.jsonl");
  int savedK=LOOPK; LOOPK=1; LOOPA_CUR=1.0;
  FILE*f=fopen(path,"w"); if(!f){printf("colbits open FAIL\n");return;}
  for(int Wd=4;Wd<=14;Wd++){ // doc611 hybrid8: extended 10->14 for PLCR rebound falsifier (eval-only mode)
    Item*set=(Item*)malloc(sizeof(Item)*60); armSetBin("T5",Wd,60,2026,set);
    double bitsSum[16]={0}; long bitsN[16]={0},tfOk[16]={0},colExact[16]={0},colItems[16]={0};
    for(int iti=0;iti<60;iti++){
      int ids[512],lp[256],lt[256],S,pl,np; itemToIds(&set[iti],ids,lp,lt,&S,&pl,&np);
      int eq=-1; for(int i2=0;i2<S;i2++) if(ids[i2]==12){eq=i2;break;}
      FwdCache fc; memset(&fc,0,sizeof(fc)); forwardAll(W,ids,S,&fc);
      int colAll[16]; for(int c2=0;c2<16;c2++) colAll[c2]=1;
      int col=0;
      for(int t2=eq+1;t2<S;t2++){
        int tok=ids[t2];
        if(tok==0){ col++; continue; }
        if(col>=Wd) continue;
        int row=(t2-1)*V; double mx=fc.logits[row]; for(int v2=1;v2<V;v2++) if(fc.logits[row+v2]>mx) mx=fc.logits[row+v2];
        double sm=0; for(int v2=0;v2<V;v2++) sm+=exp(fc.logits[row+v2]-mx);
        double bits=-(fc.logits[row+tok]-mx-log(sm))/0.6931471805599453;
        int best=0; double bv=fc.logits[row]; for(int v2=1;v2<V;v2++) if(fc.logits[row+v2]>bv){bv=fc.logits[row+v2];best=v2;}
        bitsSum[col]+=bits; bitsN[col]++; if(best==tok) tfOk[col]++; else colAll[col]=0;
      }
      for(int c2=0;c2<Wd;c2++){ colItems[c2]++; if(colAll[c2]) colExact[c2]++; }
      freeFwd(&fc);
    }
    fprintf(f,"{\"Wd\":%d,\"cols\":[",Wd);
    for(int c=0;c<Wd;c++) fprintf(f,"%s{\"col\":%d,\"bits\":%.4f,\"tfOk\":%ld,\"n\":%ld,\"colExact\":%ld,\"colItems\":%ld}",c?",":"",c,bitsN[c]?bitsSum[c]/bitsN[c]:0.0,tfOk[c],bitsN[c],colExact[c],colItems[c]);
    fprintf(f,"]}\n");
    free(set);
  }
  fclose(f); LOOPK=savedK; printf("{\"colbits\":\"%s\",\"done\":1}\n",path);
}
static void frColBitsRun(const double*W,int argc,char**argv){
  const char*path=getArg(argc,argv,"--frcolbits","frcolbits.jsonl");
  int savedK=LOOPK; LOOPK=1; LOOPA_CUR=1.0;
  FILE*f=fopen(path,"w"); if(!f){printf("frcolbits open FAIL\n");return;}
  for(int Wd=4;Wd<=14;Wd++){
    Item*set=(Item*)malloc(sizeof(Item)*60); armSetBin("T5",Wd,60,2026,set);
    long exactFull=0;
    double frBitsSum[16]={0},genBitsSum[16]={0}; long bitsN[16]={0},frColExactA[16]={0};
    for(int iti=0;iti<60;iti++){
      int ids[512]; int S=0;
      for(int i2=0;set[iti].prompt[i2];i2++) ids[S++]=tok_of_char(set[iti].prompt[i2]);
      int tl=(int)strlen(set[iti].target);
      int goldIds[512]; for(int i2=0;i2<tl;i2++) goldIds[i2]=tok_of_char(set[iti].target[i2]);
      int colAll[16]; for(int c2=0;c2<16;c2++) colAll[c2]=1;
      char gen[512]; int ng=0;
      for(int s2=0;s2<tl;s2++){
        FwdCache fc; memset(&fc,0,sizeof(fc)); forwardAll(W,ids,S,&fc);
        int row=(S-1)*V; double mx=fc.logits[row]; for(int v2=1;v2<V;v2++) if(fc.logits[row+v2]>mx) mx=fc.logits[row+v2];
        double sm=0; for(int v2=0;v2<V;v2++) sm+=exp(fc.logits[row+v2]-mx);
        double lse=mx+log(sm);
        int best=0; double bv=fc.logits[row]; for(int v2=1;v2<V;v2++) if(fc.logits[row+v2]>bv){bv=fc.logits[row+v2];best=v2;}
        int gtok=goldIds[s2];
        double frBits=-(fc.logits[row+gtok]-lse)/0.6931471805599453;
        double genBits=-(fc.logits[row+best]-lse)/0.6931471805599453;
        freeFwd(&fc);
        char gc=VOCAB_STR[best]; gen[ng++]=gc; ids[S++]=best;
        if(set[iti].target[s2]=='\n') continue;
        int col=0; for(int u2=0;u2<s2;u2++) if(set[iti].target[u2]=='\n') col++;
        if(col>=Wd||col>=16) continue;
        frBitsSum[col]+=frBits; genBitsSum[col]+=genBits; bitsN[col]++;
        if(gc!=set[iti].target[s2]) colAll[col]=0;
      }
      gen[ng]=0;
      if(strcmp(gen,set[iti].target)==0) exactFull++;
      for(int c2=0;c2<Wd;c2++) if(colAll[c2]) frColExactA[c2]++;
    }
    fprintf(f,"{\"Wd\":%d,\"exactFull\":%ld,\"cols\":[",Wd,exactFull);
    for(int c=0;c<Wd;c++) fprintf(f,"%s{\"col\":%d,\"frBits\":%.4f,\"genBits\":%.4f,\"frColExact\":%ld,\"n\":%ld}",c?",":"",c,bitsN[c]?frBitsSum[c]/bitsN[c]:0.0,bitsN[c]?genBitsSum[c]/bitsN[c]:0.0,frColExactA[c],bitsN[c]);
    fprintf(f,"]}\n");
    free(set);
  }
  fclose(f); LOOPK=savedK; printf("{\"frcolbits\":\"%s\",\"done\":1}\n",path);
}
static void rProbeRun(const double*W,int argc,char**argv){
  const char*path=getArg(argc,argv,"--rprobe","rprobe.jsonl");
  int savedK=LOOPK; LOOPK=1; LOOPA_CUR=1.0;
  FILE*f=fopen(path,"w"); if(!f){printf("rprobe open FAIL\n");return;}
  for(int Wd=7;Wd<=9;Wd++){
    Item*set=(Item*)malloc(sizeof(Item)*60); armSetBin("T5",Wd,60,2026,set);
    long okP[4]={0,0,0,0};
    for(int iti=0;iti<60;iti++){
      int a=0,b=0; if(sscanf(set[iti].prompt,"%d+%d=",&a,&b)!=2) continue;
      int dA=(a/1000)%10, dB=(b/1000)%10;
      int pert[4][2]; pert[0][0]=a; pert[0][1]=b;
      pert[1][0]=b; pert[1][1]=a;
      pert[2][0]=a+(dA==9?-9000:1000); pert[2][1]=b;
      pert[3][0]=a; pert[3][1]=b+(dB==9?-9000:1000);
      int tl=(int)strlen(set[iti].target);
      for(int p=0;p<4;p++){
        char pr[64]; snprintf(pr,sizeof(pr),"%0*d+%0*d=",Wd,pert[p][0],Wd,pert[p][1]);
        int ids[512]; int S=0;
        for(int i2=0;pr[i2];i2++) ids[S++]=tok_of_char(pr[i2]);
        int eq=S-1;
        for(int i2=0;i2<tl;i2++) ids[S++]=tok_of_char(set[iti].target[i2]);
        FwdCache fc; memset(&fc,0,sizeof(fc)); forwardAll(W,ids,S,&fc);
        int allok=1;
        for(int c2=0;c2<3;c2++){
          int row=(eq+c2)*V; int best=0; double bv=fc.logits[row];
          for(int v2=1;v2<V;v2++) if(fc.logits[row+v2]>bv){bv=fc.logits[row+v2];best=v2;}
          if(best!=tok_of_char(set[iti].target[c2])) allok=0;
        }
        freeFwd(&fc);
        if(allok) okP[p]++;
      }
    }
    fprintf(f,"{\"Wd\":%d,\"base\":%ld,\"swap\":%ld,\"pertA\":%ld,\"pertB\":%ld,\"R\":%.4f}\n",Wd,okP[0],okP[1],okP[2],okP[3],(okP[1]+okP[2]+okP[3])/180.0);
    free(set);
  }
  fclose(f); LOOPK=savedK; printf("{\"rprobe\":\"%s\",\"done\":1}\n",path);
}
static void curDumpFreeRun(const double*W,int argc,char**argv){ // doc606 PC4: free-running greedy cursor per generated step
  const char*path=getArg(argc,argv,"--curdumpfree","curdumpfree.jsonl");
  int savedK=LOOPK; LOOPK=1; LOOPA_CUR=1.0;
  FILE*f=fopen(path,"w"); if(!f){ printf("curdumpfree open FAIL\n"); return; }
  for(int Wd=4;Wd<=8;Wd++){
    Item*set=(Item*)malloc(sizeof(Item)*60); armSetBin("T5",Wd,60,2026,set);
    for(int iti=0;iti<60;iti++){
      int ids[512]; int S=0;
      for(int i2=0;set[iti].prompt[i2];i2++) ids[S++]=tok_of_char(set[iti].prompt[i2]);
      int eq=-1; for(int i2=0;i2<S;i2++) if(ids[i2]==12){eq=i2;break;}
      int tl=(int)strlen(set[iti].target);
      double curFR[512]; int nFR=0;
      char gen[512]; int ng=0;
      { FwdCache fc; memset(&fc,0,sizeof(fc)); forwardAll(W,ids,S,&fc); const double*cu=fc.lc[0].cursor; for(int t2=0;t2<S;t2++) curFR[nFR++]=cu?cu[t2]:-999.0; freeFwd(&fc); }
      int firstErr=-1;
      for(int s2=0;s2<tl;s2++){
        FwdCache fc; memset(&fc,0,sizeof(fc)); forwardAll(W,ids,S,&fc);
        int row=(S-1)*V, best=0; double bv=fc.logits[row];
        for(int t2=1;t2<V;t2++) if(fc.logits[row+t2]>bv){ bv=fc.logits[row+t2]; best=t2; }
        const double*cu=fc.lc[0].cursor; double cnew=cu?cu[S-1]:-999.0;
        freeFwd(&fc);
        char gc=VOCAB_STR[best]; gen[ng++]=gc;
        if(firstErr<0 && gc!=set[iti].target[s2]) firstErr=s2;
        ids[S++]=best; curFR[nFR++]=cnew;
      }
      gen[ng]=0;
      int exact = strcmp(gen,set[iti].target)==0;
      fprintf(f,"{\"Wd\":%d,\"iti\":%d,\"eq\":%d,\"hyb\":%d,\"plen\":%d,\"exact\":%d,\"firstErr\":%d,\"gen\":\"",Wd,iti,eq,HYBRID?1:0,eq+1,exact,firstErr);
      for(int i2=0;gen[i2];i2++){ if(gen[i2]=='\n') fprintf(f,"\\n"); else if(gen[i2]=='"') fprintf(f,"\\\""); else fputc(gen[i2],f); }
      fprintf(f,"\",\"target\":\"");
      for(int i2=0;set[iti].target[i2];i2++){ if(set[iti].target[i2]=='\n') fprintf(f,"\\n"); else if(set[iti].target[i2]=='"') fprintf(f,"\\\""); else fputc(set[iti].target[i2],f); }
      fprintf(f,"\",\"curFR\":[");
      for(int t2=0;t2<nFR;t2++) fprintf(f,"%s%.4f",t2?",":"",curFR[t2]);
      fprintf(f,"]}\n");
    }
    free(set);
  }
  fclose(f); LOOPK=savedK; printf("{\"curdumpfree\":\"%s\",\"done\":1}\n",path);
}
static void curDumpRun(const double*W,int argc,char**argv){ // doc606 hybrid6: teacher-forced cursor[t] per block, W4..W8 n=60 seed2026 arm T5
  const char*path=getArg(argc,argv,"--curdump","curdump.jsonl");
  int savedK=LOOPK; LOOPK=1; LOOPA_CUR=1.0;
  FILE*f=fopen(path,"w"); if(!f){ printf("curdump open FAIL\n"); return; }
  for(int Wd=4;Wd<=8;Wd++){
    Item*set=(Item*)malloc(sizeof(Item)*60); armSetBin("T5",Wd,60,2026,set);
    for(int iti=0;iti<60;iti++){
      int ids[512],lp[256],lt[256],S,pl,np; itemToIds(&set[iti],ids,lp,lt,&S,&pl,&np);
      int eq=-1; for(int i=0;i<S;i++) if(ids[i]==12){eq=i;break;}
      FwdCache fc; memset(&fc,0,sizeof(fc)); forwardAll(W,ids,S,&fc); // doc606: forwardAll is hybrid-aware; blocksForwardG (forwardPassG) has NO hybrid branch
      double top1m=0,sinkm=0; int ntr=0; { const double*am=fc.lc[0].attn; if(am){ for(int t2=eq;t2<eq+4*Wd-1&&t2<S;t2++){ double mx=0,sk=0; for(int jj=0;jj<=t2;jj++){ double a=am[(0*S+t2)*S+jj]; if(a>mx)mx=a; if(jj<=2)sk+=a; } top1m+=mx; sinkm+=sk; ntr++; } } } if(ntr){top1m/=ntr;sinkm/=ntr;} // doc607 head0 attn stats over trace positions
      fprintf(f,"{\"Wd\":%d,\"iti\":%d,\"S\":%d,\"eq\":%d,\"hyb\":%d,\"top1\":%.4f,\"sink\":%.4f,\"cur0\":[",Wd,iti,S,eq,HYBRID?1:0,top1m,sinkm);
      for(int b=0;b<2;b++){ if(b) fprintf(f,"],\"cur1\":["); const double*cu=fc.lc[b].cursor; for(int t=0;t<S;t++) fprintf(f,"%s%.4f",t?",":"",cu?cu[t]:-999.0); }
      fprintf(f,"]}\n");
      freeFwd(&fc);
    }
    free(set);
  }
  fclose(f); LOOPK=savedK; printf("{\"curdump\":\"%s\",\"done\":1}\n",path);
}
static int eval_main(int argc,char**argv){
  const char*binPath = argc>1?argv[1]:"";
  LOOPK=atoi(getArg(argc,argv,"--loop","1")); { double pcx=atof(getArg(argc,argv,"--poseff-clamp","-1")); if(pcx>0) POSEFF_CLAMP=pcx; { double pfx=atof(getArg(argc,argv,"--poseff-floor","0")); if(pfx>0) POSEFF_FLOOR=pfx; } double atx=atof(getArg(argc,argv,"--attntemp","1")); if(atx>0) ATTNTEMP=atx; double bbx=atof(getArg(argc,argv,"--blk1bias","0")); if(bbx!=0) BLK1BIAS=bbx; if(hasArg(argc,argv,"--teachtape")) TEACH=1; if(hasArg(argc,argv,"--hybrid")) HYBRID=1; if(hasArg(argc,argv,"--zerocursor")) ZEROCURSOR=1; if(hasArg(argc,argv,"--pcfake")){ PCFAKE=1; PCFAKESLOPE=atof(getArg(argc,argv,"--pcfakeslope","0.415")); PCFAKEINT=atof(getArg(argc,argv,"--pcfakeint","0")); } { AUXCURSOR=atof(getArg(argc,argv,"--auxcursor","0")); if(AUXCURSOR>0&&!HYBRID){ fprintf(stderr,"FATAL auxcursor needs hybrid\n"); exit(1); } if(PCFAKE&&AUXCURSOR>0){ fprintf(stderr,"FATAL pcfake+aux unsupported (eval-only)\n"); exit(1); } } if(hasArg(argc,argv,"--reladdr")) RELADDR=1; if(hasArg(argc,argv,"--reladdrk")) RELADDRK=1; if(hasArg(argc,argv,"--reladdrgs")) RELADDRGS=1; if(hasArg(argc,argv,"--randsig")) RPSIG=1; if(hasArg(argc,argv,"--stochk")) STOCHK=1; EMITLP=hasArg(argc,argv,"--emit-target-logprob")?1:0; if(EMITLP) LP_TF_ONLY=1; } // doc424 iter2 eval-path parse (eval_main)
  LOOPA_CUR=1.0; POSCOUP = !strcmp(getArg(argc,argv,"--pos","stag"),"coup"); POSABACUS=hasArg(argc,argv,"--posabacus")?1:0; EXACTSYM=hasArg(argc,argv,"--exactsym")?1:0; { const char*pp=getArg(argc,argv,"--patch",""); if(pp[0]){ if(sscanf(pp,"%d:%d:%d",&PATCH_LAYER,&PATCH_HEAD,&PATCH_TOK)!=3){ printf("bad --patch L:H:T\n"); exit(1); } PATCH_ON=1; } }
  int posIsId = !strcmp(getArg(argc,argv,"--pos","stag"),"id"); // doc233: eval honors --pos id (ALPHA 0 => eff=p); stag/coup unchanged (ALPHA 1)
  for(int j=0;j<16;j++) ALPHA[j]=posIsId?0.0:1.0;
  const char*arm=getArg(argc,argv,"--arm","T1");
  if(strcmp(arm,"T5")==0) EVALANS=1; // doc241 B6/T5
  OPW=atoi(getArg(argc,argv,"--opwidth","2"));
  QKNORM=hasArg(argc,argv,"--qk")?1:0; // doc382 loop5: eval honors --qk (train-only parse before; qk bins evaluated as arch-mismatch garbage) if(OPW<1||OPW>5){ printf("bad --opwidth\n"); return 1; } // doc312
  { const char*cpf=getArg(argc,argv,"--carrypatch",""); if(cpf[0]&&cpLoadU(cpf)){ printf("carrypatch load FAIL %s\n",cpf); return 1; } const char*cpr=getArg(argc,argv,"--carrypatchrand",""); if(cpr[0]&&cpRandU(atoi(cpr))){ printf("carrypatchrand FAIL\n"); return 1; } const char*cpm=getArg(argc,argv,"--cppatchmask",""); if(cpm[0]){ if(strcmp(cpm,"ge3")){ printf("bad --cppatchmask\n"); return 1; } CP_MASK_GE3=1; } CP_ABLATE=hasArg(argc,argv,"--cpablate")?1:0; if(CP_ABLATE&&!CP_ON){ printf("cpablate needs carrypatch vector\n"); return 1; } } // doc401
  { const char*cl=getArg(argc,argv,"--clamp",""); if(cl[0]){ int cb=-1,cu=-1; if(sscanf(cl,"%d:%d",&cb,&cu)!=2||cb<0||cb>1||cu<0||cu>=170){ printf("bad --clamp B:U\n"); return 1; } CLAMPB=cb; CLAMPU=cu; } } // doc294
  double *W=dalloc(NPARAM);
  if(loadWarm(binPath,W)!=0){ printf("eval load FAIL %s\n",binPath); return 1; }
  if(hasArg(argc,argv,"--zeropair1")) ZEROPAIR1=1; // doc611 hybrid8 eval-only (train main never parses this; flag stays 0 in training)
  if(hasArg(argc,argv,"--colbits")){ colBitsRun(W,argc,argv); free(W); return 0; }
  if(hasArg(argc,argv,"--frcolbits")){ frColBitsRun(W,argc,argv); free(W); return 0; }
  if(hasArg(argc,argv,"--rprobe")){ rProbeRun(W,argc,argv); free(W); return 0; } // doc607 hybrid7
  if(hasArg(argc,argv,"--curdumpfree")){ curDumpFreeRun(W,argc,argv); free(W); return 0; } // doc606 PC4
  if(hasArg(argc,argv,"--curdump")){ curDumpRun(W,argc,argv); free(W); return 0; } // doc606 hybrid6
  if(hasArg(argc,argv,"--cpfit")){ cpFitRun(W,argc,argv); free(W); return 0; } // doc401
  if(hasArg(argc,argv,"--actdump")){ if(HYBRID){ cpActDumpFA(W,argc,argv); } else { cpActDump(W,argc,argv); } free(W); return 0; }
  if(hasArg(argc,argv,"--patchprobe")){ patchProbeRun(W,argc,argv); free(W); return 0; }
  if(hasArg(argc,argv,"--st1patch")){ st1PatchRun(W,argc,argv); free(W); return 0; }
  if(hasArg(argc,argv,"--x1patch")){ x1PatchRun(W,argc,argv); free(W); return 0; }
  if(hasArg(argc,argv,"--ynpatch")){ ynPatchRun(W,argc,argv); free(W); return 0; }
  if(hasArg(argc,argv,"--hidpatch")){ hidPatchRun(W,argc,argv); free(W); return 0; }
  if(hasArg(argc,argv,"--x1cross")){ x1CrossRun(W,argc,argv); free(W); return 0; }
  if(hasArg(argc,argv,"--mlppatch")){ mlpPatchRun(W,argc,argv); free(W); return 0; } // doc401
  printf("{"); if(EMITLP){ LP_SUM=0; LP_CNT=0; } double pwPrevSum=0; long pwPrevCnt=0;
  { Item *set0=malloc(sizeof(Item)*30); armSetBin(arm,4,30,4242,set0);
    int c0=exactEval(W,set0,30); printf("\"own44\":%d",c0); free(set0); }
  for(int Wd=4;Wd<=(hasArg(argc,argv,"--wideexact")?14:10);Wd++){
    Item *set=malloc(sizeof(Item)*60); armSetBin(arm,Wd,60,2026,set);
    int c=exactEval(W,set,60); if(EMITLP) tfBitsAccum(W,set,60);
    printf(",\"W%d\":%d", Wd, c); if(EMITLP && LP_CNT>pwPrevCnt){ printf(",\"bitsW%d\":%g,\"ntokW%d\":%ld", Wd, (LP_SUM-pwPrevSum)/(double)(LP_CNT-pwPrevCnt), Wd, LP_CNT-pwPrevCnt); pwPrevSum=LP_SUM; pwPrevCnt=LP_CNT; }
    free(set);
  }
  { int bigN=atoi(getArg(argc,argv,"--bign","0")); if(bigN>0){ Item *bset=malloc(sizeof(Item)*(size_t)bigN); armSetBin(arm,4,bigN,777001,bset); int bc=exactEval(W,bset,bigN); printf(",\"big%d\":%d",bigN,bc); free(bset); } } // doc294 bign (seed-disjoint 777001)
  if(hasArg(argc,argv,"--evalcarry")){
    printf(",\"carryBuckets\":{");
    for(int Wd=4;Wd<=7;Wd++){
      Item *set=malloc(sizeof(Item)*60); armSetBin(arm,Wd,60,2026,set);
      int corrB[4]={0,0,0,0}, totB[4]={0,0,0,0};
      for(int i=0;i<60;i++){ int a=0,b=0; if(sscanf(set[i].prompt,"%d+%d=",&a,&b)!=2) continue; int L=carryChainLen(a,b); if(L>3)L=3; totB[L]++; corrB[L]+=exactEval(W,&set[i],1); }
      printf("%s\"W%d\":{\"0\":[%d,%d],\"1\":[%d,%d],\"2\":[%d,%d],\"3+\":[%d,%d]}",Wd==4?"":",",Wd,corrB[0],totB[0],corrB[1],totB[1],corrB[2],totB[2],corrB[3],totB[3]);
      free(set);
    }
    printf("}");
  }
  if(EMITLP && LP_CNT>0) printf(",\"emitLogprob\":{\"meanBitsPerTok\":%g,\"ntok\":%ld}", LP_SUM/(double)LP_CNT, LP_CNT);
  if(hasArg(argc,argv,"--evalborrow")){ // doc396: borrow-chain buckets (S arms), mirror --evalcarry
    printf(",\"borrowBuckets\":{");
    for(int Wd=4;Wd<=5;Wd++){
      Item *set=malloc(sizeof(Item)*60); armSetBin(arm,Wd,60,2026,set);
      int corrB[4]={0,0,0,0}, totB[4]={0,0,0,0};
      for(int i=0;i<60;i++){ int a=0,b=0; if(sscanf(set[i].prompt,"%d+%d=",&a,&b)!=2) continue; int L=borrowChainLen(a,b); if(L>3)L=3; totB[L]++; corrB[L]+=exactEval(W,&set[i],1); }
      printf("%s\"W%d\":{\"0\":[%d,%d],\"1\":[%d,%d],\"2\":[%d,%d],\"3+\":[%d,%d]}",Wd==4?"":",",Wd,corrB[0],totB[0],corrB[1],totB[1],corrB[2],totB[2],corrB[3],totB[3]);
      free(set);
    }
    printf("}");
  }
  if(hasArg(argc,argv,"--abstpatch")){ abstRun(W,argc,argv); }
  if(hasArg(argc,argv,"--tfemit")){ tfEmitRun(W); } // doc392 abst discriminator eval
  if(hasArg(argc,argv,"--attndump")){ attnRun(W,argc,argv); } // doc411 queuebuild
  if(hasArg(argc,argv,"--evaltern")){
    Item *tset=malloc(sizeof(Item)*60); armSetTern(arm,60,2026,tset);
    int tc=exactEval(W,tset,60); free(tset);
    Item *qset=malloc(sizeof(Item)*60);
    { Rng rq={2026}; for(int i=0;i<60;i++){ int q[4]; for(int k=0;k<4;k++) q[k]=(int)floor(rng_next(&rq)*1000); int p1=q[0]+q[1],p2=p1+q[2],p3=p2+q[3]; char s1[160],s2[160],s3[160]; encChainSeg(arm,q[0],q[1],s1); encChainSeg(arm,p1,q[2],s2); encChainSeg(arm,p2,q[3],s3); snprintf(qset[i].prompt,sizeof(qset[i].prompt),"%03d+%03d+%03d+%03d=",q[0],q[1],q[2],q[3]); snprintf(qset[i].target,sizeof(qset[i].target),"%s\n%s\n%s",s1,s2,s3); } }
    int qc=exactEval(W,qset,60); free(qset);
    printf(",\"tern60\":%d,\"quat60\":%d",tc,qc);
  }
  printf("}\n");
  if(hasArg(argc,argv,"--rawans")){ rawAnsRun(W); } if(hasArg(argc,argv,"--triples")){ const char*to2=getArg(argc,argv,"--triples-out",""); tripleRun(W,to2); } if(hasArg(argc,argv,"--attnq")){ const char*aq=getArg(argc,argv,"--attnq-out",""); attnQRun(W,aq); }
  free(W);
  return 0;
}
static double AUDACC[4][2][170]; static long AUDPOS=0; // doc252 audit mode
static void auditAccumSet(const double*W,Item*set,int n){
  memset(AUDACC,0,sizeof(AUDACC)); AUDPOS=0;
  int K=LOOPK; if(K>4)K=4; if(K<1)K=1;
  for(int it=0;it<n;it++){
    int ids[512],lp[256],lt[256],S,pl,np; itemToIds(&set[it],ids,lp,lt,&S,&pl,&np); AUDPOS+=S;
    double *tca,*tsa; trigBuildG(ids,S,&tca,&tsa);
    double *x0=embedG(W,ids,S); double *xin=x0; double *prev=NULL;
    for(int p=0;p<K;p++){
      PassCache pc; memset(&pc,0,sizeof(pc)); forwardPassG(W,xin,&pc,tca,tsa,S);
      for(int l=0;l<2;l++) for(int pp=0;pp<S;pp++) for(int o=0;o<F;o++) AUDACC[p][l][o]+=fabs(pc.lc[l].hid[pp*F+o]);
      double *nx=NULL;
      if(p<K-1){ nx=dalloc((size_t)S*E); for(int i=0;i<S*E;i++) nx[i]=pc.xout[i]+x0[i]; }
      freePassG(&pc);
      if(prev){ free(prev); prev=NULL; } // doc271 audit-K4 double-free fix: post-loop free(prev) would re-free final pass buffer
      if(nx){ prev=nx; xin=nx; }
    }
    if(prev) free(prev);
    free(x0); free(tca); free(tsa);
  }
}
static double ITEMACC[2][4][60][170]; // doc253 audit-v2 per-item signed hid position-mean (CKA input)
static void auditDumpItems(const double*W,Item*set,int n){
  memset(ITEMACC,0,sizeof(ITEMACC));
  if(n>60) n=60;
  int K=LOOPK; if(K>4)K=4; if(K<1)K=1;
  for(int it=0;it<n;it++){
    int ids[512],lp[256],lt[256],S,pl,np; itemToIds(&set[it],ids,lp,lt,&S,&pl,&np);
    double *tca,*tsa; trigBuildG(ids,S,&tca,&tsa);
    double *x0=embedG(W,ids,S); double *xin=x0; double *prev=NULL;
    for(int p=0;p<K;p++){
      PassCache pc; memset(&pc,0,sizeof(pc)); forwardPassG(W,xin,&pc,tca,tsa,S);
      for(int l=0;l<2;l++) for(int pp=0;pp<S;pp++) for(int o=0;o<F;o++) ITEMACC[l][p][it][o]+=pc.lc[l].hid[pp*F+o]/(double)S;
      double *nx=NULL;
      if(p<K-1){ nx=dalloc((size_t)S*E); for(int i=0;i<S*E;i++) nx[i]=pc.xout[i]+x0[i]; }
      freePassG(&pc);
      if(prev){ free(prev); prev=NULL; } // doc271 audit-K4 double-free fix: post-loop free(prev) would re-free final pass buffer
      if(nx){ prev=nx; xin=nx; }
    }
    if(prev) free(prev);
    free(x0); free(tca); free(tsa);
  }
}
static int audit_main(int argc,char**argv){
  const char*binPath = argc>1?argv[1]:"";
  LOOPK=atoi(getArg(argc,argv,"--loop","1")); if(LOOPK>4)LOOPK=4; if(LOOPK<1)LOOPK=1;
  LOOPA_CUR=1.0; POSCOUP = !strcmp(getArg(argc,argv,"--pos","stag"),"coup"); POSABACUS=hasArg(argc,argv,"--posabacus")?1:0; EXACTSYM=hasArg(argc,argv,"--exactsym")?1:0; { const char*pp=getArg(argc,argv,"--patch",""); if(pp[0]){ if(sscanf(pp,"%d:%d:%d",&PATCH_LAYER,&PATCH_HEAD,&PATCH_TOK)!=3){ printf("bad --patch L:H:T\n"); exit(1); } PATCH_ON=1; } }
  int posIsId = !strcmp(getArg(argc,argv,"--pos","stag"),"id");
  for(int j=0;j<16;j++) ALPHA[j]=posIsId?0.0:1.0;
  const char*arm=getArg(argc,argv,"--arm","T1");
  double *W=dalloc(NPARAM);
  if(loadWarm(binPath,W)!=0){ printf("audit load FAIL %s\n",binPath); return 1; }
  if(hasArg(argc,argv,"--dump-items")){ // doc253 audit-v2: per-item matrices for bin60arm only
    Item*set=malloc(sizeof(Item)*60); armSetBin(arm,4,60,2026,set);
    auditDumpItems(W,set,60);
    int KK=LOOPK; if(KK>4)KK=4; if(KK<1)KK=1;
    printf("{\"dump\":\"items\",\"arm\":\"%s\",\"loopK\":%d,\"bin60arm\":[",arm,KK);
    for(int l=0;l<2;l++){
      if(l) printf(",");
      printf("{\"block\":%d,\"passes\":[",l);
      for(int p=0;p<KK;p++){
        if(p) printf(",");
        printf("[");
        for(int it=0;it<60;it++){ if(it) printf(","); printf("["); for(int o=0;o<F;o++) printf("%s%.5f",o?",":"",ITEMACC[l][p][it][o]); printf("]"); }
        printf("]");
      }
      printf("]}");
    }
    printf("]}\n");
    free(set); free(W); return 0;
  }
  int K=LOOPK;
  const char*setNames[3]; Item*sets[3]; int nSets=0;
  sets[nSets]=malloc(sizeof(Item)*60); armSetBin(arm,4,60,2026,sets[nSets]); setNames[nSets++]="bin60arm";
  sets[nSets]=malloc(sizeof(Item)*60); armSetTern(arm,60,2026,sets[nSets]); setNames[nSets++]="tern60arm";
  if(strncmp(arm,"M",1)!=0){ sets[nSets]=malloc(sizeof(Item)*60); armSetBin("M2",4,60,2026,sets[nSets]); setNames[nSets++]="mul60M2"; }
  printf("{\"arm\":\"%s\",\"loopK\":%d",arm,K);
  for(int si=0;si<nSets;si++){
    auditAccumSet(W,sets[si],60);
    double den=AUDPOS>0?(double)AUDPOS:1.0;
    printf(",\"%s\":[",setNames[si]);
    for(int l=0;l<2;l++){
      if(l) printf(",");
      printf("{\"block\":%d,\"passes\":[",l);
      for(int p=0;p<K;p++){
        if(p) printf(",");
        printf("[");
        for(int o=0;o<F;o++) printf("%s%.5f",o?",":"",AUDACC[p][l][o]/den);
        printf("]");
      }
      printf("]}");
    }
    printf("]");
    free(sets[si]);
  }
  printf("}\n");
  free(W);
  return 0;
}
static int ablate_main(int argc,char**argv){ // doc255 causal unit ablation: zero down-column per unit, fresh60 delta map
  const char*binPath = argc>1?argv[1]:"";
  LOOPK=atoi(getArg(argc,argv,"--loop","1")); if(LOOPK>4)LOOPK=4; if(LOOPK<1)LOOPK=1;
  LOOPA_CUR=1.0; POSCOUP = !strcmp(getArg(argc,argv,"--pos","stag"),"coup"); POSABACUS=hasArg(argc,argv,"--posabacus")?1:0; EXACTSYM=hasArg(argc,argv,"--exactsym")?1:0; { const char*pp=getArg(argc,argv,"--patch",""); if(pp[0]){ if(sscanf(pp,"%d:%d:%d",&PATCH_LAYER,&PATCH_HEAD,&PATCH_TOK)!=3){ printf("bad --patch L:H:T\n"); exit(1); } PATCH_ON=1; } }
  int posIsId = !strcmp(getArg(argc,argv,"--pos","stag"),"id");
  for(int j=0;j<16;j++) ALPHA[j]=posIsId?0.0:1.0;
  const char*arm=getArg(argc,argv,"--arm","T1");
  if(strcmp(arm,"T5")==0) EVALANS=1;
  double *W=dalloc(NPARAM);
  if(loadWarm(binPath,W)!=0){ printf("ablate load FAIL %s\n",binPath); return 1; }
  Item *set=malloc(sizeof(Item)*60); armSetBin(arm,4,60,2026,set);
  int base=exactEval(W,set,60);
  printf("{\"baseline\":%d,\"ablated\":[",base);
  double saved[64];
  for(int l=0;l<2;l++){
    int doff=OFFV[3+l*7+6];
    if(l) printf(",");
    printf("{\"block\":%d,\"fresh\":[",l);
    for(int o=0;o<F;o++){
      for(int e=0;e<E;e++){ saved[e]=W[doff+e*F+o]; W[doff+e*F+o]=0.0; }
      int sc=exactEval(W,set,60);
      for(int e=0;e<E;e++) W[doff+e*F+o]=saved[e];
      printf("%s%d",o?",":"",sc);
    }
    printf("]}");
  }
  printf("]}\n");
  free(set); free(W);
  return 0;
}
static int train_main(int argc,char**argv){
  const char*arm=getArg(argc,argv,"--arm","T1");
  const char*armsCsv=getArg(argc,argv,"--arms",""); // doc172: comma list e.g. T1,T2,T3 -> per-batch-slot round-robin draw (no RNG consumed by schedule)
  char armsList[4][8]; int nArms=0;
  if(armsCsv[0]){
    const char*p=armsCsv;
    while(*p && nArms<4){ int n=0; while(p[n] && p[n]!=',' && n<7){ armsList[nArms][n]=p[n]; n++; } armsList[nArms][n]=0;
      if(strcmp(armsList[nArms],"T1")&&strcmp(armsList[nArms],"T2")&&strcmp(armsList[nArms],"T3")&&strcmp(armsList[nArms],"T4")&&strcmp(armsList[nArms],"M1")&&strcmp(armsList[nArms],"M2")&&strcmp(armsList[nArms],"S1")&&strcmp(armsList[nArms],"S2")&&strcmp(armsList[nArms],"S3")){ printf("bad --arms entry %s\n",armsList[nArms]); return 1; }
      nArms++; p+=n; if(*p==',') p++; }
  }
  WDIGIT=atof(getArg(argc,argv,"--wdigit","1"));
  COLDPOLAR=hasArg(argc,argv,"--warmpolar")?0:1;
  if(!(WDIGIT>0)){ printf("bad --wdigit\n"); return 1; }
  OPW=atoi(getArg(argc,argv,"--opwidth","2")); if(OPW<1||OPW>5){ printf("bad --opwidth\n"); return 1; } // doc312
  printf("arms=%s wdigit=%g evalArm=%s\n", armsCsv[0]?armsCsv:"(single)", WDIGIT, arm); fflush(stdout);
  const char*pos=getArg(argc,argv,"--pos","stag"); POSCOUP = !strcmp(pos,"coup"); POSABACUS=hasArg(argc,argv,"--posabacus")?1:0; EXACTSYM=hasArg(argc,argv,"--exactsym")?1:0; { const char*pp=getArg(argc,argv,"--patch",""); if(pp[0]){ if(sscanf(pp,"%d:%d:%d",&PATCH_LAYER,&PATCH_HEAD,&PATCH_TOK)!=3){ printf("bad --patch L:H:T\n"); exit(1); } PATCH_ON=1; } }
  const char*opt=getArg(argc,argv,"--opt","normon");
  FILTMODE = !strcmp(opt,"filt");
  FILTSIGDIV=atof(getArg(argc,argv,"--filtscale","1"));
  if(!(FILTSIGDIV>0)){ printf("bad --filtscale\n"); return 1; }
  WARMSCALE=atof(getArg(argc,argv,"--warmscale","1")); if(!(WARMSCALE>0)){ printf("bad --warmscale\n"); return 1; } // doc279
  WDVAL=atof(getArg(argc,argv,"--wd","0"));
  CLIPMULT=atof(getArg(argc,argv,"--cliprow","0")); if(CLIPMULT<0){ printf("bad --cliprow\n"); return 1; } // doc368
  W6DRAW=hasArg(argc,argv,"--w6")?1:0; ENRICH6=atof(getArg(argc,argv,"--enrich6","0")); CROSSMODE=atoi(getArg(argc,argv,"--crossmode","0")); if(CROSSMODE<0||CROSSMODE>6){ printf("bad --crossmode\n"); return 1; } if(!(ENRICH6>=0&&ENRICH6<=1)){ printf("bad --enrich6\n"); return 1; } // doc376 loop3 w6 draws
  HOLDN=atoi(getArg(argc,argv,"--holdcarry","0")); if(HOLDN<0||HOLDN>9){ printf("bad --holdcarry\n"); return 1; } // doc379 loop4
  HOLDBN=atoi(getArg(argc,argv,"--holdborrow","0")); if(HOLDBN<0||HOLDBN>9){ printf("bad --holdborrow\n"); return 1; } TRAJFRESH=hasArg(argc,argv,"--trajfresh")?1:0; // doc396 clarify
  if(!(WDVAL>=0)){ printf("bad --wd\n"); return 1; }
  CARRYBOOST=atof(getArg(argc,argv,"--carryboost","0"));
  if(!(CARRYBOOST>=0 && CARRYBOOST<=1)){ printf("bad --carryboost\n"); return 1; }
  CARRYBETA=atof(getArg(argc,argv,"--carrybeta","0")); AUXRAND=atof(getArg(argc,argv,"--auxrand","0")); if(!(AUXRAND>=0)){ printf("bad --auxrand\n"); return 1; } if(AUXRAND>0 && CARRYBETA>0){ printf("carrybeta+auxrand exclusive v1\n"); return 1; }
  if(!(CARRYBETA>=0)){ printf("bad --carrybeta\n"); return 1; }
  GRADLOG=hasArg(argc,argv,"--gradlog")?1:0; EMITLP=hasArg(argc,argv,"--emit-target-logprob")?1:0; { double pcx=atof(getArg(argc,argv,"--poseff-clamp","-1")); if(pcx>0) POSEFF_CLAMP=pcx; { double pfx=atof(getArg(argc,argv,"--poseff-floor","0")); if(pfx>0) POSEFF_FLOOR=pfx; } double atx=atof(getArg(argc,argv,"--attntemp","1")); if(atx>0) ATTNTEMP=atx; double bbx=atof(getArg(argc,argv,"--blk1bias","0")); if(bbx!=0) BLK1BIAS=bbx; if(hasArg(argc,argv,"--teachtape")) TEACH=1; if(hasArg(argc,argv,"--hybrid")) HYBRID=1; if(hasArg(argc,argv,"--zerocursor")) ZEROCURSOR=1; if(hasArg(argc,argv,"--pcfake")){ PCFAKE=1; PCFAKESLOPE=atof(getArg(argc,argv,"--pcfakeslope","0.415")); PCFAKEINT=atof(getArg(argc,argv,"--pcfakeint","0")); } { AUXCURSOR=atof(getArg(argc,argv,"--auxcursor","0")); if(AUXCURSOR>0&&!HYBRID){ fprintf(stderr,"FATAL auxcursor needs hybrid\n"); exit(1); } if(PCFAKE&&AUXCURSOR>0){ fprintf(stderr,"FATAL pcfake+aux unsupported (eval-only)\n"); exit(1); } } if(hasArg(argc,argv,"--reladdr")) RELADDR=1; if(hasArg(argc,argv,"--reladdrk")) RELADDRK=1; if(hasArg(argc,argv,"--reladdrgs")) RELADDRGS=1; if(hasArg(argc,argv,"--randsig")) RPSIG=1; if(hasArg(argc,argv,"--stochk")) STOCHK=1; } // doc424 iter2
  REDOTAU=atof(getArg(argc,argv,"--redo","0"));
  if(!(REDOTAU>=0 && REDOTAU<1)){ printf("bad --redo tau\n"); return 1; }
  REDOEVERY=atoi(getArg(argc,argv,"--redoevery","0"));
  if(REDOEVERY<0){ printf("bad --redoevery\n"); return 1; }
  if((REDOEVERY>0)!=(REDOTAU>0)){ printf("redo needs both --redo tau>0 and --redoevery>0\n"); return 1; }
  const char*init=getArg(argc,argv,"--init","warm");
  const char*warmPath=getArg(argc,argv,"--warm","hr166-warm-mega9201.bin");
  int seed=atoi(getArg(argc,argv,"--seed","9201")); int dataseed=atoi(getArg(argc,argv,"--dataseed","-1")); if(dataseed<0) dataseed=seed; RSRNG.s=(uint32_t)((unsigned)dataseed*2654435761u+22222u); RSRNG_INIT=1; SKRNG.s=(uint32_t)((unsigned)seed*2246822519u+33333u); SKRNG_INIT=1; AB_SEED=(uint32_t)dataseed;
  int steps=atoi(getArg(argc,argv,"--steps","1500"));
  int homsteps=atoi(getArg(argc,argv,"--homsteps","600"));
  int bs=atoi(getArg(argc,argv,"--bs","16"));
  double lr=atof(getArg(argc,argv,"--lr","0.003"));
  QKNORM=hasArg(argc,argv,"--qk")?1:0;
  LOOPK=atoi(getArg(argc,argv,"--loop","1"));
  LOOP_HOM=atoi(getArg(argc,argv,"--loopa","600"));
  { const char*cpf=getArg(argc,argv,"--carrypatch",""); if(cpf[0]&&cpLoadU(cpf)){ printf("carrypatch load FAIL %s\n",cpf); return 1; } const char*cpr=getArg(argc,argv,"--carrypatchrand",""); if(cpr[0]&&cpRandU(atoi(cpr))){ printf("carrypatchrand FAIL\n"); return 1; } const char*cpm=getArg(argc,argv,"--cppatchmask",""); if(cpm[0]){ if(strcmp(cpm,"ge3")){ printf("bad --cppatchmask\n"); return 1; } CP_MASK_GE3=1; } CP_ABLATE=hasArg(argc,argv,"--cpablate")?1:0; } // doc401
  MTPBETA=atof(getArg(argc,argv,"--mtp","0"));
  IMTPBETA=atof(getArg(argc,argv,"--imtp","0"));
  TEACH_ALPHA=atof(getArg(argc,argv,"--talpha","0.3"));
  TEACH_TEMP=atof(getArg(argc,argv,"--ttemp","2"));
  EMA_DECAY=atof(getArg(argc,argv,"--ema","0.999"));
  TEACH_HOLD=atoi(getArg(argc,argv,"--teachhold","0"));
  SNAP_STEP=atoi(getArg(argc,argv,"--snapstep","600"));
  { const char*tm=getArg(argc,argv,"--teach","");
    if(!strcmp(tm,"ema")) TEACHMODE=1; else if(!strcmp(tm,"born")) TEACHMODE=2; else if(!strcmp(tm,"snap")) TEACHMODE=3;
    else if(tm[0]){ printf("bad --teach %s\n",tm); return 1; } }
  if(LOOPK<1||LOOPK>4){ printf("bad --loop\n"); return 1; }
  if(CARRYBETA>0 && IMTPBETA>0){ printf("carrybeta+imtp combo unsupported v1\n"); return 1; } if(AUXRAND>0 && IMTPBETA>0){ printf("auxrand+imtp combo unsupported v1\n"); return 1; }
  if(CARRYBETA>0 && (((strcmp(arm,"T1")!=0 && !(strcmp(arm,"T5")==0 && TEACH)) || nArms>0))){ printf("carrybeta v1: T1 or T5+teachtape only\n"); return 1; } if(AUXRAND>0 && (((strcmp(arm,"T1")!=0 && !(strcmp(arm,"T5")==0 && TEACH)) || nArms>0))){ printf("auxrand v1: T1 or T5+teachtape only\n"); return 1; }
  if(strcmp(arm,"T5")==0 && nArms==0) EVALANS=1; // doc241 B6/T5
  if(LOOPK>1 && (MTPBETA>0||IMTPBETA>0||CARRYBETA>0||AUXRAND>0||TEACHMODE)){ printf("combo loop+aux unsupported this wave\n"); return 1; }
  if(CP_MASK_GE3||CP_ABLATE){ printf("cppatchmask/cpablate eval-only\n"); return 1; } // doc401
  if(CP_ON&&LOOPK<=1){ printf("carrypatch needs --loop>1\n"); return 1; } // doc401
  const char*outPath=getArg(argc,argv,"--out","receipt.json");
  const char*binOut=getArg(argc,argv,"--bin-out","");
  double *W=dalloc(NPARAM);
  if(strcmp(init,"warm")==0){ if(loadWarm(warmPath,W)!=0){ printf("warm load FAIL %s\n",warmPath); return 1; } }
  else freshInit(W,(uint32_t)seed);
  if(WARMSCALE!=1.0){ for(int i=0;i<NPARAM;i++) W[i]*=WARMSCALE; } // doc279 warmscale (default 1.0: untouched, bit-exact)
  if(CLIPMULT>0){ int nR=0; for(int mi=0;mi<NMATS;mi++) nR+=MATS[mi].rows; double *rn=malloc(sizeof(double)*(size_t)nR); int ri=0; for(int mi=0;mi<NMATS;mi++){ Mat*mt=&MATS[mi]; for(int i=0;i<mt->rows;i++){ double s=0; double*row=W+mt->off+(size_t)i*mt->cols; for(int j=0;j<mt->cols;j++) s+=row[j]*row[j]; rn[ri++]=sqrt(s); } } for(int a=0;a<nR;a++) for(int b2=a+1;b2<nR;b2++) if(rn[b2]<rn[a]){ double tv=rn[a]; rn[a]=rn[b2]; rn[b2]=tv; } double med=rn[nR/2]; CLIPTHR=CLIPMULT*med; printf("cliprow mult=%g medianInitRowNorm=%.6f thr=%.6f rows=%d\n",CLIPMULT,med,CLIPTHR,nR); fflush(stdout); free(rn); } // doc368
  if(IMTPBETA>0||CARRYBETA>0||AUXRAND>0){ W2G=dalloc(NPARAM2); Rng r2={777}; for(int i=0;i<NPARAM2;i++) W2G[i]=rng_next(&r2)*0.04-0.02; PROC_BYTES187+=NPARAM2*8; }
  if(TEACHMODE){ WtG=dalloc(NPARAM); PROC_BYTES187+=(long long)NPARAM*8;
    if(TEACHMODE==2){ if(loadWarm(warmPath,WtG)!=0){ printf("teacher warm load FAIL\n"); return 1; } }
    else memcpy(WtG,W,(size_t)NPARAM*sizeof(double)); }
  if(LOOPK>1) LOOPA_CUR=0.0;
  printf("loopK=%d mtpB=%g imtpB=%g teachMode=%d procBytes=%lld\n",LOOPK,MTPBETA,IMTPBETA,TEACHMODE,PROC_BYTES187); fflush(stdout);
  if(NPARAM!=100032){ printf("NPARAM!=100032\n"); return 1; }
  Item *set44=malloc(sizeof(Item)*60), *set55=malloc(sizeof(Item)*60), *setT=malloc(sizeof(Item)*60), *setT50=malloc(sizeof(Item)*50);
  // traj snap helper data (function-like inline)
  double alpha0[16]; alphaVec(0,homsteps,pos,alpha0); memcpy(ALPHA,alpha0,sizeof(ALPHA));
  armSetBin(arm,4,30,4242,set44); armSetBin(arm,5,30,4242,set55);
  int s0_44=exactEval(W,set44,30), s0_55=exactEval(W,set55,30);
  printf("step0 snap own44=%d/30 own55=%d/30\n",s0_44,s0_55); fflush(stdout);
  char trajBuf[65536]; int trajLen=0; // doc368 fix: 8192 overflowed at ~150 marks (step~15k) corrupting heap on long-dose runs
  trajLen+=snprintf(trajBuf+trajLen,sizeof(trajBuf)-trajLen,"{\"step\":0,\"ownBin44_30\":%d,\"ownBin55_30\":%d}",s0_44,s0_55);
  Rng rng={(uint32_t)dataseed};
  double *gAcc=dalloc(NPARAM), *gi=dalloc(NPARAM);
  double *g2Acc=NULL,*g2All=NULL,*m2A=NULL,*v2A=NULL;
  if(IMTPBETA>0||CARRYBETA>0||AUXRAND>0){ g2Acc=dalloc(NPARAM2); g2All=dalloc((size_t)bs*NPARAM2); m2A=dalloc(NPARAM2); v2A=dalloc(NPARAM2); }
  Item *batchItems=malloc(sizeof(Item)*(size_t)bs); double *gAll=dalloc((size_t)bs*NPARAM); double *losses=dalloc((size_t)bs);
  double firstLoss=0; int haveFirst=0;
  double lossTrace[64]; int nTrace=0;
  double gradTrace[64]; int nGrad=0; Rng redoRng={(uint32_t)seed ^ 0x9e3779b9u}; // doc252
  double t0w=nowSec();
  int isMark=0; // doc177 marks-q100: snap own44/own55 every 100 steps for trajectory fits (eval read-only, no training-state mutation)
  for(int step=1;step<=steps;step++){
    alphaVec(step,homsteps,pos,ALPHA);
    LOOPA_CUR = LOOP_HOM>0 ? ((double)step/(double)LOOP_HOM<1.0?(double)step/(double)LOOP_HOM:1.0) : 1.0;
    if(TEACHMODE==3 && step==SNAP_STEP) memcpy(WtG,W,(size_t)NPARAM*sizeof(double));
    zeroGrad(gAcc);
    if(HYBRID){ hybridGateEnsure(); memset(GGRAD,0,256*sizeof(double)); }
    if(IMTPBETA>0||CARRYBETA>0||AUXRAND>0) memset(g2Acc,0,(size_t)NPARAM2*sizeof(double));
    double batchLoss=0;
    double _tfb=nowSec();
    AB_DRAW=POSABACUS?1:0;
  for(int b=0;b<bs;b++){ drawAllT(&rng, nArms?armsList[b%nArms]:arm, &batchItems[b]); AB_OFFS[b&1023]=(POSABACUS&&!EXACTSYM)?abDrawOffset():0; }
#pragma omp parallel for schedule(static)
    for(int b=0;b<bs;b++){
      AB_PRESET=1; CUR_OFFSET=AB_OFFS[b&1023];
      int ids[512],lp[256],lt[256],S,pl,np; itemToIds(&batchItems[b],ids,lp,lt,&S,&pl,&np);
      AB_PRESET=0;
      double *gi_b=gAll+(size_t)b*NPARAM;
      zeroGrad(gi_b);
      double *teachBuf=NULL;
      if(TEACHMODE){
        FwdCache fct; memset(&fct,0,sizeof(fct)); forwardAll(WtG,ids,S,&fct);
        teachBuf=dalloc((size_t)S*V); memcpy(teachBuf,fct.logits,(size_t)S*V*sizeof(double)); freeFwd(&fct);
      }
      { TEACHLOGITS_CUR=teachBuf; losses[b]=lossGradG(W,ids,S,lp,lt,np,gi_b, (IMTPBETA>0||CARRYBETA>0||AUXRAND>0)?(g2All+(size_t)b*NPARAM2):NULL, teachBuf); TEACHLOGITS_CUR=NULL; }
      free(teachBuf);
    }
    for(int b=0;b<bs;b++){ batchLoss+=losses[b]/bs; double *gi_b=gAll+(size_t)b*NPARAM; for(int i=0;i<NPARAM;i++) gAcc[i]+=gi_b[i]/bs; }
    if(IMTPBETA>0||CARRYBETA>0||AUXRAND>0){ for(int b=0;b<bs;b++){ double *g2_b=g2All+(size_t)b*NPARAM2; for(int i=0;i<NPARAM2;i++) g2Acc[i]+=g2_b[i]/bs; } }
    PROF_FB+=nowSec()-_tfb;
    if(step==1){ firstLoss=batchLoss; haveFirst=1; }
    if(GRADLOG && step%100==0 && nGrad<64){ double gs=0; for(int i=0;i<NPARAM;i++) gs+=gAcc[i]*gAcc[i]; gradTrace[nGrad++]=sqrt(gs); } // doc252 pre-clip norm
    clipGrad(gAcc);
    double _to=nowSec();
    if(strcmp(opt,"normon")==0||strcmp(opt,"filt")==0) normonStep(gAcc,step,lr,W);
    else if(strcmp(opt,"lion")==0) lionAll(gAcc,step,lr,W);
    else adamAll(gAcc,step,lr,W);
    if(HYBRID&&GBUF&&GGRAD){ for(int i=0;i<256;i++){ GBUF[i]-=lr*GGRAD[i]; if(GBUF[i]>8.0)GBUF[i]=8.0; else if(GBUF[i]<-8.0)GBUF[i]=-8.0; } }
    PROF_OPT+=nowSec()-_to;
    clipRows(W); // doc368 cliprow row-norm clip (no-op when CLIPTHR<=0)
    if(TEACHMODE==1 && step>TEACH_HOLD){ for(int i=0;i<NPARAM;i++) WtG[i]=EMA_DECAY*WtG[i]+(1.0-EMA_DECAY)*W[i]; }
    if(REDOEVERY>0 && step<steps && step%REDOEVERY==0){ // doc252 ReDo: recycle dormant MLP units (reinit incoming, zero outgoing)
      int evRec=0;
      for(int l=0;l<2;l++){
        int base=3+l*7;
        double sorted[170]; for(int o=0;o<170;o++) sorted[o]=redoAcc[l][o];
        for(int a=0;a<170;a++) for(int b2=a+1;b2<170;b2++) if(sorted[b2]<sorted[a]){ double tv=sorted[a]; sorted[a]=sorted[b2]; sorted[b2]=tv; }
        double medSc=sorted[85]; if(!(medSc>0)) continue;
        double rmsG=0,rmsU=0;
        for(int i=0;i<F*E;i++){ double v1=W[OFFV[base+4]+i]; rmsG+=v1*v1; double v2=W[OFFV[base+5]+i]; rmsU+=v2*v2; }
        rmsG=sqrt(rmsG/(F*E)); rmsU=sqrt(rmsU/(F*E));
        int miG=(l==0?2:7), miU=(l==0?3:8);
        for(int o=0;o<170;o++){
          if(!(redoAcc[l][o] < REDOTAU*medSc)) continue;
          evRec++;
          for(int i=0;i<E;i++){ int ix=OFFV[base+4]+o*E+i; W[ix]=redoGauss(&redoRng)*rmsG; mA[ix]=0; vA[ix]=0; BUFs[ix]=0;
            ix=OFFV[base+5]+o*E+i; W[ix]=redoGauss(&redoRng)*rmsU; mA[ix]=0; vA[ix]=0; BUFs[ix]=0; }
          for(int e=0;e<E;e++){ int ix=OFFV[base+6]+e*F+o; W[ix]=0.0; mA[ix]=0; vA[ix]=0; BUFs[ix]=0; }
          if(miG<NMATS) VROW[miG][o]=0; if(miU<NMATS) VROW[miU][o]=0;
        }
      }
      memset(redoAcc,0,sizeof(redoAcc));
      redoEvents++; redoRecycled+=evRec;
      printf("redo step=%d recycled=%d\n",step,evRec); fflush(stdout);
    }
    if(IMTPBETA>0||CARRYBETA>0||AUXRAND>0){
      double b1c=1.0-pow(0.9,step), b2c=1.0-pow(0.999,step);
      for(int i=0;i<NPARAM2;i++){
        m2A[i]=0.9*m2A[i]+0.1*g2Acc[i]; v2A[i]=0.999*v2A[i]+0.001*g2Acc[i]*g2Acc[i];
        W2G[i]-=lr*(m2A[i]/b1c)/(sqrt(v2A[i]/b2c)+1e-8);
      }
    }
    if(step%100==0){ if(nTrace<64) lossTrace[nTrace++]=batchLoss; printf("step %d/%d loss %.4f\n",step,steps,batchLoss); fflush(stdout); }
    isMark = (step%100==0);
    if(isMark){
      armSetBin(arm,4,30,4242,set44); armSetBin(arm,5,30,4242,set55);
      int a=exactEval(W,set44,30), b55=exactEval(W,set55,30);
      if(TRAJFRESH&&step%500==0){ // doc396: fresh60 marks every 500 steps (endpoint repair; default off)
        static Item* fs60=NULL; if(!fs60) fs60=malloc(sizeof(Item)*60);
        armSetBin(arm,4,60,2026,fs60);
        int ff=exactEval(W,fs60,60);
        trajLen+=snprintf(trajBuf+trajLen,sizeof(trajBuf)-trajLen,",{\"step\":%d,\"ownBin44_30\":%d,\"ownBin55_30\":%d,\"ownBin44fresh60\":%d}",step,a,b55,ff);
      } else trajLen+=snprintf(trajBuf+trajLen,sizeof(trajBuf)-trajLen,",{\"step\":%d,\"ownBin44_30\":%d,\"ownBin55_30\":%d}",step,a,b55);
      printf("mark snap step=%d own44=%d own55=%d\n",step,a,b55); fflush(stdout);
    }
  }
  double trainSec=(nowSec()-t0w);
  alphaVec(steps,homsteps,pos,ALPHA);
  LOOPA_CUR=1.0;
  armSetBin(arm,4,30,4242,set44); armSetBin(arm,5,30,4242,set55);
  Item *fresh60=malloc(sizeof(Item)*60); armSetBin(arm,4,60,2026,fresh60);
  armSetTern(arm,60,2026,setT); armSetTern(arm,50,888001,setT50);
  int f44=exactEval(W,set44,30), f55=exactEval(W,set55,30), fFresh=exactEval(W,fresh60,60), fTern=exactEval(W,setT,60);
  double tf44=tfEval(W,fresh60,60), tfT=tfEval(W,setT50,50);
  double tl=0; int tn=0;
  for(int i=0;i<60;i++){ tl+=strlen(fresh60[i].target); tn++; }
  for(int i=0;i<60;i++){ tl+=strlen(setT[i].target); tn++; }
  double meanTgt=tl/tn;
  // doc172: per-format fresh44 evals (joint arms: competence per teacher format, same n=60 seed2026 sets)
  int byArmFresh[4]; const char* byArmNames[4];
  for(int a=0;a<nArms;a++){ Item tmp60[60]; armSetBin(armsList[a],4,60,2026,tmp60); byArmFresh[a]=exactEval(W,tmp60,60); byArmNames[a]=armsList[a]; }
  if(binOut && binOut[0]) writeBinF32(binOut,W);
  FILE*rf=fopen(outPath,"w");
  if(rf){
    fprintf(rf,"{\"seed\":%d,\"arm\":\"%s\",\"arms\":\"%s\",\"wdigit\":%g,\"coldpolar\":%s,\"pos\":\"%s\",\"opt\":\"%s\",\"init\":\"%s\",\"steps\":%d,\"homsteps\":%d,\"bs\":%d,\"lr\":%g,\"qk\":%s,\"draws\":%d,\"lossFirst\":%.4f,\"lossTrace100\":[",seed,arm,armsCsv,WDIGIT,COLDPOLAR?"true":"false",pos,opt,init,steps,homsteps,bs,lr,QKNORM?"true":"false",steps*bs,haveFirst?firstLoss:0.0);
    for(int i=0;i<nTrace;i++) fprintf(rf,"%s%.4f",i?",":"",lossTrace[i]);
    fprintf(rf,"],\"trainSec\":%.1f,\"profile\":{\"fbSec\":%.3f,\"polarSec\":%.3f,\"optSec\":%.3f},\"trajMarks\":[%s],\"final\":{\"ownBin44_30\":%d,\"ownBin55_30\":%d,\"ownBin44fresh60\":%d,\"ownTern60\":%d,\"tfBin44fresh60\":%.4f,\"tfTern50\":%.4f,\"meanTargetLen\":%.2f,\"byArmFresh44\":{",trainSec,PROF_FB,PROF_POLAR,PROF_OPT,trajBuf,f44,f55,fFresh,fTern,tf44,tfT,meanTgt);
    for(int a=0;a<nArms;a++) fprintf(rf,"%s\"%s\":%d",a?",":"",byArmNames[a],byArmFresh[a]);
    char suf226[8192]; suf226[0]=0; // doc606 enlarged for argv echo // doc252 enlarged for gradTrace/redo suffixes if(WDVAL>0) snprintf(suf226,sizeof(suf226),",\"wd\":%g",WDVAL); if(CARRYBOOST>0) snprintf(suf226+strlen(suf226),sizeof(suf226)-strlen(suf226),",\"carryBoost\":%g",CARRYBOOST); if(CARRYBETA>0) snprintf(suf226+strlen(suf226),sizeof(suf226)-strlen(suf226),",\"carryBeta\":%g",CARRYBETA);     if(CLIPMULT>0){ int L0=strlen(suf226); snprintf(suf226+L0,sizeof(suf226)-L0,",\"cliprow\":%g,\"clipThr\":%g",CLIPMULT,CLIPTHR); } // doc368 (own line: base wd/carry clauses above sit after // and never emit)
    if(W6DRAW>0){ int L0=strlen(suf226); snprintf(suf226+L0,sizeof(suf226)-L0,",\"w6draw\":1"); } if(ENRICH6>0){ int L0=strlen(suf226); snprintf(suf226+L0,sizeof(suf226)-L0,",\"enrich6\":%g,\"enrich6n\":%ld",ENRICH6,ENRICH6N); } if(RPSIG>0){ int L0=strlen(suf226); snprintf(suf226+L0,sizeof(suf226)-L0,",\"randsig\":1,\"randsigN\":%ld",RSN); } if(STOCHK>0){ int L0=strlen(suf226); snprintf(suf226+L0,sizeof(suf226)-L0,",\"stochk\":1,\"sk1\":%ld,\"sk2\":%ld,\"sk3\":%ld,\"sk4\":%ld",SKN[1],SKN[2],SKN[3],SKN[4]); } // doc376 (live line; suf226 wd/carry/cliprow clauses above sit in //-comment)
    { int L0=strlen(suf226); snprintf(suf226+L0,sizeof(suf226)-L0,",\"threads\":%d",omp_get_max_threads()); if(dataseed!=seed){ int L1=strlen(suf226); snprintf(suf226+L1,sizeof(suf226)-L1,",\"dataseed\":%d",dataseed); } } if(HOLDN>0){ int L0=strlen(suf226); snprintf(suf226+L0,sizeof(suf226)-L0,",\"holdcarry\":%d",HOLDN); } // doc379
    if(AUXRAND>0){ int L0=strlen(suf226); snprintf(suf226+L0,sizeof(suf226)-L0,",\"auxrand\":%g",AUXRAND); } if(EMITLP){ int L0=strlen(suf226); snprintf(suf226+L0,sizeof(suf226)-L0,",\"emitLogprob\":{\"meanBitsPerTok\":%g,\"ntok\":%ld}",LP_CNT?LP_SUM/(double)LP_CNT:0.0,LP_CNT); } // doc411 queuebuild + doc424
    if(HOLDBN>0){ int L0=strlen(suf226); snprintf(suf226+L0,sizeof(suf226)-L0,",\"holdborrow\":%d",HOLDBN); } // doc396
    if(CP_ON){ int L0=strlen(suf226); snprintf(suf226+L0,sizeof(suf226)-L0,",\"carrypatch\":%d,\"cpRandSeed\":%d",CP_MODE,CP_RANDSEED); } // doc401
    if(GRADLOG){ int L=strlen(suf226); L+=snprintf(suf226+L,sizeof(suf226)-L,",\"gradTrace100\":["); for(int i=0;i<nGrad;i++) L+=snprintf(suf226+L,sizeof(suf226)-L,"%s%.4f",i?",":"",gradTrace[i]); snprintf(suf226+L,sizeof(suf226)-L,"]"); }
    if(REDOEVERY>0){ int L=strlen(suf226); snprintf(suf226+L,sizeof(suf226)-L,",\"redo\":{\"tau\":%g,\"every\":%d,\"events\":%d,\"recycled\":%d}",REDOTAU,REDOEVERY,redoEvents,redoRecycled); }
    { int L0=strlen(suf226); snprintf(suf226+L0,sizeof(suf226)-L0,",\"warmscale\":%g,\"auxTotLast\":%.6g,\"auxMseCum\":%.6g",WARMSCALE,AUXTOT_LAST,AUXMSE_N?AUXMSE_ACC/(double)AUXMSE_N:0.0); if(HYBRID){int L1=strlen(suf226); snprintf(suf226+L1,sizeof(suf226)-L1,",\"hybrid\":1");} if(AUXCURSOR>0){int L2=strlen(suf226); snprintf(suf226+L2,sizeof(suf226)-L2,",\"auxcursor\":%g",AUXCURSOR);} } // doc606 hybrid6 instrument emit
    { int L0=strlen(suf226); snprintf(suf226+L0,sizeof(suf226)-L0,",\"argv\":\""); for(int ai=0;ai<argc;ai++){ const char*av=argv[ai]; if(ai){int L1=strlen(suf226); L0=L1; snprintf(suf226+L0,sizeof(suf226)-L0," ");} for(int k2=0;av[k2];k2++){ int L1=strlen(suf226); L0=L1; if(av[k2]=='"'){snprintf(suf226+L0,sizeof(suf226)-L0,"\\\""); L0=strlen(suf226);} L1=strlen(suf226); L0=L1; snprintf(suf226+L0,sizeof(suf226)-L0,"%c",av[k2]); } } {int L1=strlen(suf226); snprintf(suf226+L1,sizeof(suf226)-L1,"\"");} } // doc606 argv echo
    fprintf(rf,"}},\"ledger\":{\"trainableParams\":%d,\"dtype\":\"float64\",\"streams\":\"JS-LCG\",\"polar\":\"jacobi-rank-truncated\",\"impl\":\"hr166-c\",\"loopK\":%d,\"loopA\":%.3f,\"mtpBeta\":%g,\"imtpBeta\":%g,\"teachMode\":%d,\"teachAlpha\":%g,\"procBytes\":%lld%s}}",
      NPARAM,LOOPK,LOOPA_CUR,MTPBETA,IMTPBETA,TEACHMODE,TEACH_ALPHA,PROC_BYTES187,suf226);
    fclose(rf);
  }
  printf("{\"arm\":\"%s\",\"pos\":\"%s\",\"opt\":\"%s\",\"final\":{\"ownBin44_30\":%d,\"ownBin55_30\":%d,\"ownBin44fresh60\":%d,\"ownTern60\":%d,\"tfBin44fresh60\":%.4f,\"tfTern50\":%.4f},\"trainSec\":%.1f}\n",arm,pos,opt,f44,f55,fFresh,fTern,tf44,tfT,trainSec);
  printf("WROTE %s\n",outPath);
  free(W); free(gAcc); free(gi); free(set44); free(set55); free(setT); free(setT50); free(fresh60);
  return 0;
}

static int hybrid_check(void){
  HYBRID=1; AUXCURSOR=1.0; hybridGateEnsure();
  double *W=dalloc(NPARAM); double *G=dalloc(NPARAM);
  freshInit(W,4242);
  static const int ids0[13]={5,4,4,3,1,6,3,6,10,12,9,5,8};
  static const int lp0[4]={9,10,11,12}; static const int lt0[4]={9,5,8,11};
  zeroGrad(G); memset(GGRAD,0,256*sizeof(double));
  double loss=lossGrad(W,ids0,13,lp0,lt0,4,G);
  double maxrel=0; int worst=-1; double worstA=0,worstN=0;
  double eps=1e-6;
  for(int i=0;i<256;i++){ double o=GBUF[i]; GBUF[i]=o+eps; double lp_=lossOnly(W,ids0,13,lp0,lt0,4); GBUF[i]=o-eps; double lm_=lossOnly(W,ids0,13,lp0,lt0,4); GBUF[i]=o; double num=(lp_-lm_)/(2*eps); double ana=GGRAD[i]; double rel=fabs(num-ana)/(fabs(num)+fabs(ana)+1e-12); if(rel>maxrel){maxrel=rel;worst=i;worstA=ana;worstN=num;} }
  printf("HYBRIDCHECK gates loss=%.10g maxrel=%.3g worst=%d ana=%.6g num=%.6g\n",loss,maxrel,worst,worstA,worstN);
  int nW=0;
  for(int i=0;i<NPARAM;i+=613){ double o=W[i]; W[i]=o+eps; double lp_=lossOnly(W,ids0,13,lp0,lt0,4); W[i]=o-eps; double lm_=lossOnly(W,ids0,13,lp0,lt0,4); W[i]=o; double num=(lp_-lm_)/(2*eps); double ana=G[i]; double rel=fabs(num-ana)/(fabs(num)+fabs(ana)+1e-12); if(rel>maxrel){maxrel=rel;worst=100000+i;worstA=ana;worstN=num;} nW++; }
  printf("HYBRIDCHECK all nW=%d maxrel=%.3g worst=%d ana=%.6g num=%.6g %s\n",nW,maxrel,worst,worstA,worstN,maxrel<1e-4?"PASS":"FAIL");
  return maxrel<1e-4?0:1;
}
int main(int argc,char**argv){
  init_spec();
  for(int r=0;r<16;r++) ALPHA_RANK[ALPHA_ORDER[r]]=r;
  for(int j=0;j<16;j++) THETA[j]=pow(10000.0,-2.0*j/D);
  init_opt_state();
  if(argc<2) return train_main(argc,argv);
  const char*mode=argv[1];
  if(strcmp(mode,"eval")==0) return eval_main(argc-1,argv+1);
  if(strcmp(mode,"audit")==0) return audit_main(argc-1,argv+1); // doc252
  if(strcmp(mode,"ablate")==0) return ablate_main(argc-1,argv+1); // doc255
  if(strcmp(mode,"test-counts")==0) return test_counts();
  if(strcmp(mode,"test-fixture")==0) return test_fixture(argc>2?argv[2]:"hr166-warm-mega9201.bin", argc>3?argv[3]:"fixture-dump.txt");
  if(strcmp(mode,"test-accum")==0) return test_accum(argc>2?argv[2]:"hr166-warm-mega9201.bin");
  if(strcmp(mode,"test-polar")==0) return test_polar(argc>2?argv[2]:"hr166-polar-fixture.bin");
  if(strcmp(mode,"test-streams")==0) return test_streams();
  if(strcmp(mode,"hybridcheck")==0) return hybrid_check();
  if(strcmp(mode,"test-gradcheck")==0) return test_gradcheck(argc>2?argv[2]:"hr166-warm-mega9201.bin");
  if(strcmp(mode,"test-optstep")==0) return test_optstep(argc>2?argv[2]:"hr166-warm-mega9201.bin");
  if(strcmp(mode,"train")==0) return train_main(argc-1,argv+1);
  if(mode[0]=='-'&&mode[1]=='-') return train_main(argc,argv);
  fprintf(stderr,"unknown mode %s\n",mode);
  return 2;
}
