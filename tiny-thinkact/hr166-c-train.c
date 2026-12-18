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
  if(c=='\n') return 0; if(c=='+') return 1; if(c=='=') return 12;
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
static double *Wglob=NULL;

// ---- RNG (JS makeRng/makeRngObj exact) ----
typedef struct { uint32_t s; } Rng;
static double rng_next(Rng*r){ r->s = r->s*1664525u + 1013904223u; return (double)r->s/4294967296.0; }
static int sampleLen(Rng*r,int ln){ int lo = (ln==1?0:1); for(int k=1;k<ln;k++) lo*=10; int hi=1; for(int k=0;k<ln;k++) hi*=10; return lo + (int)floor(rng_next(r)*(hi-lo)); }
static void revLSD(int n,int w,char*out){ char tmp[32]; snprintf(tmp,sizeof(tmp),"%0*d",w,n); int L=strlen(tmp); for(int i=0;i<L;i++) out[i]=tmp[L-1-i]; out[L]=0; }
static void carryCols(int a,int b,int Wd,char*out){
  int carry=0, off=0;
  for(int k=0;k<Wd;k++){
    int p=1; for(int t=0;t<k;t++) p*=10;
    int da=(a/p)%10, db=(b/p)%10, sm=da+db+carry; carry=sm/10;
    if(k) out[off++]='\n';
    out[off++]='0'+(sm%10); out[off++]='0'+carry;
  }
  out[off]=0;
}
static void encBin(const char*arm,int a,int b,int Wd,char*out){
  if(strcmp(arm,"T2")==0){ char c[64]; carryCols(a,b,Wd,c); snprintf(out,160,"%s\n%0*d",c,Wd+1,a+b); }
  else snprintf(out,160,"%0*d",Wd+1,a+b);
}
static void encChainSeg(const char*arm,int x,int y,char*out){
  if(strcmp(arm,"T2")==0||strcmp(arm,"T3")==0){ char c[64], r[16]; carryCols(x,y,4,c); revLSD(x+y,4,r); snprintf(out,160,"%s\n%s",c,r); }
  else revLSD(x+y,4,out);
}
typedef struct { char prompt[40]; char target[200]; } Item;
static void drawAllT(Rng*rng,const char*arm,Item*it){
  double u=rng_next(rng);
  if(u<0.3){
    int Wd = rng_next(rng)<0.5?5:4; int hi=1; for(int k=0;k<Wd;k++) hi*=10;
    int a=(int)floor(rng_next(rng)*hi), b=(int)floor(rng_next(rng)*hi);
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
  Rng r={seed}; int hi=1; for(int k=0;k<Wd;k++) hi*=10;
  for(int i=0;i<n;i++){ int a=(int)floor(rng_next(&r)*hi), b=(int)floor(rng_next(&r)*hi);
    snprintf(set[i].prompt,sizeof(set[i].prompt),"%0*d+%0*d=",Wd,a,Wd,b); encBin(arm,a,b,Wd,set[i].target); }
}
static void armSetTern(const char*arm,int n,uint32_t seed,Item*set){
  Rng r={seed};
  for(int i=0;i<n;i++){ int a=(int)floor(rng_next(&r)*1000), b=(int)floor(rng_next(&r)*1000), c=(int)floor(rng_next(&r)*1000);
    char s1[160],s2[160]; encChainSeg(arm,a,b,s1); encChainSeg(arm,a+b,c,s2);
    snprintf(set[i].prompt,sizeof(set[i].prompt),"%03d+%03d+%03d=",a,b,c);
    snprintf(set[i].target,sizeof(set[i].target),"%s\n%s",s1,s2); }
}

// ---- positions ----
static double posSig(int p,const int*ids,int S){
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
  if(strcmp(pos,"sig")==0){ for(int j=0;j<16;j++) out[j]=1.0; return; }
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
  double *xIn,*r1,*xn,*qkv,*qRaw,*kRaw,*qn,*kn,*rq,*rk,*qRo,*kRo,*vA,*attn,*z,*x1,*r2,*yn,*gate,*up,*hid,*xOut;
} LayerCache;
typedef struct {
  int S; LayerCache lc[2];
  double *xFinal,*xnF,*rF,*logits;
  double *tca,*tsa; // doc175 trig cache: [S*16] cos/sin(eff*THETA[j]) per (pos,pair), layer-independent; identical expressions hoisted (bit-identical)
} FwdCache;
static double *dalloc(size_t n){ double*p=(double*)calloc(n?n:1,sizeof(double)); if(!p){fprintf(stderr,"OOM\n"); exit(2);} return p; }
// doc177 S3: per-thread buffer pools for forwardAll/lossGrad item allocs (was 55 calloc+free pairs per item).
// Zero-on-acquire (memset) preserves calloc semantics exactly (forward attn z accumulation relies on zero-init); 2-double header stores n and keeps 16B alignment. Releases mirror former free() sites 1:1, so aliasing structure is unchanged (freeFwd l==0-only xIn release still covers the L1 xIn -> L0 xOut chain exactly once). TLS: each OpenMP worker + main thread owns its pool — no sharing, no locks.
typedef struct { size_t n; double *ptrs[8]; int cnt; } PoolSlot;
static _Thread_local PoolSlot POOL[160];
static _Thread_local int NPOOL=0;
static double *palloc(size_t n){ if(n==0)n=1; for(int i=0;i<NPOOL;i++){ PoolSlot *s=&POOL[i]; if(s->n==n&&s->cnt>0){ double *base=s->ptrs[--s->cnt]; double *p=base+2; memset(p,0,n*sizeof(double)); return p; } } double *base=dalloc(n+2); base[0]=(double)n; return base+2; }
static void pfree(double *p){ if(!p)return; double *base=p-2; size_t n=(size_t)base[0]; for(int i=0;i<NPOOL;i++){ PoolSlot *s=&POOL[i]; if(s->n==n){ if(s->cnt<8){ s->ptrs[s->cnt++]=base; return; } free(base); return; } } if(NPOOL<160){ PoolSlot *s=&POOL[NPOOL++]; s->n=n; s->cnt=1; s->ptrs[0]=base; return; } free(base); }

static void forwardAll(const double*W,const int*ids,int S,FwdCache*fc){
  fc->S=S;
  fc->tca=palloc((size_t)S*16); fc->tsa=palloc((size_t)S*16); // doc175: hoist cos/sin (fwd Hx + bwd Hx recomputation -> once per (p,j); same eff expression, bit-identical)
  for(int p=0;p<S;p++){ double sig=posSig(p,ids,S); for(int j=0;j<16;j++){ double eff=p + ALPHA[j]*(sig-p); fc->tca[p*16+j]=cos(eff*THETA[j]); fc->tsa[p*16+j]=sin(eff*THETA[j]); } }
  double *x=palloc((size_t)S*E);
  int tokOff=OFFV[0];
  for(int p=0;p<S;p++){ int b=tokOff+ids[p]*E; for(int i=0;i<E;i++) x[p*E+i]=W[b+i]; }
  for(int l=0;l<2;l++){
    LayerCache *c=&fc->lc[l]; int base=3+l*7;
    c->xIn=x;
    c->r1=palloc(S); c->xn=palloc((size_t)S*E);
    for(int p=0;p<S;p++) rmsF(W,OFFV[base+0],x,p*E,c->xn,p*E,c->r1,p);
    c->qkv=palloc((size_t)S*3*E);
    for(int p=0;p<S;p++) mvF(W,OFFV[base+1],E,3*E,c->xn,p*E,c->qkv,p*3*E);
    c->qRaw=palloc((size_t)S*E); c->kRaw=palloc((size_t)S*E); c->vA=palloc((size_t)S*E);
    c->qn=palloc((size_t)S*E); c->kn=palloc((size_t)S*E);
    c->rq=palloc((size_t)S*H); c->rk=palloc((size_t)S*H);
    c->qRo=palloc((size_t)S*E); c->kRo=palloc((size_t)S*E);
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
    c->attn=palloc((size_t)H*S*S); c->z=palloc((size_t)S*E);
    double *scores=palloc(S);
    double INV=1.0/sqrt((double)D);
    for(int h=0;h<H;h++) for(int i=0;i<S;i++){
      double mx=-1e300;
      for(int j=0;j<=i;j++){ double s=0; int qb=(i*H+h)*D, kb=(j*H+h)*D;
        for(int d=0;d<D;d++) s+=c->qRo[qb+d]*c->kRo[kb+d]; s*=INV; scores[j]=s; if(s>mx) mx=s; }
      double sum=0; for(int j=0;j<=i;j++){ scores[j]=exp(scores[j]-mx); sum+=scores[j]; }
      for(int j=0;j<=i;j++){ double a=scores[j]/sum; c->attn[(h*S+i)*S+j]=a; int vb=(j*H+h)*D;
        for(int d=0;d<D;d++) c->z[i*E+h*D+d]+=a*c->vA[vb+d]; }
    }
    pfree(scores);
    double *attnout=palloc((size_t)S*E);
    for(int p=0;p<S;p++) mvF(W,OFFV[base+2],E,E,c->z,p*E,attnout,p*E);
    c->x1=palloc((size_t)S*E);
    for(int i=0;i<S*E;i++) c->x1[i]=x[i]+attnout[i];
    pfree(attnout);
    c->r2=palloc(S); c->yn=palloc((size_t)S*E);
    for(int p=0;p<S;p++) rmsF(W,OFFV[base+3],c->x1,p*E,c->yn,p*E,c->r2,p);
    c->gate=palloc((size_t)S*F); c->up=palloc((size_t)S*F); c->hid=palloc((size_t)S*F);
    for(int p=0;p<S;p++){
      int yb=p*E;
      for(int o=0;o<F;o++){ double sg=0,su=0; int ro=o*E;
        for(int i=0;i<E;i++){ double xv=c->yn[yb+i]; sg+=W[OFFV[base+4]+ro+i]*xv; su+=W[OFFV[base+5]+ro+i]*xv; }
        c->gate[p*F+o]=sg; c->up[p*F+o]=su; c->hid[p*F+o]=silu(sg)*su; }
    }
    double *mlpout=palloc((size_t)S*E);
    for(int p=0;p<S;p++) mvF(W,OFFV[base+6],F,E,c->hid,p*F,mlpout,p*E);
    double *xn2=palloc((size_t)S*E);
    for(int i=0;i<S*E;i++) xn2[i]=c->x1[i]+mlpout[i];
    pfree(mlpout);
    c->xOut=xn2; x=xn2;
  }
  fc->xFinal=x;
  fc->rF=palloc(S); fc->xnF=palloc((size_t)S*E); fc->logits=palloc((size_t)S*V);
  for(int p=0;p<S;p++){ rmsF(W,OFFV[1],x,p*E,fc->xnF,p*E,fc->rF,p); mvF(W,OFFV[2],E,V,fc->xnF,p*E,fc->logits,p*V); }
}
static void freeFwd(FwdCache*fc){
  for(int l=0;l<2;l++){ LayerCache*c=&fc->lc[l];
    if(l==0) pfree(c->xIn); pfree(c->r1); pfree(c->xn); pfree(c->qkv); pfree(c->qRaw); pfree(c->kRaw);
    pfree(c->qn); pfree(c->kn); pfree(c->rq); pfree(c->rk); pfree(c->qRo); pfree(c->kRo);
    pfree(c->vA); pfree(c->attn); pfree(c->z); pfree(c->x1); pfree(c->r2); pfree(c->yn);
    pfree(c->gate); pfree(c->up); pfree(c->hid); pfree(c->xOut); }
  pfree(fc->xnF); pfree(fc->rF); pfree(fc->logits); pfree(fc->tca); pfree(fc->tsa);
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
  freeFwd(&fc);
  return loss/sumW;
}
// gradOut: if accum==0 overwrite semantics are caller's via zeroGrad before; here always ADDS into gradOut
// (caller zeroGrads first  the accumulation discipline is itself under test in test-accum).
static double lossGrad(const double*W,const int*ids,int S,const int*lossPos,const int*lossTok,int nPos,double*grad){
  FwdCache fc; memset(&fc,0,sizeof(fc)); forwardAll(W,ids,S,&fc);
  double sumW=0; for(int k=0;k<nPos;k++) sumW+=posWeight(lossTok[k]);
  double invN=1.0/sumW, loss=0;
  double *dlogits=palloc((size_t)S*V);
  double ex[13];
  for(int k=0;k<nPos;k++){
    int pos=lossPos[k], tok=lossTok[k]; double wk=posWeight(tok)*invN; double mx=-1e300;
    for(int t=0;t<V;t++) if(fc.logits[pos*V+t]>mx) mx=fc.logits[pos*V+t];
    double sum=0; for(int t=0;t<V;t++){ ex[t]=exp(fc.logits[pos*V+t]-mx); sum+=ex[t]; }
    loss += posWeight(tok)*(-(fc.logits[pos*V+tok]-mx-log(sum)));
    for(int t=0;t<V;t++) dlogits[pos*V+t]=(ex[t]/sum)*wk;
    dlogits[pos*V+tok]-=wk;
  }
  loss*=invN;
  double *dxnF=palloc((size_t)S*E);
  double dl[13];
  for(int p=0;p<S;p++){ for(int t=0;t<V;t++) dl[t]=dlogits[p*V+t]; mvB(W,OFFV[2],E,V,fc.xnF,p*E,dl,grad,dxnF,p*E); }
  pfree(dlogits);
  double *dx=palloc((size_t)S*E);
  for(int p=0;p<S;p++) rmsB(W,OFFV[1],fc.xFinal,p*E,dxnF,p*E,fc.rF,p,grad,dx,p*E);
  pfree(dxnF);
  double INV=1.0/sqrt((double)D);
  for(int li=1;li>=0;li--){
    LayerCache *c=&fc.lc[li]; int base=3+li*7;
    double *dmlp=palloc((size_t)S*E); for(int i=0;i<S*E;i++) dmlp[i]=dx[i];
    double *dhid=palloc((size_t)S*F);
    double dE_[64];
    for(int p=0;p<S;p++){ for(int i=0;i<E;i++) dE_[i]=dmlp[p*E+i]; mvB(W,OFFV[base+6],F,E,c->hid,p*F,dE_,grad,dhid,p*F); }
    pfree(dmlp);
    double *dgate=palloc((size_t)S*F), *dup=palloc((size_t)S*F);
    for(int i=0;i<S*F;i++){ dup[i]=dhid[i]*silu(c->gate[i]); dgate[i]=dhid[i]*c->up[i]*dsilu(c->gate[i]); }
    pfree(dhid);
    double *dyn=palloc((size_t)S*E);
    { double *d1=palloc(F), *d2=palloc(F);
      for(int p=0;p<S;p++){
        for(int i=0;i<F;i++){ d1[i]=dgate[p*F+i]; d2[i]=dup[p*F+i]; }
        mvB(W,OFFV[base+4],E,F,c->yn,p*E,d1,grad,dyn,p*E);
        mvB(W,OFFV[base+5],E,F,c->yn,p*E,d2,grad,dyn,p*E);
      }
      pfree(d1); pfree(d2); }
    pfree(dgate); pfree(dup);
    double *dx1fromYn=palloc((size_t)S*E);
    for(int p=0;p<S;p++){ for(int i=0;i<E;i++) dE_[i]=dyn[p*E+i]; rmsB(W,OFFV[base+3],c->x1,p*E,dE_,0,c->r2,p,grad,dx1fromYn,p*E); }
    pfree(dyn);
    double *dx1=palloc((size_t)S*E);
    for(int i=0;i<S*E;i++) dx1[i]=dx[i]+dx1fromYn[i];
    pfree(dx1fromYn); pfree(dx);
    double *dz=palloc((size_t)S*E);
    for(int p=0;p<S;p++){ for(int i=0;i<E;i++) dE_[i]=dx1[p*E+i]; mvB(W,OFFV[base+2],E,E,c->z,p*E,dE_,grad,dz,p*E); }
    double *dqRo=palloc((size_t)S*E), *dkRo=palloc((size_t)S*E), *dvA=palloc((size_t)S*E);
    double *dA=palloc(S);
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
    pfree(dA);
    double *dqRaw=palloc((size_t)S*E), *dkRaw=palloc((size_t)S*E);
    // rope backward into normed-space grads, then optional qknorm backward
    double *dqn=palloc((size_t)S*E), *dkn=palloc((size_t)S*E);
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
    pfree(dqRo); pfree(dkRo);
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
    pfree(dqn); pfree(dkn);
    double *dqkv=palloc((size_t)S*3*E);
    for(int p=0;p<S;p++) for(int i=0;i<E;i++){ dqkv[p*3*E+i]=dqRaw[p*E+i]; dqkv[p*3*E+E+i]=dkRaw[p*E+i]; dqkv[p*3*E+2*E+i]=dvA[p*E+i]; }
    pfree(dqRaw); pfree(dkRaw); pfree(dvA);
    double *dxn=palloc((size_t)S*E);
    for(int p=0;p<S;p++){ double *d=palloc(3*E); for(int i=0;i<3*E;i++) d[i]=dqkv[p*3*E+i]; mvB(W,OFFV[base+1],E,3*E,c->xn,p*E,d,grad,dxn,p*E); pfree(d); }
    pfree(dqkv);
    double *dxIn=palloc((size_t)S*E);
    for(int i=0;i<S*E;i++) dxIn[i]=dx1[i];
    for(int p=0;p<S;p++){ for(int i=0;i<E;i++) dE_[i]=dxn[p*E+i]; rmsB(W,OFFV[base+0],c->xIn,p*E,dE_,0,c->r1,p,grad,dxIn,p*E); }
    pfree(dxn); pfree(dx1); pfree(dz);
    dx=dxIn;
  }
  for(int p=0;p<S;p++) for(int i=0;i<E;i++) grad[OFFV[0]+ids[p]*E+i]+=dx[p*E+i];
  pfree(dx);
  freeFwd(&fc);
  return loss;
}
static void zeroGrad(double*g){ memset(g,0,(size_t)NPARAM*sizeof(double)); }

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
  }
}
static void adamAll(const double*g,int step,double lr,double*W){
  double b1c=1.0-pow(0.9,step), b2c=1.0-pow(0.999,step);
  for(int i=0;i<NPARAM;i++){
    mA[i]=0.9*mA[i]+0.1*g[i]; vA[i]=0.999*vA[i]+0.001*g[i]*g[i];
    double mh=mA[i]/b1c, vh=vA[i]/b2c;
    W[i]-=lr*mh/(sqrt(vh)+1e-8);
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
    double *O=dalloc(nE); polarWarm(mi,mom,mt->rows,mt->cols,O); free(mom);
    double *vr=VROW[mi];
    for(int i=0;i<mt->rows;i++){ double s=0; for(int j=0;j<mt->cols;j++){ double v=O[i*mt->cols+j]; s+=v*v; } vr[i]=0.95*vr[i]+0.05*(s/mt->cols); }
    double *U=dalloc(nE);
    for(int i=0;i<mt->rows;i++){ double sc=1.0/sqrt(vr[i]/bc+1e-10); for(int j=0;j<mt->cols;j++) U[i*mt->cols+j]=O[i*mt->cols+j]*sc; }
    double so=0,su=0; for(int k=0;k<nE;k++){ so+=O[k]*O[k]; su+=U[k]*U[k]; }
    double rs=sqrt((so?so:1.0)/(su?su:1.0));
    for(int k=0;k<nE;k++) U[k]*=rs;
    double scale=lr*sqrt((double)(mt->rows>mt->cols?mt->rows:mt->cols));
    for(int k=0;k<nE;k++) W[mt->off+k]-=scale*U[k];
    free(O); free(U);
  }
  PROF_POLAR+=nowSec()-_tpn;
}
static double clipGrad(double*g){
  double gn=0; for(int i=0;i<NPARAM;i++) gn+=g[i]*g[i]; gn=sqrt(gn);
  double clip = gn>1.0 ? 1.0/gn : 1.0;
  if(clip!=1.0) for(int i=0;i<NPARAM;i++) g[i]*=clip;
  return gn;
}

// ---- IO ----
static int loadWarm(const char*path,double*W){
  FILE*f=fopen(path,"rb"); if(!f) return -1;
  float *buf=(float*)malloc((size_t)NPARAM*sizeof(float));
  size_t rd=fread(buf,sizeof(float),NPARAM,f); fclose(f);
  if(rd!=(size_t)NPARAM){ free(buf); return -1; }
  for(int i=0;i<NPARAM;i++) W[i]=(double)buf[i];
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
  FILE*f=fopen(path,"wb"); if(f){ fwrite(buf,sizeof(float),NPARAM,f); fclose(f);} free(buf);
}
// item -> ids/lossPos arrays
static void itemToIds(const Item*it,int*ids,int*lossPos,int*lossTok,int*outS,int*outPLen,int*outNPos){
  int pl=strlen(it->prompt), tl=strlen(it->target);
  for(int i=0;i<pl;i++) ids[i]=tok_of_char(it->prompt[i]);
  for(int i=0;i<tl-1;i++) ids[pl+i]=tok_of_char(it->target[i]);
  *outS=pl+tl-1; *outPLen=pl; *outNPos=tl;
  for(int s=0;s<tl;s++){ lossPos[s]=pl-1+s; lossTok[s]=tok_of_char(it->target[s]); }
}
static int greedyExact(const double*W,const Item*it){
  int ids[512]; int S=0;
  for(int i=0;it->prompt[i];i++) ids[S++]=tok_of_char(it->prompt[i]);
  int tl=strlen(it->target);
  for(int s=0;s<tl;s++){
    FwdCache fc; memset(&fc,0,sizeof(fc)); forwardAll(W,ids,S,&fc);
    int row=(S-1)*V, best=0; double bv=fc.logits[row];
    for(int t=1;t<V;t++) if(fc.logits[row+t]>bv){ bv=fc.logits[row+t]; best=t; }
    freeFwd(&fc);
    if(VOCAB_STR[best]!=it->target[s]) return 0;
    ids[S++]=best;
  }
  return 1;
}
static int exactOnSet(const double*W,Item*set,int n){ int c=0; for(int i=0;i<n;i++) if(greedyExact(W,&set[i])) c++; return c; }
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
  const char*cfgs[4]={"alpha0","alpha300stag","alpha300stag+qknorm","alpha300stag+wdigit8"};
  for(int cfg=0;cfg<4;cfg++){
    if(cfg==0){ for(int j=0;j<16;j++) ALPHA[j]=0.0; QKNORM=0; }
    else if(cfg==1){ alphaVec(300,600,"stag",ALPHA); QKNORM=0; }
    else if(cfg==2){ alphaVec(300,600,"stag",ALPHA); QKNORM=1; }
    else { alphaVec(300,600,"stag",ALPHA); QKNORM=0; WDIGIT=8.0; }
    double worst=0;
    for(int it=0;it<3;it+=2){ // bin44 and tern
      const FixItem*fi=&FIXITEMS[it];
      zeroGrad(grad);
      lossGrad(W,fi->ids,fi->S,fi->lossPos,fi->tgt,fi->nPos,grad);
      double h=1e-6;
      for(int gi=0;gi<11;gi++){
        int ix=GCIDX[gi]; double orig=W[ix];
        W[ix]=orig+h; double lp=lossOnly(W,fi->ids,fi->S,fi->lossPos,fi->tgt,fi->nPos);
        W[ix]=orig-h; double lm=lossOnly(W,fi->ids,fi->S,fi->lossPos,fi->tgt,fi->nPos);
        W[ix]=orig;
        double fd=(lp-lm)/(2*h);
        double scaled=fabs(grad[ix]-fd)/(1e-7+1e-4*fabs(fd));
        if(scaled>worst) worst=scaled;
      }
    }
    printf("gradcheck %s: scaledMax=%.6g (gate <1.0)\n",cfgs[cfg],worst);
    if(!(worst<1.0)) fail=1;
  }
  QKNORM=0; WDIGIT=1.0;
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
static int train_main(int argc,char**argv){
  const char*arm=getArg(argc,argv,"--arm","T1");
  const char*armsCsv=getArg(argc,argv,"--arms",""); // doc172: comma list e.g. T1,T2,T3 -> per-batch-slot round-robin draw (no RNG consumed by schedule)
  char armsList[4][8]; int nArms=0;
  if(armsCsv[0]){
    const char*p=armsCsv;
    while(*p && nArms<4){ int n=0; while(p[n] && p[n]!=',' && n<7){ armsList[nArms][n]=p[n]; n++; } armsList[nArms][n]=0;
      if(strcmp(armsList[nArms],"T1")&&strcmp(armsList[nArms],"T2")&&strcmp(armsList[nArms],"T3")){ printf("bad --arms entry %s\n",armsList[nArms]); return 1; }
      nArms++; p+=n; if(*p==',') p++; }
  }
  WDIGIT=atof(getArg(argc,argv,"--wdigit","1"));
  COLDPOLAR=hasArg(argc,argv,"--warmpolar")?0:1;
  if(!(WDIGIT>0)){ printf("bad --wdigit\n"); return 1; }
  printf("arms=%s wdigit=%g evalArm=%s\n", armsCsv[0]?armsCsv:"(single)", WDIGIT, arm); fflush(stdout);
  const char*pos=getArg(argc,argv,"--pos","stag");
  const char*opt=getArg(argc,argv,"--opt","normon");
  const char*init=getArg(argc,argv,"--init","warm");
  const char*warmPath=getArg(argc,argv,"--warm","hr166-warm-mega9201.bin");
  int seed=atoi(getArg(argc,argv,"--seed","9201"));
  int steps=atoi(getArg(argc,argv,"--steps","1500"));
  int homsteps=atoi(getArg(argc,argv,"--homsteps","600"));
  int bs=atoi(getArg(argc,argv,"--bs","16"));
  double lr=atof(getArg(argc,argv,"--lr","0.003"));
  QKNORM=hasArg(argc,argv,"--qk")?1:0;
  const char*outPath=getArg(argc,argv,"--out","receipt.json");
  const char*binOut=getArg(argc,argv,"--bin-out","");
  double *W=dalloc(NPARAM);
  if(strcmp(init,"warm")==0){ if(loadWarm(warmPath,W)!=0){ printf("warm load FAIL %s\n",warmPath); return 1; } }
  else freshInit(W,(uint32_t)seed);
  if(NPARAM!=100032){ printf("NPARAM!=100032\n"); return 1; }
  Item *set44=malloc(sizeof(Item)*60), *set55=malloc(sizeof(Item)*60), *setT=malloc(sizeof(Item)*60), *setT50=malloc(sizeof(Item)*50);
  // traj snap helper data (function-like inline)
  double alpha0[16]; alphaVec(0,homsteps,pos,alpha0); memcpy(ALPHA,alpha0,sizeof(ALPHA));
  armSetBin(arm,4,30,4242,set44); armSetBin(arm,5,30,4242,set55);
  int s0_44=exactOnSet(W,set44,30), s0_55=exactOnSet(W,set55,30);
  printf("step0 snap own44=%d/30 own55=%d/30\n",s0_44,s0_55); fflush(stdout);
  char trajBuf[8192]; int trajLen=0;
  trajLen+=snprintf(trajBuf+trajLen,sizeof(trajBuf)-trajLen,"{\"step\":0,\"ownBin44_30\":%d,\"ownBin55_30\":%d}",s0_44,s0_55);
  Rng rng={(uint32_t)seed};
  double *gAcc=dalloc(NPARAM), *gi=dalloc(NPARAM);
  Item *batchItems=malloc(sizeof(Item)*(size_t)bs); double *gAll=dalloc((size_t)bs*NPARAM); double *losses=dalloc((size_t)bs);
  double firstLoss=0; int haveFirst=0;
  double lossTrace[64]; int nTrace=0;
  double t0w=nowSec();
  const int marks[]={300,600,1000,1500,2000,2500,3000};
  for(int step=1;step<=steps;step++){
    alphaVec(step,homsteps,pos,ALPHA);
    zeroGrad(gAcc);
    double batchLoss=0;
    double _tfb=nowSec();
    for(int b=0;b<bs;b++) drawAllT(&rng, nArms?armsList[b%nArms]:arm, &batchItems[b]);
#pragma omp parallel for schedule(static)
    for(int b=0;b<bs;b++){
      int ids[512],lp[256],lt[256],S,pl,np; itemToIds(&batchItems[b],ids,lp,lt,&S,&pl,&np);
      double *gi_b=gAll+(size_t)b*NPARAM;
      zeroGrad(gi_b);
      losses[b]=lossGrad(W,ids,S,lp,lt,np,gi_b);
    }
    for(int b=0;b<bs;b++){ batchLoss+=losses[b]/bs; double *gi_b=gAll+(size_t)b*NPARAM; for(int i=0;i<NPARAM;i++) gAcc[i]+=gi_b[i]/bs; }
    PROF_FB+=nowSec()-_tfb;
    if(step==1){ firstLoss=batchLoss; haveFirst=1; }
    clipGrad(gAcc);
    double _to=nowSec();
    if(strcmp(opt,"normon")==0) normonStep(gAcc,step,lr,W);
    else if(strcmp(opt,"lion")==0) lionAll(gAcc,step,lr,W);
    else adamAll(gAcc,step,lr,W);
    PROF_OPT+=nowSec()-_to;
    if(step%100==0){ if(nTrace<64) lossTrace[nTrace++]=batchLoss; printf("step %d/%d loss %.4f\n",step,steps,batchLoss); fflush(stdout); }
    int isMark=0; for(int m=0;m<7;m++) if(marks[m]==step) isMark=1;
    if(isMark){
      armSetBin(arm,4,30,4242,set44); armSetBin(arm,5,30,4242,set55);
      int a=exactOnSet(W,set44,30), b55=exactOnSet(W,set55,30);
      trajLen+=snprintf(trajBuf+trajLen,sizeof(trajBuf)-trajLen,",{\"step\":%d,\"ownBin44_30\":%d,\"ownBin55_30\":%d}",step,a,b55);
      printf("mark snap step=%d own44=%d own55=%d\n",step,a,b55); fflush(stdout);
    }
  }
  double trainSec=(nowSec()-t0w);
  alphaVec(steps,homsteps,pos,ALPHA);
  armSetBin(arm,4,30,4242,set44); armSetBin(arm,5,30,4242,set55);
  Item *fresh60=malloc(sizeof(Item)*60); armSetBin(arm,4,60,2026,fresh60);
  armSetTern(arm,60,2026,setT); armSetTern(arm,50,888001,setT50);
  int f44=exactOnSet(W,set44,30), f55=exactOnSet(W,set55,30), fFresh=exactOnSet(W,fresh60,60), fTern=exactOnSet(W,setT,60);
  double tf44=tfOnSet(W,fresh60,60), tfT=tfOnSet(W,setT50,50);
  double tl=0; int tn=0;
  for(int i=0;i<60;i++){ tl+=strlen(fresh60[i].target); tn++; }
  for(int i=0;i<60;i++){ tl+=strlen(setT[i].target); tn++; }
  double meanTgt=tl/tn;
  // doc172: per-format fresh44 evals (joint arms: competence per teacher format, same n=60 seed2026 sets)
  int byArmFresh[4]; const char* byArmNames[4];
  for(int a=0;a<nArms;a++){ Item tmp60[60]; armSetBin(armsList[a],4,60,2026,tmp60); byArmFresh[a]=exactOnSet(W,tmp60,60); byArmNames[a]=armsList[a]; }
  if(binOut && binOut[0]) writeBinF32(binOut,W);
  FILE*rf=fopen(outPath,"w");
  if(rf){
    fprintf(rf,"{\"seed\":%d,\"arm\":\"%s\",\"arms\":\"%s\",\"wdigit\":%g,\"coldpolar\":%s,\"pos\":\"%s\",\"opt\":\"%s\",\"init\":\"%s\",\"steps\":%d,\"homsteps\":%d,\"bs\":%d,\"lr\":%g,\"qk\":%s,\"draws\":%d,\"lossFirst\":%.4f,\"lossTrace100\":[",seed,arm,armsCsv,WDIGIT,COLDPOLAR?"true":"false",pos,opt,init,steps,homsteps,bs,lr,QKNORM?"true":"false",steps*bs,haveFirst?firstLoss:0.0);
    for(int i=0;i<nTrace;i++) fprintf(rf,"%s%.4f",i?",":"",lossTrace[i]);
    fprintf(rf,"],\"trainSec\":%.1f,\"profile\":{\"fbSec\":%.3f,\"polarSec\":%.3f,\"optSec\":%.3f},\"trajMarks\":[%s],\"final\":{\"ownBin44_30\":%d,\"ownBin55_30\":%d,\"ownBin44fresh60\":%d,\"ownTern60\":%d,\"tfBin44fresh60\":%.4f,\"tfTern50\":%.4f,\"meanTargetLen\":%.2f,\"byArmFresh44\":{",trainSec,PROF_FB,PROF_POLAR,PROF_OPT,trajBuf,f44,f55,fFresh,fTern,tf44,tfT,meanTgt);
    for(int a=0;a<nArms;a++) fprintf(rf,"%s\"%s\":%d",a?",":"",byArmNames[a],byArmFresh[a]);
    fprintf(rf,"}},\"ledger\":{\"trainableParams\":%d,\"dtype\":\"float64\",\"streams\":\"JS-LCG\",\"polar\":\"jacobi-rank-truncated\",\"impl\":\"hr166-c\"}}",
      NPARAM);
    fclose(rf);
  }
  printf("{\"arm\":\"%s\",\"pos\":\"%s\",\"opt\":\"%s\",\"final\":{\"ownBin44_30\":%d,\"ownBin55_30\":%d,\"ownBin44fresh60\":%d,\"ownTern60\":%d,\"tfBin44fresh60\":%.4f,\"tfTern50\":%.4f},\"trainSec\":%.1f}\n",arm,pos,opt,f44,f55,fFresh,fTern,tf44,tfT,trainSec);
  printf("WROTE %s\n",outPath);
  free(W); free(gAcc); free(gi); free(set44); free(set55); free(setT); free(setT50); free(fresh60);
  return 0;
}

int main(int argc,char**argv){
  init_spec();
  for(int r=0;r<16;r++) ALPHA_RANK[ALPHA_ORDER[r]]=r;
  for(int j=0;j<16;j++) THETA[j]=pow(10000.0,-2.0*j/D);
  init_opt_state();
  if(argc<2) return train_main(argc,argv);
  const char*mode=argv[1];
  if(strcmp(mode,"test-counts")==0) return test_counts();
  if(strcmp(mode,"test-fixture")==0) return test_fixture(argc>2?argv[2]:"hr166-warm-mega9201.bin", argc>3?argv[3]:"fixture-dump.txt");
  if(strcmp(mode,"test-accum")==0) return test_accum(argc>2?argv[2]:"hr166-warm-mega9201.bin");
  if(strcmp(mode,"test-polar")==0) return test_polar(argc>2?argv[2]:"hr166-polar-fixture.bin");
  if(strcmp(mode,"test-streams")==0) return test_streams();
  if(strcmp(mode,"test-gradcheck")==0) return test_gradcheck(argc>2?argv[2]:"hr166-warm-mega9201.bin");
  if(strcmp(mode,"test-optstep")==0) return test_optstep(argc>2?argv[2]:"hr166-warm-mega9201.bin");
  if(strcmp(mode,"train")==0) return train_main(argc-1,argv+1);
  if(mode[0]=='-'&&mode[1]=='-') return train_main(argc,argv);
  fprintf(stderr,"unknown mode %s\n",mode);
  return 2;
}
