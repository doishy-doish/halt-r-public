// pointer-tape.js — Pointer-Tape ISA + verifier + evolution discovery (HR1121 slate build 3).
// Tapes: A digits (la), B digits (lb), OUT digits (dynamic). Heads pA,pB,pO.
// Regs r0..r3 integers. Ops as [op,a1,a2,a3]:
//  0 NOP | 1 MOV_A d | 2 MOV_B d | 3 MOV_O d | 4 RD_A r | 5 RD_B r | 6 WR_O r
//  7 SET r,imm | 8 ADD rd,rs (rd+=rs) | 9 SUB rd,rs | 10 MOD10 r | 11 DIV10 r (floor)
//  12 SBB rd,ra,rb,rbin: rd=ra-rb-rbin; if rd<0 {rd+=10;rbin=1} else rbin=0
//  13 JMP off (pc+=a1) | 14 JZ r,off | 15 JNZ r,off | 16 LTJ r1,r2,off: if r1<r2 pc+=off
//  17 SET_PA imm | 18 SET_PB imm | 19 SET_PO imm | 20 HALT | 21 ADD_IMM r,imm | 22 SUB_IMM r,imm
//  23 LT_SET rd,r1,r2: rd = (r1<r2)?1:0 | 24 DEC_JNZ r,off: r-- ; if r!=0 pc+=off
const OPCOUNT=27;
function runProg(prog,a,b,stepCap){
  const la=a.length,lb=b.length;
  const r=[0,0,0,0];
  let pA=0,pB=0,pO=0,pc=0,steps=0;
  const out=[];
  const rdA=()=> (pA>=0&&pA<la)?a[pA]:0;
  const rdB=()=> (pB>=0&&pB<lb)?b[pB]:0;
  while(steps<stepCap){
    if(pc<0){pc=0;}
    if(pc>=prog.length)break;
    const [op,x,y,z]=prog[pc];
    steps++; let npc=pc+1;
    switch(op){
      case 0: break;
      case 1: pA+=x; break;
      case 2: pB+=x; break;
      case 3: pO+=x; break;
      case 4: r[x]=rdA(); break;
      case 5: r[x]=rdB(); break;
      case 6: while(out.length<=pO)out.push(0); if(pO>=0)out[pO]=((r[x]%10)+10)%10; break;
      case 7: r[x]=y; break;
      case 8: r[x]+=r[y]; break;
      case 9: r[x]-=r[y]; break;
      case 10: r[x]=((r[x]%10)+10)%10; break;
      case 11: r[x]=Math.floor(r[x]/10); break;
      case 12: { let d=r[y]-r[z]-r[x===undefined?0:0]; break; }
      case 13: npc=pc+x; break;
      case 14: if(r[x]===0)npc=pc+y; break;
      case 15: if(r[x]!==0)npc=pc+y; break;
      case 16: if(r[x]<r[y])npc=pc+z; break;
      case 17: pA=x; break;
      case 18: pB=x; break;
      case 19: pO=x; break;
      case 20: steps=stepCap; break;
      case 21: r[x]+=y; break;
      case 22: r[x]-=y; break;
      case 23: r[x]=r[y]<r[z]?1:0; break;
      case 24: r[x]--; if(r[x]!==0)npc=pc+y; break;
      default: break;
    }
    if(op===12){
      // SBB encoded [12, rbin, rsrcA, rsrcB, rdst]
      const d=r[y]-r[z]-r[x];
      if(d<0){r[(npc===pc+1)?0:0]=r[0];} // placeholder replaced below
    }
    pc=npc;
    if(steps>=stepCap)break;
  }
  return {out,neg:r[2],steps,halted:steps>=stepCap?0:1};
}
// SBB needs 4 operands; encode op12 as [12, rdst, rsrcA, rsrcB] with borrow in r3 fixed convention:
// rd = ra - rb - r3 ; if rd<0 {rd+=10; r3=1} else r3=0
function runProg2(prog,a,b,stepCap){
  const la=a.length,lb=b.length;
  const r=[0,0,0,0];
  let pA=0,pB=0,pO=0,pc=0,steps=0;
  const out=[];
  const rdA=()=> (pA>=0&&pA<la)?a[pA]:0;
  const rdB=()=> (pB>=0&&pB<lb)?b[pB]:0;
  let halted=0;
  while(steps<stepCap){
    if(pc<0)pc=0;
    if(pc>=prog.length)break;
    const ins=prog[pc];
    const op=ins[0],x=ins[1]|0,y=ins[2]|0,z=ins[3]|0;
    steps++;let npc=pc+1;
    switch(op){
      case 0: break;
      case 1: pA+=x; break;
      case 2: pB+=x; break;
      case 3: pO+=x; break;
      case 4: r[x&3]=rdA(); break;
      case 5: r[x&3]=rdB(); break;
      case 6: while(out.length<=pO)out.push(0); if(pO>=0)out[pO]=((r[x&3]%10)+10)%10; break;
      case 7: r[x&3]=y; break;
      case 8: r[x&3]+=r[y&3]; break;
      case 9: r[x&3]-=r[y&3]; break;
      case 10: r[x&3]=((r[x&3]%10)+10)%10; break;
      case 11: r[x&3]=Math.floor(r[x&3]/10); break;
      case 12: {const d=r[y&3]-r[z&3]-r[3]; if(d<0){r[x&3]=d+10;r[3]=1;}else{r[x&3]=d;r[3]=0;} break;}
      case 13: npc=pc+x; break;
      case 14: if(r[x&3]===0)npc=pc+y; break;
      case 15: if(r[x&3]!==0)npc=pc+y; break;
      case 16: if(r[x&3]<r[y&3])npc=pc+z; break;
      case 17: pA=x; break;
      case 18: pB=x; break;
      case 19: pO=x; break;
      case 20: halted=1; steps=stepCap; break;
      case 21: r[x&3]+=y; break;
      case 22: r[x&3]-=y; break;
      case 23: r[x&3]=r[y&3]<r[z&3]?1:0; break;
      case 24: r[x&3]--; if(r[x&3]!==0)npc=pc+y; break;
      case 25: r[x&3]=la; break;
      case 26: r[x&3]=lb; break;
      default: break;
    }
    pc=npc;
  }
  return {out,neg:r[3],steps,halted};
}
function oracleSub(a,b){
  const W=Math.max(a.length,b.length);const dig=[];let bin=0;
  for(let i=0;i<W;i++){
    const ai=i<a.length?a[i]:0,bi=i<b.length?b[i]:0;
    let d=ai-bin-bi;if(d<0){d+=10;bin=1;}else bin=0;
    dig.push(d);
  }
  while(dig.length>1&&dig[dig.length-1]===0)dig.pop();
  return {digits:dig,neg:bin};
}
function trim(d){const o=d.slice();while(o.length>1&&o[o.length-1]===0)o.pop();return o;}
function fitness(prog,cases){
  let score=0,exact=0;
  for(const cs of cases){
    const r=runProg2(prog,cs.a,cs.b,300);
    const tgt=oracleSub(cs.a,cs.b);
    const pd=trim(r.out),td=tgt.digits;
    const L=Math.min(Math.max(pd.length,td.length),2*Math.max(cs.a.length,cs.b.length)+2);
    let ok=r.neg===tgt.neg;
    for(let i=0;i<L;i++){ if((pd[i]||0)===(td[i]||0))score+=1; else {score-=0.25;ok=0;} }
    if(pd.length>td.length+2)score-=(pd.length-td.length)*0.5;
    if(r.neg===tgt.neg)score+=2; else ok=0;
    if(ok&&r.halted)exact++;
  }
  return {score,exact};
}
// reference subtraction program (ripple with SBB), works aligned+unaligned, maxlen via r1 counter? 
// Loop bound: run until pA>=maxLen and pB>=maxLen and borrow 0 — encode maxLen in r1 at start via SET? 
// v1 reference: fixed Wmax=64 loop with counter r1=64..0 (DEC_JNZ), heads advance; beyond-length reads 0.
function refProgram(){
  return [
    [25,0,0,0],       // RD_LEN_A r0
    [26,1,0,0],       // RD_LEN_B r1
    [7,2,0,0],        // SET r2=0 (counter)
    [23,3,0,1,0],     // LT_SET r3 = (r0<r1)
    [14,3,3,0],       // JZ r3,+3 -> pc=7 if lenA>=lenB
    [8,2,1,0],        // ADD r2+=r1 (counter=lenB)
    [13,2,0,0],       // JMP +2 -> pc=8
    [8,2,0,0],        // ADD r2+=r0 (counter=lenA)
    [7,3,0,0],        // SET r3=0 borrow
    [4,0,0,0],        // RD_A r0
    [5,1,0,0],        // RD_B r1
    [12,0,0,1,0],     // SBB r0=r0-r1-r3
    [6,0,0,0],        // WR_O r0
    [1,1,0,0],[2,1,0,0],[3,1,0,0],
    [24,2,-7,0],      // DEC_JNZ r2,-7 -> pc=9
    [20,0,0,0]
  ];
}
function mulberry32(a){return function(){a|=0;a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296;};}
function randProg(rng,L){
  const ops=[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,21,22,23,24,25,26];
  const prog=[];
  for(let i=0;i<L;i++){
    const op=ops[Math.floor(rng()*ops.length)];
    prog.push([op,Math.floor(rng()*5)-2,Math.floor(rng()*4),Math.floor(rng()*4)]);
  }
  prog[L-1]=[20,0,0,0];
  return prog;
}
function mutate(rng,prog){
  const p=prog.map(ins=>ins.slice());
  const n=1+Math.floor(rng()*3);
  for(let k=0;k<n;k++){
    const i=Math.floor(rng()*p.length);
    const what=rng();
    if(what<0.4)p[i][0]=Math.floor(rng()*OPCOUNT);
    else if(what<0.7)p[i][1]+=Math.floor(rng()*3)-1;
    else p[i][2]=Math.floor(rng()*4);
    if(rng()<0.1)p[i][3]=Math.floor(rng()*4);
  }
  p[p.length-1]=[20,0,0,0];
  return p;
}
function crossover(rng,a,b){
  const cut=Math.floor(rng()*a.length);
  return a.slice(0,cut).concat(b.slice(cut));
}
function genCases(rng,n,Wmax,unaligned){
  const cases=[];
  for(let i=0;i<n;i++){
    const W=2+Math.floor(rng()*(Wmax-1));
    let la=W,lb=W;
    if(unaligned){la=Math.max(1,W-2+Math.floor(rng()*3));lb=Math.max(1,W-2+Math.floor(rng()*3));}
    const a=[],b=[];
    for(let j=0;j<la;j++)a.push(Math.floor(rng()*10));
    for(let j=0;j<lb;j++)b.push(Math.floor(rng()*10));
    cases.push({a,b});
  }
  return cases;
}
function evolve(seed,gens,popN,L){
  const rng=mulberry32(seed);
  const trainCases=genCases(mulberry32(seed+1),16,6,true);
  let pop=[];
  for(let i=0;i<popN;i++)pop.push(randProg(rng,L));
  let best=null,bestF=-1e18;
  for(let g=0;g<gens;g++){
    const scored=pop.map(p=>({p,f:fitness(p,trainCases)}));
    scored.sort((x,y)=>y.f.score-x.f.score);
    if(scored[0].f.score>bestF){bestF=scored[0].f.score;best=scored[0].p;}
    if(g%50===0||g===gens-1)console.log('gen',g,'bestScore',bestF,'bestExact',scored[0].f.exact,'/',trainCases.length);
    const next=scored.slice(0,16).map(s=>s.p);
    while(next.length<popN){
      const pa=scored[Math.floor(rng()*40)].p;
      const pb=scored[Math.floor(rng()*40)].p;
      let child=crossover(rng,pa,pb);
      if(rng()<0.85)child=mutate(rng,child);
      next.push(child);
    }
    pop=next;
  }
  return {best,bestF,trainCases};
}
function stepCapFor(a,b){return 5000+32*(a.length+b.length);}
function evalProg(prog,task,W,n,seed){
  const rng=mulberry32(seed);
  let exact=0;
  for(let c=0;c<n;c++){
    let a,b;
    if(task==='unaligned'){
      const la=Math.max(1,W-3+Math.floor(rng()*4)),lb=Math.max(1,W-3+Math.floor(rng()*4));
      a=[];b=[];
      for(let j=0;j<la;j++)a.push(Math.floor(rng()*10));
      for(let j=0;j<lb;j++)b.push(Math.floor(rng()*10));
    }else{
      a=[];b=[];
      for(let j=0;j<W;j++){a.push(Math.floor(rng()*10));b.push(Math.floor(rng()*10));}
    }
    const r=runProg2(prog,a,b,stepCapFor(a,b));
    const tgt=oracleSub(a,b);
    let ok=r.neg===tgt.neg&&r.halted;
    const pd=trim(r.out),td=tgt.digits;
    const L=Math.max(pd.length,td.length);
    for(let i=0;i<L;i++)if((pd[i]||0)!==(td[i]||0))ok=0;
    if(ok)exact++;
  }
  return exact/n;
}
if(typeof module!=='undefined'&&module.exports){module.exports={runProg2,oracleSub,refProgram,evolve,evalProg,fitness,genCases};}
else{
  // reference program exhaustive check W<=3 aligned+unaligned + eval W100
  const ref=refProgram();
  const rng=mulberry32(7);
  let bad=0,tot=0;
  for(const cs of genCases(rng,300,6,true)){
    const r=runProg2(ref,cs.a,cs.b,stepCapFor(cs.a,cs.b));const tgt=oracleSub(cs.a,cs.b);
    let ok=r.neg===tgt.neg&&r.halted;
    const pd=trim(r.out),td=tgt.digits;const L=Math.max(pd.length,td.length);
    for(let i=0;i<L;i++)if((pd[i]||0)!==(td[i]||0))ok=0;
    tot++;if(!ok)bad++;
  }
  console.log('REF random300 W<=6 unaligned: bad='+bad+'/'+tot+' evalW100='+evalProg(ref,'aligned',100,20,99)+' evalUnalignedW50='+evalProg(ref,'unaligned',50,20,98));
  const t0=Date.now();
  const res=evolve(1234,250,160,24);
  console.log('EVOLVED bestF',res.bestF,'sec',((Date.now()-t0)/1000).toFixed(1));
  console.log('EVOLVED eval alignedW100',evalProg(res.best,'aligned',100,20,99),'unalignedW50',evalProg(res.best,'unaligned',50,20,98),'alignedW6',evalProg(res.best,'aligned',6,50,97));
  console.log('EVOLVED prog',JSON.stringify(res.best));
}
