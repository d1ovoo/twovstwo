"""Does spreading out and passing win under the rules? The same players on both sides, but team 0 follows a script now and then.

  python scripts/pilots/spread.py RUN STAGE none|move|pass|both|cover [near] [rule=value ...]

move: whenever his team has the ball, the teammate runs to a free place 8 m from it (near: 5 m). pass: a hard pass whenever one is on.
cover: whenever the others have the ball, the second defender drops 6 m back towards his own goal instead of chasing it too.
If "move" wins less than "none", crowding the ball is right under these rules, and rewarding players for spreading out will not last.
"""
import json, sys, math; sys.path.insert(0,"."); import torch
import football.game as G
from pathlib import Path
from football.players import Net
run,stage,mode=Path(sys.argv[1]),sys.argv[2],sys.argv[3]; G.PHYSICS.update(json.loads((run/"rules.json").read_text()) if (run/"rules.json").exists() else G.DRIBBLING); G.PHYSICS.update({a.split("=")[0]:float(a.split("=")[1]) for a in sys.argv[4:] if "=" in a})
D="cuda:0"; net=Net.join([Net.load(run/f"seed{s}"/f"{stage}.pt",D) for s in (71,72)]).sharp(); torch.manual_seed(5)
n=int(__import__("os").environ.get("MATCHES",6000)); g=G.Game(n,2,D,seed=23); rows=torch.arange(n,device=D); goals=torch.zeros(n,2,device=D)
A8=torch.arange(8,device=D)*math.pi/4; W=torch.stack([A8.cos(),A8.sin()],1); A=torch.arange(16,device=D)*math.pi/8; R=torch.stack([A.cos(),A.sin()],1)
ring=5.0 if "near" in sys.argv else 8.0; g.now["stats"].zero_(); tried=arrived=moved=0; pend=torch.full((n,),-1,device=D); crowd=op_n=0
def clear(b,to,foes):
    line=to-b[:,None]; f=foes[:,None]-b[:,None,None]; al=((f*line[:,:,None]).sum(-1)/(line**2).sum(-1).clamp(min=1e-6)[...,None]).clamp(0,1)
    return (f-al[...,None]*line[:,:,None]).norm(dim=-1).amin(-1)
for t in range(599):
    m,k=[x.reshape(n,4).clone() for x in net(g.see().clone().reshape(2, -1, g.sees))]
    w=g.now; p,b=w["pos"],w["ball"]; gap=(p-b[:,None]).norm(dim=-1); h=w["holder"].long(); op=(w["piece"]==0)&(w["over"]==0)
    c=h.clamp(min=0); mine=op&(h>=0)&(h<2)&(gap[rows,c]<1.5); mate=1-c.clamp(max=1); foes=p[:,2:]
    u=torch.nn.functional.normalize(b-p[rows,c],dim=1); v=u[:,None]+G.PHYSICS["aim"]*W[None]; bk=(v*u[:,None]).sum(-1,keepdim=True); v=torch.nn.functional.normalize(torch.where(bk<0,v-u[:,None]*bk,v),dim=-1)
    if mode in("move","both"):
        spot=b[:,None]+R[None]*ring; ins=(spot[...,0].abs()<14)&(spot[...,1].abs()<9); off=clear(b,spot,foes); aim=(R[None]*u[:,None]).sum(-1)
        near=(spot-p[rows,mate][:,None]).norm(dim=-1); sc=torch.where(ins&(off>1.2),0.6*R[None,:,0]+0.8*aim-0.12*near,-9.); best,j=sc.max(1); go=mine&(best>-5)
        d=spot[rows,j]-p[rows,mate]; way=(torch.round(torch.atan2(d[:,1],d[:,0])/(math.pi/4)).long()%8)+1; way=torch.where(d.norm(dim=1)<0.5,0,way)
        r=go.nonzero()[:,0]; m[r,mate[r]]=way[r]; k[r,mate[r]]=0; moved+=len(r)
    if mode=="cover":
        theirs=op&(h>=2)&(gap[rows,c]<1.5); second=gap[:,:2].argmax(1); goal=torch.tensor([-15.0,0.0],device=D)
        to=torch.nn.functional.normalize(goal-b,dim=1)*6+b; d=to-p[rows,second]; way=(torch.round(torch.atan2(d[:,1],d[:,0])/(math.pi/4)).long()%8)+1; way=torch.where(d.norm(dim=1)<0.5,0,way)
        r=theirs.nonzero()[:,0]; m[r,second[r]]=way[r]; moved+=len(r)
    if mode in("pass","both"):
        to=p[rows,mate]+w["vel"][rows,mate]*0.4; line=to-b; far=line.norm(dim=1); cos=(v*(line/far.clamp(min=1e-6)[:,None])[:,None]).sum(-1); bc,j=cos.max(1)
        go=mine&(gap[rows,c]<=.9)&(w["rest"][rows,c]<=.01)&(far>4)&(far<14)&(bc>math.cos(math.radians(12)))&(clear(b,to[:,None],foes)[:,0]>1.0)
        go&=~((b[:,0]>8)&(b[:,1].abs()<4)) # close to goal: play as they like
        r=go.nonzero()[:,0]; m[r,c[r]]=j[r]+1; k[r,c[r]]=2; tried+=len(r); pend=torch.where(go,c,pend)
    g.step(m,k); w=g.now; goals[:,0]+=(w["goal"]>0); goals[:,1]+=(w["goal"]<0)
    h2=w["holder"].long(); ch=(pend>=0)&(h2>=0)&(h2!=pend); arrived+=(ch&(h2<2)).sum().item(); pend=torch.where(ch|(w["over"]>0)|(w["out"]>0),-1,pend)
    gp=(w["pos"]-w["ball"][:,None]).norm(dim=-1); o=(w["piece"]==0)&(w["over"]==0); crowd+=((gp[:,:2]<3).all(1)&o).sum().item(); op_n+=o.sum().item()
st=w["stats"].float().mean(0); d=goals[:,0]-goals[:,1]
print(f"OVER {stage} {' '.join(sys.argv[3:]):22s} won {(d>0).float().mean():.0%} lost {(d<0).float().mean():.0%} (+-1.3) | goals {goals[:,0].mean():.2f}:{goals[:,1].mean():.2f} | completed passes {st[0,3]:.2f}:{st[1,3]:.2f} | script passes {tried/n:.1f} a match, teammate got {arrived/max(tried,1):.0%} | from restarts {(st[0,5]+st[1,5]):.2f} of {(st[0,3]+st[1,3]):.2f} passes | team 0 crowds the ball {crowd/op_n:.0%}")
