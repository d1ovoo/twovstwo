import sys,json; sys.path[:0]=['scripts','scripts/pilots','.']
import torch, elo, faster
from football import game
from football.players import Net
game.PHYSICS.update(game.DRIBBLING); torch.manual_seed(8)
ai=elo.ais(); P={"Rhino":ai["Rhino"][1]}
for n in faster.SPEEDS: P[n]=[Net.load(faster.OUT/n/f"seed{s}"/"1000.pt",elo.DEV).sharp() for s in (71,72)]
fixed={k:float(v) for k,v in json.load(open('coach/elo.json'))["ratings"].items()}
N=5000
# same measurement for Rhino's two networks, against Lion and Tiger only, for everyone
R=["Lion","Tiger","Cheetah"]
sides=[(P[p][s],P[p][s],ai[r][1][k]) for p in P for s in (0,1) for r in R for k in (0,1)]
d=elo.batch(sides,N//2,seed=5200); i=0
for p in P:
    out=[]
    for s in (0,1):
        g=[]
        for r in R: g.append(("me",r,[a+b for a,b in zip(d[i],d[i+1])])); i+=2
        out.append(round(elo.fit(["me"],g,{r:fixed[r] for r in R})["me"]))
    print(f"{p:8} Elo from Lion, Tiger, Cheetah: {out} mean {sum(out)/2:.0f}",flush=True)
pairs=[("faster","same"),("fastest","same"),("faster","fastest"),("same","Rhino"),("faster","Rhino"),("fastest","Rhino")]
d=elo.batch([(P[a][s],P[a][s],P[b][k]) for a,b in pairs for s in (0,1) for k in (0,1)],N//2,seed=5300)
for n,(a,b) in enumerate(pairs):
    f=lambda q:(sum(x[0]+x[1]/2 for x in q)/sum(map(sum,q)))
    q=d[4*n:4*n+4]; w,e,l=(sum(x[j] for x in q)/sum(map(sum,q)) for j in range(3))
    print(f"{a} v {b}: won {w:.1%} drew {e:.1%} lost {l:.1%} points {f(q):.1%}; network by network (71v71,71v72,72v71,72v72):",[f"{f([x]):.1%}" for x in q],flush=True)
