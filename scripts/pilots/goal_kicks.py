"""Mirror matches (as in Ranked) per AI: draws, goals, and what follows a goal kick. Also a scripted straight hard goal kick against each AI."""
import sys,math,torch; sys.path[:0]=['.','scripts']
import elo, football.game as G
G.PHYSICS.update(G.DRIBBLING); D="cuda:0"; torch.manual_seed(3)
A=elo.ais(); names=[n for n in A if n!="Turtle"]; M=500; n=len(names)*M
a=elo.stack([A[x][1][0] for x in names]); b=elo.stack([A[x][1][1] for x in names])
grp=torch.arange(n,device=D)//M
for script in (False,True):
    g=G.Game(n,2,D,seed=8); Z=lambda:torch.zeros(len(names),device=D)
    kicks,direct,soon,conceded,goals=Z(),Z(),Z(),Z(),Z()
    timer=torch.zeros(n,device=D); who=torch.zeros(n,dtype=torch.long,device=D)
    turn=torch.arange(8,device=D)*math.pi/4
    for t in range(600):
        s=g.see().clone(); m=torch.zeros(n,4,dtype=torch.long,device=D);k=m.clone()
        for net,p in ((a,[0,1]),(b,[2,3])):
            mm,kk=net(s[:,p].reshape(len(names),2*M,g.sees)); m[:,p]=mm.reshape(n,2);k[:,p]=kk.reshape(n,2)
        w=g.now
        if script: # team 0's goal kicks: a person kicks hard at the goal straight away
            on=(w["piece"]==G.GOAL_KICK)&(w["taker"]<2)&(w["used"]==0)
            idx=on.nonzero()[:,0]
            if len(idx):
                tk=w["taker"][idx].long(); pos=w["pos"][idx,tk]; line=torch.nn.functional.normalize(w["ball"][idx]-pos,dim=-1)
                aim=torch.nn.functional.normalize(torch.tensor([15.,0.],device=D)-w["ball"][idx],dim=-1)
                from football.players import steer
                m[idx,tk]=steer(line,aim); k[idx,tk]=2
        g.step(m,k); w=g.now
        goal=w["goal"]; goals.index_add_(0,grp,(goal!=0).float())
        mine=torch.where(who==0,goal==1,goal==-1)&(timer>0); yours=(goal!=0)&~mine&(timer>0)
        soon.index_add_(0,grp,mine.float()); conceded.index_add_(0,grp,yours.float())
        direct.index_add_(0,grp,(mine&(timer>50-25)).float())
        timer=torch.where(goal!=0,0,(timer-1).clamp(min=0))
        new=(w["out"]==G.GOAL_KICK); 
        if script: new=new&(w["taker"]<2)
        kicks.index_add_(0,grp,new.float()); timer=torch.where(w["out"]>0,0,timer); timer=torch.where(new,50,timer); who=torch.where(new,(w["taker"]//2).long(),who)
    sc=g.now["score"].reshape(-1,M,2); 
    print("scripted hard goal kick by team 0" if script else "normal play")
    for i,x in enumerate(names):
        print(f"{x:8} draws {(sc[i,:,0]==sc[i,:,1]).float().mean():.0%} 0:0 {(sc[i].sum(-1)==0).float().mean():.0%} goals {goals[i]/M:.2f} goalkicks {kicks[i]/M:.2f}  goal within 2.5s {direct[i]/kicks[i].clamp(min=1):.0%} within 5s {soon[i]/kicks[i].clamp(min=1):.0%} conceded {conceded[i]/kicks[i].clamp(min=1):.0%}")
