-- The Elo of the average visitor, from the finished matches in the Supabase project `twovstwo`. Copy the result into coach/human.json, then run scripts/site.py.
-- Names, ratings and own shares come from coach/elo.json: update them here after a release.
-- Only Solo and Ranked matches under the current rules where the teammate is the same AI as the rivals: own_share was measured for that case only.
-- With a much stronger teammate (Kraken against Turtle) the formula is far off.
-- People are taken as spread around the average (mu) by sd, so somebody who plays 40 matches does not count 40 times.
-- Visitors are counted anew each day, so one person on two days is two people here.
with ai(name,elo,own) as (values ('Kraken',3496,0.44),('Hydra',3345,0.46),('Griffin',3252,0.5),('Rhino',2954,0.47),('Lion',2859,0.35),('Tiger',2724,0.37),('Cheetah',2619,0.36),('Panther',2194,0.51),
  ('Shark',1647,0.63),('Bear',1497,0.49),('Viper',1360,0.61),('Lynx',1271,0.37),('Rabbit',1000,0.47),('Duck',846,0.31),('Turtle',708,0.42),('Snail',386,0.77)),
t as (select v.visitor, a.elo, a.own, case n.data->>'result' when 'won' then 1.0 when 'drew' then 0.5 else 0.0 end s
  from private.events n join private.views v on v.id = n.view
  cross join lateral (select data from private.events p where p.view = n.view and p.name = 'play' and p.id < n.id order by p.id desc limit 1) p
  join ai a on a.name = n.data->>'them' and a.name = p.data->>'us'
  where n.name = 'end' and n.data->>'mode' in ('solo','ranked') and p.data->>'rules' = 'quick'),
c as (select visitor, own, elo, count(*)::float8 n, sum(s)::float8 s from t group by 1,2,3),
l as materialized (select visitor, r, exp(greatest(-300, sum(-s*ln(1+exp(-x)) - (n-s)*ln(1+exp(x))))) lik
  from (select visitor, r, n, s, (own*(r-elo)*ln(10)/400)::float8 x from c, generate_series(-1500,3500,100) r) q group by 1,2),
w0 as (select mu, sd, r, exp(greatest(-300, -0.5*((r-mu)::float8/sd)^2)) p from generate_series(0,1600,25) mu, unnest(array[50,150,250,350,450,600,800]) sd, generate_series(-1500,3500,100) r),
w as materialized (select mu, sd, r, p/sum(p) over (partition by mu,sd) p from w0),
pp as (select mu, sd, visitor, ln(sum(lik*p)) lp from l join w using (r) group by 1,2,3),
tot as (select mu, sd, sum(lp) lp from pp group by 1,2),
z as (select mu, sd, exp(greatest(-300, lp - max(lp) over ())) p from tot),
q as (select mu, sum(p)/sum(sum(p)) over () p from z group by 1),
cu as (select mu, p, sum(p) over (order by mu) c from q)
select round(sum(mu*p)) rating, min(mu) filter (where c >= 0.05) low, min(mu) filter (where c >= 0.95) high,
  (select count(*) from t) matches, (select count(distinct visitor) from t) people from cu;
