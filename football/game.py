"""Thousands of football matches stepped in parallel, with precise tracking of passes and teamwork.

Units are metres and seconds. Team 0 attacks +x, team 1 attacks -x. With two per team, players 0 and 1 are team 0
and players 2 and 3 are team 1. The coach may never change anything in this file.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import warp as wp

ROOT = Path(__file__).resolve().parent.parent
wp.config.quiet = True
wp.config.kernel_cache_dir = str(ROOT / ".warp_cache")
wp.set_module_options({"enable_backward": False})

MAX_PLAYERS = 4
SUBSTEPS = 10  # physics steps in one decision
DECISION = 0.1  # seconds
MATCH = 600  # decisions, so 60 seconds
MOVES, KICKS = 9, 3  # stand + 8 directions; none, soft, hard
POKED = 8  # from this bit on, the players who only poked the ball
QUICK = 3  # a fourth choice, only with the dribbling rules: the quick move
OBS = 29
WAITS = 4  # with a wait between quick moves players also see everybody's: their own, the teammate's, the opponents' in the usual order

STATS = (
    "goals shots attempts completed intercepted restart_passes assists passes_before_goals one_twos "
    "both_chase teammate_distance attack_cover possession kicks own_goals restarts"
).split()
S = {name: k for k, name in enumerate(STATS)}
GOALS, SHOTS, ATTEMPTS, COMPLETED, INTERCEPTED, RESTART_PASSES, ASSISTS, BEFORE, ONE_TWOS = range(9)
CHASE, SPREAD, COVER, POSSESSION, KICKED, OWN, RESTARTS = range(9, 16)

# Definitions of the tracked events, see PLAN.md
CONTROL_TIME = 0.3
PASS_AIM = 2.0  # a pass must be aimed to come this close to the teammate
PASS_LENGTH = 3.0  # for the ball to travel, and for the teammate to be away when it is kicked
PASS_LIFE = 3.0
ASSIST_TIME = 5.0
ONE_TWO_TIME = 4.0
CHASE_RANGE = 3.0
COVER_BEHIND = 3.0
COVER_TIME = 1.0

# Ball out of play, as in futsal. The kinds are also what `state.out` says after a step.
KICK_IN, CORNER, GOAL_KICK, FREE_KICK = 1, 2, 3, 4
FREE_SPACE = 5.0  # opponents stay at least this far from the ball until it is kicked
GOAL_KICK_OUT = 3.0  # distance from the end line
AREA = 6.0  # a free kick is taken at least this far from the opponents' goal
SUPPORT = 5.0  # how far from the ball the taker's teammate stands
MARKING = 5.0  # how far an opponent stands from that teammate, towards the goal
TAKE_TIME = 4.0  # seconds to take a restart
IN_FLIGHT = 10  # added to the kind once the restart has been kicked, until somebody else plays the ball


@wp.struct
class World:
    half_length: float
    half_width: float
    goal_half: float
    ball_radius: float
    player_radius: float
    reach: float  # centre to centre; inside it a player can kick and slows the ball
    top_speed: float
    with_ball: float  # share of top speed near the ball
    response: float  # how quickly a player reaches the wanted velocity, 1/s
    kick_rest: float  # seconds before the same player can kick again
    soft: float
    hard: float
    carry: float  # share of the player's velocity added to a kick
    aim: float  # how much the pressed direction turns a kick away from the line through the ball
    trap: float  # how quickly a nearby ball takes the player's velocity, 1/s
    drag: float  # rolling resistance, 1/s
    run_off: float  # how far players may step over the lines
    body_bounce: float
    quick_burst: float  # speed a quick move gives the player; 0 switches that rule off
    quick_touch: float  # how much faster than the player the ball leaves
    quick_near: float  # an opponent must be this close, centre to centre; 0 if none is needed
    quick_wait: float  # seconds until the same player can make another one, 0 for no wait
    quick_dash: float  # the same limit for players without the ball, defenders above all; 0 if they can't make one
    quick_rest: float  # seconds before that player can kick again
    quick_top: float  # the fastest a quick move can make a player, 0 for no limit
    quick_own: float  # 1 if only the player who controls the ball can make one
    first_time: float  # how much of the ball's speed above a player's top speed stays in it when it is kicked; 0 is a clean strike always
    poke: float  # speed of a kick at a ball that an opponent has closer, and no quick move with it; 0 means no limit
    steer: float  # speed at which the player with the ball drags it around to the side he runs to; 0 means he has to run around it
    steer_free: float  # metres without an opponent that this takes
    per_team: int
    dt: float


PHYSICS = dict(
    goal_half=3.0, ball_radius=0.2, player_radius=0.5, reach=0.9, kick_rest=0.5, top_speed=6.0, with_ball=0.8, response=5.0,
    soft=9.0, hard=14.0, carry=0.3, aim=1.5, trap=5.0, drag=0.6, run_off=1.0, body_bounce=0.2, dt=DECISION / SUBSTEPS,
    quick_burst=0.0, quick_touch=3.0, quick_near=2.0, quick_rest=1.0, quick_top=0.0, quick_own=0.0, quick_wait=0.0, quick_dash=0.0, first_time=0.0, poke=0.0,
    steer=0.0, steer_free=2.0,
)  # fmt: skip
# The dribbling rules, an option next to the ones above: a closer first touch, a quick move every 5 seconds with or without the ball, a fast ball that is
# hard to strike first time, no more than a poke at a ball that an opponent has closer, players who need a moment to turn, faster kicks,
# and a player with time on the ball who drags it around to the side he runs to.
DRIBBLING = dict(trap=10.0, quick_burst=6.0, quick_top=4.0, quick_own=1.0, first_time=1.0, poke=3.0, response=3.0, with_ball=0.7, hard=18.0, soft=13.0,
                 steer=3.0, steer_free=2.5, quick_rest=0.5, quick_near=0.0, quick_wait=5.0, quick_dash=6.0)  # fmt: skip
PITCH = {1: (10.0, 6.5), 2: (15.0, 10.0)}  # half length and half width


@wp.struct
class State:
    ball: wp.array[wp.vec2]
    ball_vel: wp.array[wp.vec2]
    pos: wp.array2d[wp.vec2]
    vel: wp.array2d[wp.vec2]
    score: wp.array2d[int]
    clock: wp.array[int]  # decisions left
    draws: wp.array[int]
    used: wp.array[int]  # who kicked in this decision, as bits; they do not slow the ball they just kicked
    goal: wp.array[int]  # after a step: +1 team 0 scored, -1 team 1 scored
    over: wp.array[int]  # after a step: 1 goal, 2 end of the match
    out: wp.array[int]  # after a step: the kind of restart, if the ball went out
    # who has the ball
    touch: wp.array[int]
    holder: wp.array[int]  # last player in control
    near: wp.array2d[float]  # seconds alone with the ball in reach
    rest: wp.array2d[float]  # seconds until the player can kick again
    quick: wp.array2d[float]  # seconds until the player can make another quick move
    # the last restart after the ball went out
    piece: wp.array[int]  # its kind while nobody else has played the ball, 0 in open play
    wait: wp.array[float]  # seconds the taker has had
    taker: wp.array[int]
    # the pass in flight
    passer: wp.array[int]
    pass_age: wp.array[float]
    pass_start: wp.array[wp.vec2]
    pass_restart: wp.array[int]  # it was the kick of a restart
    pass_spoiled: wp.array[int]  # an opponent touched it
    # the last completed pass
    last_from: wp.array[int]
    last_to: wp.array[int]
    last_age: wp.array[float]
    chain: wp.array[int]  # completed passes in this possession
    cover: wp.array2d[float]
    # what happened during the last step, for the dashboard
    pass_done: wp.array[int]  # passer + 1, or 0
    pass_from_at: wp.array[wp.vec2]
    pass_to_at: wp.array[wp.vec2]
    goal_assisted: wp.array[int]
    stats: wp.array3d[float]  # match, team, STATS


@wp.func
def team_of(w: World, k: int) -> int:
    return k // w.per_team


@wp.func
def side_of(w: World, k: int) -> float:
    return wp.where(k // w.per_team == 0, 1.0, -1.0)


@wp.func
def mate_of(w: World, k: int) -> int:
    if w.per_team == 1:
        return -1
    return wp.where(k % 2 == 0, k + 1, k - 1)


@wp.func
def heading(move: int, side: float) -> wp.vec2:
    """Direction of a move as its own team sees it, turned into pitch directions."""
    if move <= 0:
        return wp.vec2(0.0, 0.0)
    a = float(move - 1) * 0.7853981633974483
    return wp.vec2(side * wp.cos(a), side * wp.sin(a))


@wp.func
def add(s: State, i: int, team: int, what: int, amount: float):
    s.stats[i, team, what] = s.stats[i, team, what] + amount


@wp.func
def waiting(s: State, i: int) -> bool:
    """The ball lies still for a restart, and only the taker may kick it."""
    return s.piece[i] > 0 and s.piece[i] < IN_FLIGHT


@wp.func
def barred(w: World, s: State, i: int, k: int) -> bool:
    """The taker may not play the ball again before somebody else has. In one against one there is nobody to pass to."""
    return w.per_team == 2 and s.piece[i] > IN_FLIGHT and s.taker[i] == k


# --- physics --------------------------------------------------------------------------------------------------------


@wp.func
def can_turn(w: World, s: State, i: int, k: int) -> bool:
    """Player k has the ball, with time to drag it around: nobody else is closer to it and no opponent is near him."""
    gap = wp.length(s.ball[i] - s.pos[i, k])
    for j in range(2 * w.per_team):
        if j != k and wp.length(s.ball[i] - s.pos[i, j]) < gap:
            return False
        if team_of(w, j) != team_of(w, k) and wp.length(s.pos[i, j] - s.pos[i, k]) < w.steer_free:
            return False
    return True


@wp.func
def turning(w: World, s: State, i: int, k: int, move: int) -> float:
    """Share of his speed that the player with the ball has left while it still lies behind him: he turns with it before he runs off."""
    if not can_turn(w, s, i, k):
        return 1.0
    d = s.ball[i] - s.pos[i, k]
    return 1.0 + 0.8 * wp.min(0.0, wp.dot(heading(move, side_of(w, k)), d / wp.max(wp.length(d), 1.0e-6)))


@wp.func
def move_players(w: World, s: State, i: int, move: wp.array2d[int]):
    count = 2 * w.per_team
    push = wp.zeros(shape=MAX_PLAYERS, dtype=wp.vec2)
    slow = wp.zeros(shape=MAX_PLAYERS, dtype=wp.vec2)
    for k in range(count):
        top = w.top_speed
        if wp.length(s.ball[i] - s.pos[i, k]) <= w.reach:
            top = top * w.with_ball
            if w.steer > 0.0 and s.holder[i] == k:
                top = top * turning(w, s, i, k, move[i, k])
        want = heading(move[i, k], side_of(w, k)) * top
        v = s.vel[i, k] + (want - s.vel[i, k]) * (w.response * w.dt)
        if waiting(s, i) and k == s.taker[i]:  # a restart is kicked, not dribbled
            v = wp.vec2(0.0, 0.0)
        s.vel[i, k] = v
        s.pos[i, k] = s.pos[i, k] + v * w.dt
    # All pushes are worked out from the same positions, so no player gains from being processed first.
    for a in range(count):
        for b in range(a + 1, count):
            d = s.pos[i, b] - s.pos[i, a]
            gap = wp.length(d)
            if gap < 2.0 * w.player_radius and gap > 1.0e-6:
                n = d / gap
                shove = n * (0.5 * (2.0 * w.player_radius - gap))
                push[a] = push[a] - shove
                push[b] = push[b] + shove
                closing = wp.dot(s.vel[i, b] - s.vel[i, a], n)
                if closing < 0.0:
                    slow[a] = slow[a] + n * (0.5 * closing)
                    slow[b] = slow[b] - n * (0.5 * closing)
    x = w.half_length + w.run_off
    y = w.half_width + w.run_off
    for k in range(count):
        p = s.pos[i, k] + push[k]
        v = s.vel[i, k] + slow[k]
        if wp.abs(p[0]) > x and p[0] * v[0] > 0.0:
            v = wp.vec2(0.0, v[1])
        if wp.abs(p[1]) > y and p[1] * v[1] > 0.0:
            v = wp.vec2(v[0], 0.0)
        if waiting(s, i):
            if k == s.taker[i]:
                p = s.pos[i, k]
                v = wp.vec2(0.0, 0.0)
            elif team_of(w, k) != team_of(w, s.taker[i]):
                away = p - s.ball[i]
                gap = wp.length(away)
                if gap < FREE_SPACE and gap > 1.0e-6:
                    n = away / gap
                    p = s.ball[i] + n * FREE_SPACE
                    v = v - n * wp.min(0.0, wp.dot(v, n))
        s.pos[i, k] = wp.vec2(wp.clamp(p[0], -x, x), wp.clamp(p[1], -y, y))
        s.vel[i, k] = v


@wp.func
def kick_way(w: World, line: wp.vec2, pressed: wp.vec2) -> wp.vec2:
    """Direction of a kick: from the player through the ball, turned towards the pressed direction, never backwards."""
    way = line + pressed * w.aim
    back = wp.dot(way, line)
    if back < 0.0:
        way = way - line * back
    size = wp.length(way)
    if size < 1.0e-3:
        return line
    return way / size


@wp.func
def rolls_out(w: World, ball: wp.vec2, vel: wp.vec2) -> bool:
    """Whether a ball kicked like this leaves the pitch before it stops, if nobody touches it."""
    end = ball + vel / w.drag
    return wp.abs(end[0]) > w.half_length or wp.abs(end[1]) > w.half_width


@wp.func
def quick_ready(w: World, s: State, i: int, k: int) -> bool:
    """Whether a quick move is possible now: in open play, after the wait, and as `quick_own`, `quick_dash` and `quick_near` allow."""
    if w.quick_burst <= 0.0 or waiting(s, i) or s.quick[i, k] > 1.0e-5:
        return False
    if w.quick_own > 0.0 and w.quick_dash <= 0.0 and s.holder[i] != k:
        return False
    if w.quick_near <= 0.0:
        return True
    first = (1 - team_of(w, k)) * w.per_team
    for j in range(first, first + w.per_team):
        if wp.length(s.pos[i, j] - s.pos[i, k]) <= w.quick_near:
            return True
    return False


@wp.func
def only_a_poke(w: World, s: State, i: int, k: int, gap: float) -> bool:
    """An opponent has the ball in reach and closer than player k: that player can only poke it away, not kick it properly."""
    if w.poke <= 0.0 or s.piece[i] != 0:
        return False
    for j in range(2 * w.per_team):
        if team_of(w, j) != team_of(w, k) and wp.length(s.ball[i] - s.pos[i, j]) < wp.min(gap, w.reach):
            return True
    return False


@wp.func
def kick_ball(w: World, s: State, i: int, move: wp.array2d[int], kick: wp.array2d[int]) -> int:
    """Players who asked for a kick and have the ball in reach. Returns them as bits, and those who only poked it as bits from POKED on."""
    kickers = int(0)
    pokes = int(0)
    total = wp.vec2(0.0, 0.0)
    number = float(0.0)
    for k in range(2 * w.per_team):
        s.rest[i, k] = wp.max(0.0, s.rest[i, k] - w.dt)
        s.quick[i, k] = wp.max(0.0, s.quick[i, k] - w.dt)
        allowed = not barred(w, s, i, k) and (not waiting(s, i) or k == s.taker[i])
        if kick[i, k] == QUICK and not quick_ready(w, s, i, k):
            allowed = False
        if kick[i, k] > 0 and s.rest[i, k] <= 1.0e-5 and allowed:
            d = s.ball[i] - s.pos[i, k]
            gap = wp.length(d)
            if kick[i, k] == QUICK:
                # It is a move with the ball or without it, never a way to take it from an opponent who has it closer.
                has = gap <= w.reach and gap > 1.0e-6 and (w.quick_own <= 0.0 or s.holder[i] == k) and not only_a_poke(w, s, i, k, gap)
                if not has and w.quick_dash <= 0.0:
                    continue
                # The player bursts away in the pressed direction and takes the ball along, but can't pass or shoot for a while.
                way = heading(move[i, k], side_of(w, k))
                s.vel[i, k] = s.vel[i, k] + way * w.quick_burst
                limit = wp.where(has, w.quick_top, w.quick_dash)
                if limit > 0.0:  # much help from standing, hardly any at a run
                    s.vel[i, k] = s.vel[i, k] * wp.min(1.0, limit / wp.max(wp.length(s.vel[i, k]), 1.0e-6))
                if has:
                    total = total + s.vel[i, k] + way * w.quick_touch
                    number = number + 1.0
                    kickers = kickers | (1 << k)
                s.rest[i, k] = w.quick_rest
                s.quick[i, k] = w.quick_wait
            elif gap <= w.reach and gap > 1.0e-6:
                speed = wp.where(kick[i, k] == 1, w.soft, w.hard)
                way = kick_way(w, d / gap, heading(move[i, k], side_of(w, k)))
                if w.per_team == 2 and s.piece[i] == KICK_IN and rolls_out(w, s.ball[i], way * speed):
                    # Nobody may put a kick-in straight out again: it becomes a short pass to the teammate.
                    speed = w.soft
                    way = wp.normalize(s.pos[i, mate_of(w, k)] - s.ball[i])
                poked = only_a_poke(w, s, i, k, gap)
                if poked:
                    speed = wp.min(speed, w.poke)
                if w.first_time > 0.0:
                    # A ball that comes in faster than anyone runs is hard to strike cleanly: control it first, or allow for it.
                    fast = wp.length(s.ball_vel[i])
                    struck = way * speed + s.vel[i, k] * w.carry
                    struck = struck + s.ball_vel[i] * (w.first_time * wp.max(0.0, 1.0 - w.top_speed / wp.max(fast, 1.0e-6)))
                    # Kick after kick may not add up: nothing is faster than a hard kick at full speed.
                    most = w.hard + w.carry * w.top_speed
                    total = total + struck * wp.min(1.0, most / wp.max(wp.length(struck), 1.0e-6))
                else:
                    total = total + way * speed + s.vel[i, k] * w.carry
                number = number + 1.0
                kickers = kickers | (1 << k)
                s.rest[i, k] = w.kick_rest
                if poked:
                    pokes = pokes | (1 << k)
    if number > 0.0:
        s.ball_vel[i] = total / number
    return kickers | (pokes << POKED)


@wp.func
def steered(w: World, s: State, i: int, k: int, move: int) -> wp.vec2:
    """Extra speed of the ball, seen from the player who has it: around him, towards the side he wants to run to."""
    want = heading(move, side_of(w, k))
    d = s.ball[i] - s.pos[i, k]
    gap = wp.length(d)
    if wp.length(want) < 0.5 or gap < 1.0e-6 or not can_turn(w, s, i, k):
        return wp.vec2(0.0, 0.0)
    n = d / gap
    across = wp.vec2(-n[1], n[0])
    turn = wp.dot(want, across)
    if wp.dot(want, n) < 0.0:  # more than a quarter turn to go: at full speed, to either side if it lies right behind
        turn = wp.where(turn >= 0.0, 1.0, -1.0)
    rest = 0.5 * (w.player_radius + w.ball_radius + w.reach)  # and it stays at his feet meanwhile
    return across * (turn * w.steer) + n * ((rest - gap) * 30.0 * wp.abs(turn))


@wp.func
def move_ball(w: World, s: State, i: int, used: int, move: wp.array2d[int]) -> wp.vec3i:
    """Returns the players who touched the ball (as bits), how it went out (1 sideline, 2 end line), and the goal."""
    if waiting(s, i) and (used & (1 << s.taker[i])) == 0:
        return wp.vec3i(0, 0, 0)
    b = s.ball[i]
    v = s.ball_vel[i]
    pull = wp.vec2(0.0, 0.0)
    for k in range(2 * w.per_team):
        if (used & (1 << k)) == 0 and not barred(w, s, i, k) and wp.length(b - s.pos[i, k]) <= w.reach:
            feet = s.vel[i, k]
            if w.steer > 0.0:
                feet = feet + steered(w, s, i, k, move[i, k])
            pull = pull + (feet - v) * (w.trap * w.dt)
    v = v + pull
    v = v * (1.0 - w.drag * w.dt)
    b = b + v * w.dt

    touched = int(0)
    push = wp.vec2(0.0, 0.0)
    change = wp.vec2(0.0, 0.0)
    for k in range(2 * w.per_team):
        d = b - s.pos[i, k]
        gap = wp.length(d)
        if gap < w.ball_radius + w.player_radius and gap > 1.0e-6:
            n = d / gap
            touched = touched | (1 << k)
            push = push + n * (w.ball_radius + w.player_radius - gap)
            closing = wp.dot(v - s.vel[i, k], n)
            if closing < 0.0:
                change = change - n * ((1.0 + w.body_bounce) * closing)
    b = b + push
    v = v + change

    # Out, or in the goal, once the whole ball is over the line.
    out = int(0)
    goal = int(0)
    if wp.abs(b[0]) > w.half_length + w.ball_radius:
        if wp.abs(b[1]) <= w.goal_half:
            goal = wp.where(b[0] > 0.0, 1, -1)
        else:
            out = 2
    elif wp.abs(b[1]) > w.half_width + w.ball_radius:
        out = 1
    s.ball[i] = b
    s.ball_vel[i] = v
    return wp.vec3i(touched, out, goal)


@wp.func
def nearest(s: State, i: int, spot: wp.vec2, first: int, count: int) -> int:
    best = int(first)
    for k in range(first, first + count):
        if wp.length(s.pos[i, k] - spot) < wp.length(s.pos[i, best] - spot):
            best = k
    return best


@wp.func
def stand_back(w: World, s: State, i: int, team: int, spot: wp.vec2):
    """Opponents of `team` at a goal kick: whoever is too near the ball steps back, the others stay where they are."""
    first = (1 - team) * w.per_team
    for k in range(first, first + w.per_team):
        away = s.pos[i, k] - spot
        if wp.length(away) < FREE_SPACE:
            way = wp.normalize(away)
            to = spot + way * FREE_SPACE
            if wp.abs(to[0]) > w.half_length or wp.abs(to[1]) > w.half_width:
                to = spot + wp.normalize(way - 2.0 * wp.normalize(spot)) * FREE_SPACE
            s.pos[i, k] = to
            s.vel[i, k] = wp.vec2(0.0, 0.0)


@wp.func
def defend(w: World, s: State, i: int, kind: int, taker: int, spot: wp.vec2):
    """Where the other three stand at a kick-in, corner or free kick, so that a short pass is possible but no free attack.

    The taker's teammate comes close, towards their own half. One opponent stands between the ball and the goal, the other
    between that teammate and the goal. Each opponent goes to the nearer place.
    """
    team = team_of(w, taker)
    goal = wp.vec2(side_of(w, taker) * w.half_length, 0.0)
    guard = spot + wp.normalize(goal - spot) * FREE_SPACE
    a = (1 - team) * w.per_team
    s.vel[i, a] = wp.vec2(0.0, 0.0)
    if w.per_team == 1:
        s.pos[i, a] = guard
        return
    helper = mate_of(w, taker)
    # Exactly where the ball goes from a corner kicked straight, or a kick-in turned diagonally back.
    back = wp.where(kind == CORNER, 0.707, 0.457)
    into = wp.where(kind == CORNER, 0.707, 0.889)
    mate = spot + wp.vec2(-back * side_of(w, taker), wp.where(spot[1] > 0.0, -into, into)) * SUPPORT
    mate = wp.vec2(wp.clamp(mate[0], 1.0 - w.half_length, w.half_length - 1.0), wp.clamp(mate[1], 1.0 - w.half_width, w.half_width - 1.0))
    s.pos[i, helper] = mate
    s.vel[i, helper] = wp.vec2(0.0, 0.0)
    way = goal - mate
    if wp.length(way) < 0.1:
        way = goal
    way = wp.normalize(way)
    mark = mate + way * MARKING
    for _ in range(24):  # further along, if that is too near the ball or the other defender
        if wp.length(mark - spot) < FREE_SPACE or wp.length(mark - guard) < 2.4 * w.player_radius:
            mark = mark + way * 0.5
    x = w.half_length + 0.5 * w.run_off
    mark = wp.vec2(wp.clamp(mark[0], -x, x), mark[1])
    b = a + 1
    if wp.length(s.pos[i, a] - guard) + wp.length(s.pos[i, b] - mark) > wp.length(s.pos[i, b] - guard) + wp.length(s.pos[i, a] - mark):
        a, b = b, a
    s.pos[i, a] = guard
    s.pos[i, b] = mark
    s.vel[i, a] = wp.vec2(0.0, 0.0)
    s.vel[i, b] = wp.vec2(0.0, 0.0)


@wp.func
def give(w: World, s: State, i: int, kind: int, team: int, at: wp.vec2):
    """A restart for `team`. Its nearest player stands behind the ball and has to kick it.

    Nobody needs to be told, because the positions show who has the ball.
    """
    sx = wp.where(at[0] > 0.0, 1.0, -1.0)
    sy = wp.where(at[1] > 0.0, 1.0, -1.0)
    spot = wp.vec2(wp.clamp(at[0], -w.half_length, w.half_length), sy * w.half_width)
    behind = wp.vec2(0.0, sy)
    if kind == GOAL_KICK:
        spot = wp.vec2(sx * (w.half_length - GOAL_KICK_OUT), sy * w.goal_half)
        behind = wp.vec2(sx, 0.0)
    elif kind == CORNER:
        spot = wp.vec2(sx * w.half_length, sy * w.half_width)
        behind = wp.normalize(wp.vec2(sx, sy))
    elif kind == FREE_KICK:
        forward = wp.where(team == 0, 1.0, -1.0)
        goal = wp.vec2(forward * w.half_length, 0.0)
        spot = wp.vec2(wp.clamp(at[0], -w.half_length, w.half_length), wp.clamp(at[1], -w.half_width, w.half_width))
        behind = spot - goal
        if wp.length(behind) < 0.1:
            behind = wp.vec2(-forward, 0.0)
        behind = wp.normalize(behind)
        if behind[0] * forward > -0.1:  # from the end line, straight along it would lead out
            behind = wp.normalize(wp.vec2(-0.1 * forward, behind[1]))
        if wp.length(spot - goal) < AREA:
            spot = goal + behind * AREA

    taker = nearest(s, i, spot, team * w.per_team, w.per_team)
    for k in range(2 * w.per_team):
        s.near[i, k] = 0.0
    s.pos[i, taker] = spot + behind * (w.player_radius + w.ball_radius + 0.05)
    s.vel[i, taker] = wp.vec2(0.0, 0.0)
    s.rest[i, taker] = DECISION  # what they pressed before the ball went out does not count
    if kind == GOAL_KICK:
        stand_back(w, s, i, team, spot)
    else:
        defend(w, s, i, kind, taker, spot)
    s.ball[i] = spot
    s.ball_vel[i] = wp.vec2(0.0, 0.0)
    s.used[i] = 0
    s.touch[i] = taker
    s.holder[i] = taker
    s.passer[i] = -1
    s.last_from[i] = -1
    s.last_to[i] = -1
    s.chain[i] = 0
    s.piece[i] = kind
    s.wait[i] = 0.0
    s.taker[i] = taker
    s.out[i] = kind
    add(s, i, team, RESTARTS, 1.0)


@wp.func
def ball_out(w: World, s: State, i: int, line: int):
    """The other team gets the ball: a kick-in, corner or goal kick."""
    b = s.ball[i]
    last = s.touch[i]
    for k in range(2 * w.per_team):  # dribbled out
        if s.near[i, k] >= CONTROL_TIME and wp.length(b - s.pos[i, k]) <= w.reach:
            last = k
    if last < 0:  # nobody has touched it since the start
        last = (nearest(s, i, b, 0, 2 * w.per_team) + w.per_team) % (2 * w.per_team)
    team = 1 - team_of(w, last)
    kind = int(KICK_IN)
    if line == 2:
        kind = wp.where((b[0] > 0.0) == (team == 1), GOAL_KICK, CORNER)
    give(w, s, i, kind, team, b)


@wp.func
def too_slow(w: World, s: State, i: int):
    """Four seconds are over, as in futsal: the other team gets the kick-in, a goal kick for a corner, else a free kick."""
    kind = wp.where(s.piece[i] == KICK_IN, KICK_IN, wp.where(s.piece[i] == CORNER, GOAL_KICK, FREE_KICK))
    give(w, s, i, kind, 1 - team_of(w, s.taker[i]), s.ball[i])


# --- tracking -------------------------------------------------------------------------------------------------------


@wp.func
def aim_of(w: World, s: State, i: int, k: int, may_score: bool) -> int:
    """What a kick just made by player k is: 2 a shot on target, 1 aimed at the teammate, 0 neither."""
    b = s.ball[i]
    v = s.ball_vel[i]
    mate = mate_of(w, k)
    apart = float(0.0)
    if mate >= 0:
        apart = wp.length(s.pos[i, mate] - b)
    aimed = int(0)
    for n in range(1, 21):
        t = float(n) * 0.1
        away = v * ((1.0 - wp.exp(-w.drag * t)) / w.drag)
        at = b + away
        if wp.abs(at[0]) > w.half_length:
            part = (side_of(w, k) * w.half_length - b[0]) / away[0]
            cross = b[1] + part * away[1]
            if may_score and at[0] * side_of(w, k) > 0.0 and wp.abs(cross) <= w.goal_half:
                return 2
            return aimed
        if wp.abs(at[1]) > w.half_width:
            return aimed
        if apart >= PASS_LENGTH and t <= 1.5 and wp.length(away) >= PASS_LENGTH:
            if wp.length(s.pos[i, mate] + s.vel[i, mate] * t - at) <= PASS_AIM:
                aimed = 1
    return aimed


@wp.func
def finish_pass(w: World, s: State, i: int, receiver: int):
    """The teammate has the ball under control and no opponent touched it on the way."""
    k = s.passer[i]
    team = team_of(w, k)
    if wp.length(s.ball[i] - s.pass_start[i]) < PASS_LENGTH:
        return
    if s.pass_restart[i] == 1:
        add(s, i, team, RESTART_PASSES, 1.0)
    else:
        add(s, i, team, COMPLETED, 1.0)
        s.pass_done[i] = k + 1
    if s.last_from[i] == receiver and s.last_to[i] == k and s.last_age[i] <= ONE_TWO_TIME:
        add(s, i, team, ONE_TWOS, 1.0)
    s.last_from[i] = k
    s.last_to[i] = receiver
    s.last_age[i] = 0.0
    s.chain[i] = s.chain[i] + 1
    s.pass_from_at[i] = s.pass_start[i]
    s.pass_to_at[i] = s.ball[i]


@wp.func
def track(w: World, s: State, i: int, kick: wp.array2d[int], kickers: int, pokes: int, touched: int):
    count = 2 * w.per_team
    # Control: a deliberate kick, or 0.3 s with the ball in reach and no opponent there.
    in_reach = wp.vec2i(0, 0)
    for k in range(count):
        if wp.length(s.ball[i] - s.pos[i, k]) <= w.reach:
            in_reach[team_of(w, k)] = in_reach[team_of(w, k)] + 1
    control = int(-1)
    kicker = int(-1)
    sides = wp.vec2i(0, 0)
    # The last touch belongs to a kicker before anyone else, and to the nearest if there are several.
    players = wp.where(kickers != 0, kickers, touched)
    closest = float(1.0e6)
    for k in range(count):
        team = team_of(w, k)
        gap = wp.length(s.ball[i] - s.pos[i, k])
        if (players & (1 << k)) != 0 and gap < closest:
            closest = gap
            s.touch[i] = k
        if (kickers & ~pokes & (1 << k)) != 0:  # a poke is no control
            sides[team] = 1
            kicker = k
        if wp.length(s.ball[i] - s.pos[i, k]) <= w.reach and in_reach[1 - team] == 0 and not barred(w, s, i, k):
            s.near[i, k] = s.near[i, k] + w.dt
            if s.near[i, k] >= CONTROL_TIME:
                control = k
        else:
            s.near[i, k] = 0.0
    if sides[0] + sides[1] == 2:
        kicker = -1  # both teams kicked at once
    if kicker >= 0:
        control = kicker

    # The pass in flight.
    s.pass_age[i] = s.pass_age[i] + w.dt
    s.last_age[i] = s.last_age[i] + w.dt
    k = s.passer[i]
    if k >= 0:
        team = team_of(w, k)
        for other in range(count):
            if team_of(w, other) != team and ((kickers | touched) & (1 << other)) != 0:
                s.pass_spoiled[i] = 1
        if control >= 0 and team_of(w, control) != team:
            if s.pass_restart[i] == 0:
                add(s, i, team, INTERCEPTED, 1.0)
            s.passer[i] = -1
        elif control == mate_of(w, k) and control >= 0:
            if s.pass_spoiled[i] == 0:
                finish_pass(w, s, i, control)
            s.passer[i] = -1
        elif s.pass_age[i] > PASS_LIFE:
            s.passer[i] = -1
        elif s.pass_age[i] > 0.15 and (control == k or (touched & (1 << k)) != 0):
            s.passer[i] = -1

    # A restart becomes open play when somebody else plays the ball.
    fresh = int(0)
    may_score = True
    if s.piece[i] > 0:
        t = s.taker[i]
        if s.piece[i] > IN_FLIGHT:
            if ((kickers | touched) & ~(1 << t)) != 0 or kickers != 0 or control >= 0:
                s.piece[i] = 0
        elif kicker == t:
            may_score = s.piece[i] != KICK_IN and s.piece[i] != FREE_KICK
            s.piece[i] = s.piece[i] + IN_FLIGHT
            fresh = 1

    # Possession changes hands.
    if control >= 0:
        if s.holder[i] >= 0 and team_of(w, s.holder[i]) != team_of(w, control):
            s.last_from[i] = -1
            s.last_to[i] = -1
            s.chain[i] = 0
        s.holder[i] = control

    # A new kick.
    for k in range(count):
        if (kickers & (1 << k)) != 0:
            if kick[i, k] != QUICK and (pokes & (1 << k)) == 0:
                add(s, i, team_of(w, k), KICKED, 1.0)
            s.near[i, k] = 0.0
    if kicker >= 0:
        aim = int(0)
        if kick[i, kicker] != QUICK:  # a quick move is neither a pass nor a shot
            aim = aim_of(w, s, i, kicker, may_score)
        s.passer[i] = -1
        if aim == 2:
            add(s, i, team_of(w, kicker), SHOTS, 1.0)
        if aim == 1:
            if fresh == 0:
                add(s, i, team_of(w, kicker), ATTEMPTS, 1.0)
            s.passer[i] = kicker
            s.pass_restart[i] = fresh
            s.pass_age[i] = 0.0
            s.pass_start[i] = s.ball[i]
            s.pass_spoiled[i] = 0


@wp.func
def track_goal(w: World, s: State, i: int, goal: int):
    team = wp.where(goal > 0, 0, 1)
    s.goal[i] = goal
    s.over[i] = 1
    s.score[i, team] = s.score[i, team] + 1
    add(s, i, team, GOALS, 1.0)
    scorer = s.touch[i]
    if scorer < 0 or team_of(w, scorer) != team:
        add(s, i, 1 - team, OWN, 1.0)
        return
    if s.holder[i] >= 0 and team_of(w, s.holder[i]) == team:
        add(s, i, team, BEFORE, float(s.chain[i]))
        if s.last_to[i] == scorer and s.last_age[i] <= ASSIST_TIME:
            add(s, i, team, ASSISTS, 1.0)
            s.goal_assisted[i] = 1


@wp.func
def track_shape(w: World, s: State, i: int, seconds: float):
    """Distance, chasing and covering, looked at once per call."""
    holder = s.holder[i]
    if holder >= 0:
        add(s, i, team_of(w, holder), POSSESSION, seconds)
    if w.per_team == 1:
        return
    b = s.ball[i]
    for team in range(2):
        side = wp.where(team == 0, 1.0, -1.0)
        a = 2 * team
        add(s, i, team, SPREAD, seconds * wp.length(s.pos[i, a] - s.pos[i, a + 1]))
        chasing = int(0)
        for k in range(a, a + 2):
            d = b - s.pos[i, k]
            if wp.length(d) <= CHASE_RANGE and wp.dot(d, s.vel[i, k]) > 0.0:
                chasing = chasing + 1
        if chasing == 2:
            add(s, i, team, CHASE, seconds)

        covered = False
        if holder >= 0 and team_of(w, holder) == team and b[0] * side > 0.0:
            if wp.length(b - s.pos[i, holder]) <= 2.0:
                other = s.pos[i, mate_of(w, holder)]
                home = wp.vec2(-side * w.half_length, 0.0)
                line = home - b
                along = wp.dot(other - b, line) / wp.dot(line, line)
                if along * wp.length(line) >= COVER_BEHIND and along <= 1.0:
                    covered = wp.length(b + line * along - other) <= COVER_BEHIND
        if covered:
            before = s.cover[i, team]
            s.cover[i, team] = before + seconds
            if before < COVER_TIME and before + seconds >= COVER_TIME:
                add(s, i, team, COVER, 1.0)
        else:
            s.cover[i, team] = 0.0


# --- starting -------------------------------------------------------------------------------------------------------


@wp.func
def forget(w: World, s: State, i: int):
    s.touch[i] = -1
    s.holder[i] = -1
    s.passer[i] = -1
    s.last_from[i] = -1
    s.last_to[i] = -1
    s.chain[i] = 0
    s.piece[i] = 0
    for k in range(2 * w.per_team):
        s.near[i, k] = 0.0
        s.rest[i, k] = 0.0
        s.quick[i, k] = 0.0
    s.cover[i, 0] = 0.0
    s.cover[i, 1] = 0.0


@wp.func
def crowded_start(w: World, s: State, i: int, rng: wp.uint32) -> int:
    """For practice: a player with the ball and both opponents close, and the teammate 6 to 11 m away. Returns the player with the ball."""
    k = wp.randi(rng, 0, 2 * w.per_team)
    foe = (1 - team_of(w, k)) * w.per_team
    b = s.ball[i]
    s.ball_vel[i] = wp.vec2(0.0, 0.0)
    for j in range(2 * w.per_team):
        near, far = 1.2, 3.0
        if j == k:
            near, far = 0.7, 0.7
        elif j < foe or j >= foe + w.per_team:
            near, far = 6.0, 11.0
        a = wp.randf(rng, 0.0, 2.0 * wp.pi)
        size = wp.randf(rng, near, far)
        p = b + wp.vec2(wp.cos(a), wp.sin(a)) * size
        if wp.abs(p[0]) > w.half_length or wp.abs(p[1]) > w.half_width:
            p = b - wp.vec2(wp.cos(a), wp.sin(a)) * size
        s.pos[i, j] = wp.vec2(wp.clamp(p[0], -w.half_length, w.half_length), wp.clamp(p[1], -w.half_width, w.half_width))
    return k


@wp.func
def kick_off(w: World, s: State, i: int, seed: int, scatter: float, crowd: float):
    """Ball in the middle, players at random places in their own half, one team the mirror of the other.

    With chance `scatter`, everything is placed at random instead, and a share `crowd` of those are crowded starts. Only training uses that.
    """
    s.draws[i] = s.draws[i] + 1
    rng = wp.rand_init(seed + 7919 * s.draws[i], i)
    x = w.half_length - 1.0
    y = w.half_width - 1.0
    anywhere = wp.randf(rng) < scatter
    s.ball[i] = wp.vec2(0.0, 0.0)
    s.ball_vel[i] = wp.vec2(0.0, 0.0)
    if anywhere:
        s.ball[i] = wp.vec2(wp.randf(rng, -x, x), wp.randf(rng, -y, y))
        s.ball_vel[i] = wp.vec2(wp.randf(rng, -6.0, 6.0), wp.randf(rng, -6.0, 6.0))
    for k in range(w.per_team):
        p = wp.vec2(wp.randf(rng, -x, -2.0), wp.randf(rng, -y, y))
        q = -p
        if anywhere:
            p = wp.vec2(wp.randf(rng, -x, x), wp.randf(rng, -y, y))
            q = wp.vec2(wp.randf(rng, -x, x), wp.randf(rng, -y, y))
        s.pos[i, k] = p
        s.pos[i, k + w.per_team] = q
        s.vel[i, k] = wp.vec2(0.0, 0.0)
        s.vel[i, k + w.per_team] = wp.vec2(0.0, 0.0)
    forget(w, s, i)
    if anywhere and crowd > 0.0:
        if wp.randf(rng) < crowd:
            s.holder[i] = crowded_start(w, s, i, rng)


@wp.kernel
def reset_kernel(w: World, s: State, seed: int, scatter: float, crowd: float, stagger: int):
    i = wp.tid()
    kick_off(w, s, i, seed, scatter, crowd)
    rng = wp.rand_init(seed + 13, i)
    s.clock[i] = wp.where(stagger == 1, 1 + wp.randi(rng, 0, MATCH), MATCH)
    s.score[i, 0] = 0
    s.score[i, 1] = 0


@wp.kernel
def step_kernel(
    w: World, s: State, move: wp.array2d[int], kick: wp.array2d[int], substeps: int, seed: int, scatter: float, crowd: float, tick: int, begin: int, restart: float
):  # fmt: skip
    i = wp.tid()
    s.goal[i] = 0
    s.over[i] = 0
    s.out[i] = 0
    s.pass_done[i] = 0
    s.goal_assisted[i] = 0
    if begin == 1:
        s.used[i] = 0
    for _ in range(substeps):
        if s.over[i] == 0:
            move_players(w, s, i, move)
            kicked = kick_ball(w, s, i, move, kick)
            kickers = kicked & ((1 << POKED) - 1)
            s.used[i] = s.used[i] | kickers
            what = move_ball(w, s, i, s.used[i], move)
            track(w, s, i, kick, kickers, kicked >> POKED, what[0])
            if what[2] != 0 and s.piece[i] != KICK_IN + IN_FLIGHT and s.piece[i] != FREE_KICK + IN_FLIGHT:
                track_goal(w, s, i, what[2])
            elif what[1] + wp.abs(what[2]) != 0:  # a kick-in or free kick may not go straight into the goal
                ball_out(w, s, i, wp.where(what[2] != 0, 2, what[1]))
            elif s.piece[i] > IN_FLIGHT and barred(w, s, i, s.taker[i]) and (what[0] & (1 << s.taker[i])) != 0:
                give(w, s, i, FREE_KICK, 1 - team_of(w, s.taker[i]), s.ball[i])  # touched twice
            elif waiting(s, i):
                s.wait[i] = s.wait[i] + w.dt
                if s.wait[i] > TAKE_TIME:
                    too_slow(w, s, i)
    track_shape(w, s, i, float(substeps) * w.dt)
    s.clock[i] = s.clock[i] - tick
    if s.clock[i] <= 0 and tick == 1:
        s.over[i] = 2 if s.over[i] == 0 else s.over[i]
        s.clock[i] = MATCH
        kick_off(w, s, i, seed, scatter, crowd)
    elif s.over[i] == 1:
        kick_off(w, s, i, seed, scatter, crowd)
    elif restart > 0.0:  # only in training: now and then, start again from somewhere else
        s.draws[i] = s.draws[i] + 1
        if wp.randf(wp.rand_init(seed + 7919 * s.draws[i], i)) < restart:
            s.over[i] = 2
            kick_off(w, s, i, seed, scatter, crowd)


# --- what a player sees ---------------------------------------------------------------------------------------------


@wp.kernel
def see_kernel(w: World, s: State, out: wp.array3d[float]):
    """Positions and speeds only, as if every player's team attacked to the right."""
    i, k = wp.tid()
    side = side_of(w, k)
    me = s.pos[i, k] * side
    mine = s.vel[i, k] * side
    ball = s.ball[i] * side
    rolling = s.ball_vel[i] * side
    to_ball = ball - me
    gap = wp.length(to_ball)
    way = to_ball / wp.max(gap, 1.0e-6)
    n = int(0)
    out[i, k, 0] = me[0] / w.half_length
    out[i, k, 1] = me[1] / w.half_width
    out[i, k, 2] = ball[0] / w.half_length
    out[i, k, 3] = ball[1] / w.half_width
    out[i, k, 4] = mine[0] / w.top_speed
    out[i, k, 5] = mine[1] / w.top_speed
    out[i, k, 6] = to_ball[0] / 5.0
    out[i, k, 7] = to_ball[1] / 5.0
    out[i, k, 8] = rolling[0] / 9.0
    out[i, k, 9] = rolling[1] / 9.0
    out[i, k, 10] = way[0]
    out[i, k, 11] = way[1]
    out[i, k, 12] = wp.min(gap, 3.0) / 3.0
    goal = wp.vec2(w.half_length, 0.0) - ball
    goal = goal / wp.max(wp.length(goal), 1.0e-6)
    home = wp.vec2(-w.half_length, 0.0) - ball
    home = home / wp.max(wp.length(home), 1.0e-6)
    out[i, k, 13] = goal[0]
    out[i, k, 14] = goal[1]
    out[i, k, 15] = home[0]
    out[i, k, 16] = home[1]
    for n in range(17, OBS):
        out[i, k, n] = 0.0
    mate = mate_of(w, k)
    if mate >= 0:
        d = s.pos[i, mate] * side - me
        v = s.vel[i, mate] * side
        out[i, k, 17] = d[0] / 10.0
        out[i, k, 18] = d[1] / 10.0
        out[i, k, 19] = v[0] / w.top_speed
        out[i, k, 20] = v[1] / w.top_speed
    # Opponents are ordered by who is nearer the ball, so they carry no name or number.
    first = (1 - team_of(w, k)) * w.per_team
    if w.per_team == 2:
        if wp.length(s.pos[i, first + 1] - s.ball[i]) < wp.length(s.pos[i, first] - s.ball[i]):
            first = first + 1
    for n in range(w.per_team):
        other = first
        if n == 1:
            other = mate_of(w, first)
        d = s.pos[i, other] * side - me
        v = s.vel[i, other] * side
        out[i, k, 21 + 4 * n] = d[0] / 10.0
        out[i, k, 22 + 4 * n] = d[1] / 10.0
        out[i, k, 23 + 4 * n] = v[0] / w.top_speed
        out[i, k, 24 + 4 * n] = v[1] / w.top_speed
        if w.quick_wait > 0.0:
            out[i, k, OBS + 2 + n] = s.quick[i, other] / w.quick_wait
    if w.quick_wait > 0.0:
        out[i, k, OBS] = s.quick[i, k] / w.quick_wait
        if mate >= 0:
            out[i, k, OBS + 1] = s.quick[i, mate] / w.quick_wait


class Game:
    """`matches` independent matches. All arrays in `self.now` are PyTorch views of the simulator's own memory."""

    def __init__(self, matches: int, per_team: int = 2, device: str = "cpu", seed: int = 0, scatter: float = 0.0,
                 stagger: bool = False, restart: float = 0.0, physics: dict[str, float] | None = None, crowd: float = 0.0) -> None:  # fmt: skip
        self.matches, self.per_team, self.players, self.device = matches, per_team, 2 * per_team, device
        self.seed, self.scatter, self.restart, self.crowd = seed, scatter, restart, crowd
        self.world = World()
        for name, value in (PHYSICS | (physics or {})).items():
            setattr(self.world, name, value)
        self.world.half_length, self.world.half_width = PITCH[per_team]
        self.world.per_team = per_team
        self.state = State()
        for name, var in State.vars.items():
            shape: tuple[int, ...] = (matches,)
            if var.type.ndim == 2:
                shape = (matches, 2 if name in ("score", "cover") else self.players)
            elif var.type.ndim == 3:
                shape = (matches, 2, len(STATS))
            setattr(self.state, name, wp.zeros(shape, dtype=var.type.dtype, device=device))
        self._move = wp.zeros((matches, self.players), dtype=int, device=device)
        self._kick = wp.zeros((matches, self.players), dtype=int, device=device)
        self.sees = OBS + (WAITS if self.world.quick_wait > 0.0 else 0)
        self._see = wp.zeros((matches, self.players, self.sees), dtype=float, device=device)
        self.now: dict[str, torch.Tensor] = {n: wp.to_torch(getattr(self.state, n)) for n in State.vars}
        self.move, self.kick, self.view = wp.to_torch(self._move), wp.to_torch(self._kick), wp.to_torch(self._see)
        self.reset(stagger)

    def _launch(self, kernel: Any, dim: Any, inputs: list[Any]) -> None:
        wp.launch(kernel, dim=dim, inputs=inputs, device=self.device)

    def reset(self, stagger: bool = False) -> None:
        """New matches. `stagger` starts them at different moments, so they do not all end together."""
        self.now["stats"].zero_()
        self._launch(reset_kernel, self.matches, [self.world, self.state, self.seed, self.scatter, self.crowd, int(stagger)])

    def place(self, pos: Any, ball: Any, vel: Any = 0.0, ball_vel: Any = 0.0) -> None:
        """Puts players and ball somewhere exact, for tests and the exam."""
        def fill(name: str, value: Any) -> None:
            target = self.now[name]
            target.copy_(torch.as_tensor(value, dtype=target.dtype, device=target.device).expand_as(target))
        for name in ("touch", "holder", "passer", "last_from", "last_to"):
            self.now[name].fill_(-1)
        for name in ("chain", "near", "rest", "quick", "cover", "stats", "score", "pass_age", "last_age", "piece"):
            self.now[name].zero_()
        self.now["clock"].fill_(MATCH)
        for name, value in (("pos", pos), ("vel", vel), ("ball", ball), ("ball_vel", ball_vel)):
            fill(name, value)

    def step(self, move: Any, kick: Any, substeps: int = SUBSTEPS, tick: bool = True, begin: bool = True) -> None:
        """One decision, or a piece of one: only its first piece has `begin`, only its last has `tick`.

        Moves and kicks are as each player's own team sees the pitch.
        """
        self.move.copy_(torch.as_tensor(move, device=self.move.device).expand_as(self.move))
        self.kick.copy_(torch.as_tensor(kick, device=self.kick.device).expand_as(self.kick))
        self._launch(step_kernel, self.matches,
                     [self.world, self.state, self._move, self._kick, substeps, self.seed, self.scatter, self.crowd, int(tick), int(begin), self.restart])  # fmt: skip

    def see(self) -> torch.Tensor:
        """What each player sees: matches x players x `sees`. The memory is reused, so copy it to keep it."""
        self._launch(see_kernel, (self.matches, self.players), [self.world, self.state, self._see])
        return self.view
