"""Compares runs in one picture: python bars.py out.png title "Label=a.json" ...   (json files made by check.py, last stage)"""
import json, sys
sys.path.insert(0, ".")
from PIL import Image, ImageDraw
from football.picture import INK, PAPER, font, save
out, title, *items = sys.argv[1:]
rows = [(i.split("=")[0], list(json.load(open(i.split("=")[1])).values())[-1]) for i in items]
measures = (("Goals", "per match, both teams", lambda r: 2 * r["goals_per_match"]), ("Passes in open play", "completed per match, both teams", lambda r: 2 * r["passes_per_match"]),
            ("Both chase the ball", "share of the time", lambda r: r["both_chase_share"]), ("Wins against the bot", "share of matches", lambda r: r["bot"]))
colours = ("#9aa7a0", "#257de0", "#f47230", "#00b894")
k, W, H = 2, 1000, 90 + len(measures) * (44 + 30 * len(rows))
im = Image.new("RGB", (W * k, H * k), PAPER); d = ImageDraw.Draw(im); y = 22
d.text((28 * k, y * k), title, fill=INK, font=font(26 * k, True)); y = 78
for name, note, get in measures:
    values = [get(r) for _, r in rows]; share = "share" in note; top = 1.0 if share else max(max(values), 1e-6)
    d.text((28 * k, y * k), name, fill=INK, font=font(18 * k, True)); w = d.textlength(name, font=font(18 * k, True))
    d.text((28 * k + w + 10 * k, (y + 2) * k), note, fill="#56635c", font=font(15 * k)); y += 30
    for (label, _), v, c in zip(rows, values, colours):
        d.text((250 * k, (y + 12) * k), label, fill=INK, font=font(15 * k), anchor="rm")
        length = 640 * v / top; d.rectangle([262 * k, (y + 2) * k, (262 + max(length, 2)) * k, (y + 22) * k], fill=c)
        d.text(((270 + length) * k, (y + 12) * k), f"{v:.0%}" if share else f"{v:.2f}", fill=INK, font=font(15 * k, True), anchor="lm"); y += 30
    y += 14
save(im.resize((W, H), Image.LANCZOS), out)
