"""Draw the successor's authored cue sheet alongside measured incoming motion."""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from tools.ffmpeg_ops import _resolve_title_font


def cue_sheet(match, width):
    events = match['events']
    timing = match['rhythm']
    labels = []
    for event, beat in zip(events, timing['beats'], strict=True):
        roles = ' → '.join(str(event[k]) for k in ('actor', 'target') if event.get(k))
        response = event.get('response_kind') or beat['activity']
        labels.append((f"{beat['start']:g}–{beat['end']:g}s   {roles}   {response}", event['action']))
    text_sample = ''.join(text for row in labels for text in row)
    font = ImageFont.truetype(_resolve_title_font(text_sample), 19)
    rows = []
    for heading, action in labels:
        # The prompt retains the full text. Fit the caption to a single row.
        for text in (heading, action):
            text = ' '.join(text.split())
            if font.getlength(text) > width-32:
                lo, hi = 0, len(text)
                while lo < hi:
                    mid = (lo+hi+1)//2
                    if font.getlength(text[:mid]+'…') <= width-32:
                        lo = mid
                    else:
                        hi = mid-1
                text = text[:lo]+'…'
            rows.append(text)
    entities = list(dict.fromkeys(name for event in events for key in ('actor','target')
                                  if (name := event.get(key))))
    lanes = {name: 45+index*24 for index,name in enumerate(entities)}
    event_top = 62+len(lanes)*24
    image = Image.new('RGB', (width, event_top+len(events)*82), '#171d21')
    draw = ImageDraw.Draw(image)
    draw.text((14,4), 'Next shot  |  cause and response over time', font=font, fill='white')
    def time_x(t):
        return 190+round(t/timing['duration']*(width-210))
    for name,y in lanes.items():
        draw.text((14,y-13), name, font=font, fill='white')
        draw.line((190,y,width-20,y),fill='#48535c')
    for event, beat in zip(events,timing['beats'],strict=True):
        actor, target = lanes.get(event.get('actor')), lanes.get(event.get('target'))
        if actor is None:
            continue
        draw.line((time_x(beat['start']),actor,time_x(beat['end']),actor),fill='#79dbcf',width=4)
        if beat['effect'] is not None and target is not None and event.get('reaction_at_seconds') is not None:
            a, b = time_x(beat['effect']), time_x(event['reaction_at_seconds'])
            draw.line((a,actor,b,target),fill='#ffbe66',width=3)
            draw.ellipse((b-4,target-4,b+4,target+4), fill='white')
    for i, (event, beat) in enumerate(zip(events, timing['beats'], strict=True)):
        y = event_top+82*i
        draw.text((14,y), rows[2*i], font=font, fill='#79dbcf')
        draw.text((14,y+24), rows[2*i+1], font=font, fill='#f1f3f5')
        def x(t):
            return 16+round(t/timing['duration']*(width-32))
        draw.line((16,y+60,width-16,y+60), fill='#48535c', width=2)
        draw.line((x(beat['start']),y+60,x(beat['end']),y+60), fill='#79dbcf', width=5)
        for t,color in ((beat['effect'],'#ffbe66'),(event.get('reaction_at_seconds'),'white')):
            if t is not None:
                draw.line((x(t),y+53,x(t),y+67), fill=color, width=3)
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
