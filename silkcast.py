"""Silkcast: point, click and web your real Mac windows away with one hand.

1. Point             your index fingertip moves the cursor, with a red sight
2. Pinch             touch index to thumb: clicks, and locks red corners on that window
3. Fist, then open   a fine black web spreads over the selected window and holds on
4. Close your fist   the web pulls it down and the window minimises to the Dock
Changed your mind?   Drop your hand out of view: the web lets go, the window stays.
Bring one back:      point at the Dock. The sight locks onto the nearest icon; pinch to open.
                     The window that opens is selected, ready to web again.

These are real clicks: a pinch on a link or button presses it.
    python silkcast.py            minimise
    python silkcast.py --close    really close (press the red button)
    python silkcast.py --camera 1 use another camera (0 may be your iPhone)
A test web appears for 3 seconds at the start, so you know the drawing works.
Stop with Ctrl+C in Terminal. The Terminal running this can be clicked but not webbed.
"""
import math
import os
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np

os.environ.setdefault('GLOG_minloglevel', '2')     # quieter tracker messages

HERE = Path(__file__).resolve().parent
MODEL_NAME = 'hand_landmarker.task'
MODEL_URL = ('https://storage.googleapis.com/mediapipe-models/hand_landmarker/'
             'hand_landmarker/float16/1/hand_landmarker.task')

# Things to play with
STRAND_GAP = 6.0       # distance between spiral strands: lower = denser web
VEIL = 0.30            # how much the window pales behind the silk, 0 to 1
SILK = (0.02, 0.02, 0.03)     # black. Red, green, blue from 0 to 1
EDGE = (1.0, 1.0, 1.0)        # faint light beside each thread, for dark windows
RED = (1.0, 0.13, 0.10)
SHOOT_TIME = 0.16      # thread reaches the window
SPREAD_TIME = 0.45     # web opens over it
COLLAPSE_TIME = 0.45
FIST_HOLD = 0.20       # how long a fist must last before it counts
PINCH_HOLD = 0.10      # how long a pinch must last before it clicks
PINCH_ON, PINCH_OFF = 0.36, 0.48   # thumb-index gap, relative to hand size
STEADY = 0.18          # lower = steadier cursor, higher = quicker
# Part of the camera picture that maps to the whole screen: left, right, top, bottom
REGION = (0.15, 0.85, 0.08, 0.64)


# Hands ------------------------------------------------------------------------
def pose(p):
    """p: 21x2 pixel points. Compares distances, so the hand can tilt any way."""
    def reach(i):
        return np.linalg.norm(p[i]-p[0])
    tips = (8, 12, 16, 20)
    if all(reach(t) < reach(t-2) for t in tips):
        return 'fist'
    if sum(reach(t) > 1.15*reach(t-2) for t in tips) >= 3:
        return 'open'
    return 'other'


def pinch_gap(p):
    return np.linalg.norm(p[4]-p[8])/max(np.linalg.norm(p[9]-p[0]), 1.0)


def pointing(p):
    return np.linalg.norm(p[8]-p[0]) > 1.10*np.linalg.norm(p[6]-p[0])


class Web:
    def __init__(self, window, hub, now):
        self.window = window
        self.rect = window['rect']
        x, y, w, h = self.rect
        # Keep the hub off the very edge, stored as a fraction so it follows resizing.
        self.hub_at = (min(.8, max(.2, (hub[0]-x)/w)), min(.8, max(.2, (hub[1]-y)/h)))
        self.born = now
        self.ended = None
        self.pulled = False    # True: window is going away. False: web just lets go.
        self.dock = None       # where a pulled web slides to
        self.seed = int(np.random.randint(1 << 30))
        self.silk, self.silk_size = None, None

    @property
    def hub(self):
        x, y, w, h = self.rect
        return np.array([x+self.hub_at[0]*w, y+self.hub_at[1]*h])

    def end(self, now, pulled, dock=None):
        self.ended, self.pulled, self.dock = now, pulled, dock

    def spread(self, now):
        k = min(1.0, max(0.0, (now-self.born-SHOOT_TIME)/SPREAD_TIME))
        k = 1-(1-k)**3
        if self.ended is not None and self.pulled:
            k *= 1-min(1.0, (now-self.ended)/COLLAPSE_TIME)**2
        return k

    def alpha(self, now):
        if self.ended is None:
            return 1.0
        return max(0.0, 1-(now-self.ended)/COLLAPSE_TIME)


class Caster:
    """All decisions. Knows nothing about the camera or macOS, so it can be tested."""

    def __init__(self, sw, sh, usable=None):
        self.sw, self.sh = sw, sh
        self.usable = usable or (0, 0, sw, sh)   # screen without menu bar and Dock
        self.webs = []
        self.selected = None     # window chosen by the last click
        self.picked_at = None
        self.cursor = None
        self.web = None          # the one being held
        self.shape = None        # None while no hand is in view
        self.seen = -9.0
        self.fist_since = self.pinch_since = None
        self.armed = False
        self.clicked = True      # a pinch must start from open fingers
        self.dock = []           # icons: {'index', 'name', 'rect'}
        self.icon = None         # the icon the sight is locked onto
        self.opening = None      # (name, windows already there, give up at)

    def window_at(self, at, windows):
        """Topmost window at a point. windows must be ordered front to back."""
        ux, uy, uw, uh = self.usable
        if not (ux <= at[0] <= ux+uw and uy <= at[1] <= uy+uh):
            return None
        for win in windows:
            x, y, w, h = win['rect']
            if x <= at[0] <= x+w and y <= at[1] <= y+h:
                return None if win['protected'] else win
        return None

    def icon_at(self, at):
        """Nearest Dock icon while the cursor is over the Dock, wherever it sits."""
        if not self.dock:
            return None
        boxes = np.array([icon['rect'] for icon in self.dock])
        low = boxes[:, :2].min(axis=0)-14
        high = (boxes[:, :2]+boxes[:, 2:]).max(axis=0)+14
        # Reach right to the screen edge behind the Dock.
        if boxes[:, 2].sum() and high[0]-low[0] > high[1]-low[1]:
            high[1] = max(high[1], self.sh)
        elif low[0] < self.sw/2:
            low[0] = 0
        else:
            high[0] = max(high[0], self.sw)
        if (at < low).any() or (at > high).any():
            return None
        gaps = np.linalg.norm(boxes[:, :2]+boxes[:, 2:]/2-at, axis=1)
        best = self.dock[int(gaps.argmin())]
        if self.icon:                    # stay put near the line between two icons
            for icon, gap in zip(self.dock, gaps):
                if (icon['index'], icon['name']) == (self.icon['index'], self.icon['name']) \
                        and gap < gaps.min()+8:
                    return icon
        return best

    def _follow_opening(self, windows, now):
        """Select the window that a Dock pinch brought up."""
        name, before, until = self.opening
        found = next((win for win in windows if win['id'] not in before), None)
        if found is None and windows and windows[0]['app'] == name:
            found = windows[0]           # it was open already and came to the front
        if found and not found['protected']:
            self.selected, self.opening = found, None
            x, y, w, h = found['rect']
            self.picked_at = np.array([x+w/2, y+h*0.45])
        elif found or now > until:
            self.opening = None

    def _move(self, tip, cam_w, cam_h):
        left, right, top, bottom = REGION
        at = np.array([min(1, max(0, (tip[0]/cam_w-left)/(right-left)))*(self.sw-1),
                       min(1, max(0, (tip[1]/cam_h-top)/(bottom-top)))*(self.sh-1)])
        if self.cursor is None:
            self.cursor = at
        # Steady for small movements, quick for big ones.
        far = np.linalg.norm(at-self.cursor)/self.sw
        self.cursor = self.cursor+min(0.75, STEADY+4*far)*(at-self.cursor)

    def update(self, p, cam_w, cam_h, windows, now):
        """p: hand points or None. Returns actions: ('move', xy), ('click', xy), ('away', window)."""
        actions = []
        by_id = {win['id']: win for win in windows}
        if self.selected:
            self.selected = by_id.get(self.selected['id'])
        if self.opening:
            self._follow_opening(windows, now)
        for web in self.webs:
            if web.ended is None:
                if web.window['id'] in by_id:
                    web.window = by_id[web.window['id']]
                    web.rect = web.window['rect']
                else:
                    web.end(now, pulled=False)
        if self.web and self.web.ended is not None:
            self.web = None
        if p is not None:
            self.seen = now
            self._gestures(p, cam_w, cam_h, windows, now, actions)
        elif now-self.seen > 0.5:        # long enough to be a real exit, not blur
            if self.web:
                self.web.end(now, pulled=False)
                self.web = None
            self.icon = None
            self.shape = self.cursor = self.fist_since = self.pinch_since = None
            self.armed, self.clicked = False, True
        self.webs = [web for web in self.webs if web.alpha(now) > 0]
        return actions

    def _gestures(self, p, cam_w, cam_h, windows, now, actions):
        self.shape = pose(p)
        if self.shape == 'fist':
            self.pinch_since, self.clicked, self.icon = None, True, None
            if self.fist_since is None:
                self.fist_since = now
            if now-self.fist_since >= FIST_HOLD:
                if self.web:
                    self.web.end(now, pulled=True, dock=np.array([self.sw/2, self.sh]))
                    actions.append(('away', self.web.window))
                    self.web = self.selected = None
                self.armed = self.selected is not None
            return
        self.fist_since = None
        if self.armed or self.web:       # hand is busy with a web, so leave the mouse alone
            self.pinch_since, self.clicked = None, True
            if self.armed and self.shape == 'open':
                self.armed = False
                self.web = Web(self.selected, self.picked_at, now)
                self.webs.append(self.web)
            return
        gap = pinch_gap(p)
        if gap > PINCH_OFF:
            self.pinch_since, self.clicked = None, False
            if pointing(p):
                self._move(p[8], cam_w, cam_h)
                self.icon = self.icon_at(self.cursor)
                actions.append(('move', middle(self.icon) if self.icon else tuple(self.cursor)))
        elif gap < PINCH_ON and not self.clicked and self.cursor is not None:
            # The cursor stays frozen during a pinch, so the click lands where you aimed.
            if self.pinch_since is None:
                self.pinch_since = now
            if now-self.pinch_since >= PINCH_HOLD:
                self.clicked = True
                if self.icon:
                    actions.append(('dock', self.icon))
                    self.selected = None
                    self.opening = (self.icon['name'], set(by['id'] for by in windows), now+3)
                    return
                actions.append(('click', tuple(self.cursor)))
                self.selected = self.window_at(self.cursor, windows)
                self.picked_at = self.cursor.copy()

    def shapes(self, now):
        """What to draw, back to front. Every shape is (kind, data, width, alpha, color):
        'fill' rect, 'lines' list of point lists, 'dots' list of (x, y, radius), 'ring' (x, y, radius)."""
        out = []
        if self.selected and not self.web:
            out += brackets(self.selected['rect'], self.armed, now)
        for web in self.webs:
            out += web_shapes(web, now)
        if self.cursor is not None:
            if self.web:
                out += tether(self.cursor, self.web, now)
            else:
                at = middle(self.icon) if self.icon else self.cursor
                if self.icon:
                    out += brackets(self.icon['rect'], self.pinch_since is not None, now)
                out += sight(at, self.pinch_since, self.armed, now)
        return out


def middle(icon):
    x, y, w, h = icon['rect']
    return (x+w/2, y+h/2)


def sight(at, pinched, armed, now):
    """Red target. Tightens and turns while pinching, pulses when loaded."""
    x, y = float(at[0]), float(at[1])
    k = 0.0 if pinched is None else min(1.0, (now-pinched)/PINCH_HOLD)
    big = 25-10*k+(3*math.sin(now*10) if armed else 0)
    turn = k*math.pi/4
    ticks = []
    for i in range(4):
        dx, dy = math.cos(turn+i*math.pi/2), math.sin(turn+i*math.pi/2)
        ticks.append([(x+dx*big*0.62, y+dy*big*0.62), (x+dx*big*1.42, y+dy*big*1.42)])
    return [('ring', (x, y, big), 1.6, 0.95, RED),
            ('ring', (x, y, big*0.42), 1.0, 0.7, RED),
            ('lines', ticks, 1.6, 0.95, RED),
            ('dots', [(x, y, 2.4+1.4*k)], 0, 1.0, RED)]


def brackets(rect, armed, now):
    """Red lock-on corners around the selected window."""
    x, y, w, h = rect
    gap = 5+(3*math.sin(now*10) if armed else 0)
    x, y, w, h = x-gap, y-gap, w+2*gap, h+2*gap
    n = min(46, w/4, h/4)
    corners = [[(cx+sx*n, cy), (cx, cy), (cx, cy+sy*n)]
               for cx, sx in ((x, 1), (x+w, -1)) for cy, sy in ((y, 1), (y+h, -1))]
    return [('lines', corners, 3.4 if armed else 2.2, 0.95, RED)]


def tether(hand, web, now):
    """A few fine strands from your hand to the web, slightly slack."""
    k = min(1.0, (now-web.born)/SHOOT_TIME)
    end = hand+(web.hub-hand)*k
    d = end-hand
    side = np.array([-d[1], d[0]])/max(np.linalg.norm(d), 1)
    u = np.linspace(0, 1, 15)[:, None]
    strands = []
    for i in range(4):
        twist = np.sin(u*9+i*1.6+now*2)*3.2*np.sin(u*math.pi)
        sag = np.sin(u*math.pi)*np.array([0, 0.035*np.linalg.norm(d)*(0.6+0.25*i)])
        strands.append(hand+d*u+side*twist+sag)
    return [('lines', strands, 0.9, 0.9, SILK)]


def spin(w, h, hub, seed):
    """Builds one web the way an orb spider does: frame, uneven spokes, then a
    single long spiral that sags between spokes. Points are relative to the hub."""
    rng = np.random.default_rng(seed)
    hub = np.array(hub, float)
    # Frame: corners plus a point or two per edge, joined by threads that bow inwards.
    corners = np.array([(0, 0), (w, 0), (w, h), (0, h)], float)
    anchors = []
    for i in range(4):
        a, b = corners[i], corners[(i+1) % 4]
        anchors.append(a)
        for t in ((0.5,) if np.linalg.norm(b-a) < 420 else (0.35, 0.7)):
            anchors.append(a+(b-a)*(t+rng.uniform(-0.08, 0.08)))
    anchors = np.array(anchors)-hub
    frame, edge = [], []
    for i in range(len(anchors)):
        a, b = anchors[i], anchors[(i+1) % len(anchors)]
        u = np.linspace(0, 1, 25)[:, None]
        mid = (a+b)/2
        bow = a+(b-a)*u-mid*rng.uniform(0.10, 0.17)*4*u*(1-u)
        frame += [bow, bow+rng.normal(0, 0.35, bow.shape)]     # doubled silk
        edge.append(bow[:-1])
    edge = np.concatenate(edge)
    ang = np.arctan2(edge[:, 1], edge[:, 0])
    order = np.argsort(ang)
    ang, far = ang[order], np.linalg.norm(edge[order], axis=1)
    # Spokes: uneven spacing, always ending on the frame.
    n = int(np.clip(math.sqrt(w*h)/21, 22, 36))
    theta = (np.arange(n)+rng.uniform(-0.27, 0.27, n))*math.tau/n-math.pi
    reach = np.interp(theta, ang, far, period=math.tau)
    way = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    spokes = [np.array([[0, 0], way[i]*reach[i]*0.5+rng.normal(0, 1.2, 2), way[i]*reach[i]])
              for i in range(n)]
    # Spiral: round near the middle, following the frame further out.
    turns = int(np.clip(np.median(reach)/STRAND_GAP, 12, 46))
    even = np.minimum(np.median(reach), 1.25*reach)
    spiral = {0: [], 1: [], 2: []}      # by how the light catches the strand
    beads = []
    last, run, shade = None, [], 0
    total = turns*n
    for j in range(total+1):
        i = j % n
        f = 0.13+0.83*(j/total)+rng.normal(0, 0.13*0.83/turns)
        blend = 0.25+0.75*f
        q = way[i]*f*(blend*reach[i]+(1-blend)*even[i])
        if last is not None:
            chord = np.linalg.norm(q-last)
            mid = (q+last)/2
            mid = mid*(1-0.05*chord/max(np.linalg.norm(mid), 1))+np.array([0, 0.045*chord])
            if rng.random() < 0.022:                          # a broken strand
                if len(run) > 1:
                    spiral[shade].append(np.array(run))
                run = [q]
            else:
                if i % 5 == 0:                                # light changes along the thread
                    spiral[shade].append(np.array(run))
                    run, shade = [last], int(rng.integers(0, 3))
                run += [mid, q]
                if rng.random() < 0.12:
                    beads.append((*(last+(q-last)*rng.uniform(.2, .8)), rng.uniform(.5, 1.25)))
        else:
            run = [q]
        last = q
    spiral[shade].append(np.array(run))
    # Hub: a small, messy knot of silk with a clear gap around it.
    knot = []
    core = 0.075*np.median(reach)
    for f in (0.25, 0.45, 0.65, 0.85, 1.0):
        loop = way*(core*f*rng.uniform(0.82, 1.15, n))[:, None]
        knot.append(np.concatenate([loop, loop[:1]]))
    return {'frame': frame, 'spokes': spokes, 'knot': knot, 'spiral': spiral,
            'beads': np.array(beads), 'size': max(w, h)}


def web_shapes(web, now):
    k, a = web.spread(now), web.alpha(now)
    if k <= 0.01:
        return []
    x, y, w, h = web.rect
    hub = web.hub
    if web.silk_size != (w, h):
        web.silk = spin(w, h, hub-(x, y), web.seed)
        web.silk_size = (w, h)
    silk = web.silk
    age = now-web.born-SHOOT_TIME-SPREAD_TIME*0.7
    wobble = math.exp(-3.2*age)*math.sin(age*21)*0.030 if age > 0 else 0.0
    slide = np.zeros(2)
    if web.ended is not None and web.dock is not None:
        slide = (web.dock-hub)*min(1.0, (now-web.ended)/COLLAPSE_TIME)**2

    def place(q):
        """Opens, wobbles on landing, then drifts as if there were a light breeze."""
        q = np.asarray(q, float)
        part = np.linalg.norm(q, axis=1, keepdims=True)/silk['size']
        loose = np.clip(part*(1-part)*4, 0, 1)                # edges are held, middle moves
        breeze = np.stack([np.sin(now*1.7+q[:, 1]*0.011), np.cos(now*1.3+q[:, 0]*0.009)], 1)
        return hub+q*(k*(1+wobble*loose))+breeze*1.5*loose*k+slide

    def lines(group):
        return [place(q) for q in group if len(q) > 1]

    out = [('fill', web.rect, 0, VEIL*k*a, (0.93, 0.94, 0.96))] if not slide.any() else []
    for shade, alpha in ((0, 0.62), (1, 0.80), (2, 1.0)):
        out.append(('lines', lines(silk['spiral'][shade]), 0.6, alpha*a, SILK))
    out += [('lines', lines(silk['spokes']), 0.85, 0.95*a, SILK),
            ('lines', lines(silk['knot']), 0.6, 0.9*a, SILK),
            ('lines', lines(silk['frame']), 1.1, 1.0*a, SILK)]
    if k > 0.8 and len(silk['beads']):
        at = place(silk['beads'][:, :2])
        out.append(('dots', [(*q, size) for q, size in zip(at, silk['beads'][:, 2])],
                    0, 0.95*a*(k-0.8)/0.2, (1.0, 1.0, 1.0)))
    return out


def describe(caster):
    name = caster.selected['app'] if caster.selected else None
    if caster.shape is None:
        return 'no hand in view'
    if caster.web:
        return f"web on {caster.web.window['app']}: close your fist to send it away"
    if caster.armed:
        return f'loaded: open your hand to web {name}'
    if caster.icon:
        return f"Dock: {caster.icon['name']} (pinch to open)"
    if name:
        return f'selected {name}: make a fist, then open it'
    if caster.shape == 'fist':
        return 'fist, but no window selected: point and pinch one first'
    return 'pointing: pinch index and thumb to select a window'


def check_permission():
    """In the background: macOS may hold this up with a permission pop-up."""
    def work():
        ok = False
        try:
            r = subprocess.run(
                ['osascript', '-e', 'tell application "System Events" to get UI elements enabled'],
                capture_output=True, text=True, timeout=60)
            ok = r.stdout.strip() == 'true'
        except subprocess.TimeoutExpired:
            pass
        print('Window and mouse control: allowed' if ok else
              'Window control: BLOCKED. In System Settings > Privacy & Security, turn on Terminal\n'
              '  under Accessibility, and System Events for Terminal under Automation.\n'
              '  Until then webs appear, but clicks and windows may not respond.', flush=True)
    threading.Thread(target=work, daemon=True).start()


# macOS ------------------------------------------------------------------------
SCRIPT = '''
on run argv
  set thePid to (item 1 of argv) as integer
  set {wx, wy, ww, wh} to {(item 2 of argv) as integer, (item 3 of argv) as integer, (item 4 of argv) as integer, (item 5 of argv) as integer}
  set theMode to item 6 of argv
  tell application "System Events"
    set p to first process whose unix id is thePid
    repeat with i from 1 to (count windows of p)
      set win to window i of p
      set {px, py} to position of win
      set {sx, sy} to size of win
      if (px - wx) ^ 2 < 40 and (py - wy) ^ 2 < 40 and (sx - ww) ^ 2 < 40 and (sy - wh) ^ 2 < 40 then
        if theMode is "close" then
          click (first button of win whose subrole is "AXCloseButton")
        else
          set value of attribute "AXMinimized" of win to true
        end if
        return "ok"
      end if
    end repeat
  end tell
  return "window not found"
end run
'''


def send_away(window, mode):
    """Runs in the background, so the animation never waits for it."""
    def work():
        args = [str(int(round(v))) for v in (window['pid'], *window['rect'])]
        try:
            r = subprocess.run(['osascript', '-e', SCRIPT, *args, mode],
                               capture_output=True, text=True, timeout=10)
            problem = r.stderr.strip() or (r.stdout.strip() if r.stdout.strip() != 'ok' else '')
        except subprocess.TimeoutExpired:
            problem = 'it did not answer in time'
        print(f"{window['app']}: " + (f'could not {mode} ({problem})' if problem else f'{mode}d'))
    threading.Thread(target=work, daemon=True).start()


DOCK_LIST = '''
tell application "System Events" to tell list 1 of process "Dock"
  set ps to position of every UI element
  set ss to size of every UI element
  set ns to name of every UI element
  set rs to subrole of every UI element
end tell
set out to ""
repeat with i from 1 to count ps
  set {px, py} to item i of ps
  set {sx, sy} to item i of ss
  set out to out & i & tab & (px as integer) & tab & (py as integer) & tab & (sx as integer) & tab & (sy as integer) & tab & (item i of rs) & tab & (item i of ns) & linefeed
end repeat
return out
'''
DOCK_OPEN = '''
on run argv
  set i to (item 1 of argv) as integer
  set wanted to item 2 of argv
  tell application "System Events" to tell list 1 of process "Dock"
    set icon to missing value
    if i <= (count UI elements) then
      if name of UI element i is wanted then set icon to UI element i
    end if
    if icon is missing value then set icon to first UI element whose name is wanted
    perform action "AXPress" of icon
  end tell
end run
'''


def read_dock(text, sw, sh):
    icons = []
    for line in text.splitlines():
        part = line.split('\t', 6)
        if len(part) < 7 or 'Separator' in part[5] or part[6] in ('', 'missing value'):
            continue
        x, y, w, h = (float(v) for v in part[1:5])
        on_screen = 0 <= x+w/2 <= sw and 0 <= y+h/2 <= sh      # a hidden Dock sits outside
        if on_screen and w >= 8 and h >= 8:
            icons.append({'index': int(part[0]), 'name': part[6], 'rect': (x, y, w, h)})
    return icons


class DockWatcher:
    """Keeps the list of Dock icons fresh in the background, faster when you are near."""

    def __init__(self, sw, sh):
        self.sw, self.sh = sw, sh
        self.icons, self.near = [], threading.Event()
        threading.Thread(target=self._work, daemon=True).start()

    def watch(self, cursor):
        close = cursor is not None and (cursor[1] > self.sh-140 or cursor[0] < 140
                                        or cursor[0] > self.sw-140)
        self.near.set() if close else self.near.clear()

    def _work(self):
        told = False
        while True:
            try:
                r = subprocess.run(['osascript', '-e', DOCK_LIST], capture_output=True,
                                   text=True, timeout=60)
                if r.returncode == 0:
                    self.icons = read_dock(r.stdout, self.sw, self.sh)
                elif not told:
                    told = True
                    print('Dock: could not read the icons, so pinches there are plain clicks '
                          f'({r.stderr.strip()})', flush=True)
            except subprocess.TimeoutExpired:
                pass
            if self.near.is_set():
                time.sleep(0.4)
            else:
                self.near.wait(5)


def open_icon(Quartz, icon):
    def work():
        try:
            r = subprocess.run(['osascript', '-e', DOCK_OPEN, str(icon['index']), icon['name']],
                               capture_output=True, text=True, timeout=10)
            problem = r.stderr.strip()
        except subprocess.TimeoutExpired:
            problem = 'no answer in time'
        if problem:
            mouse(Quartz, 'click', middle(icon))
        print(f"{icon['name']}: "+(f'clicked instead ({problem})' if problem else 'opened'),
              flush=True)
    threading.Thread(target=work, daemon=True).start()


def mouse(Quartz, kind, at):
    def post(event, clicks=0):
        e = Quartz.CGEventCreateMouseEvent(None, event, (float(at[0]), float(at[1])),
                                           Quartz.kCGMouseButtonLeft)
        if clicks:
            Quartz.CGEventSetIntegerValueField(e, Quartz.kCGMouseEventClickState, clicks)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, e)
    if kind == 'move':
        post(Quartz.kCGEventMouseMoved)
    else:
        post(Quartz.kCGEventLeftMouseDown, 1)
        time.sleep(0.02)
        post(Quartz.kCGEventLeftMouseUp, 1)


def ancestors():
    """This process and its parents, so we never close our own Terminal."""
    found, pid = set(), os.getpid()
    while pid > 1 and pid not in found:
        found.add(pid)
        r = subprocess.run(['ps', '-o', 'ppid=', '-p', str(pid)], capture_output=True, text=True)
        pid = int(r.stdout.strip() or 0)
    return found


def list_windows(Quartz, own):
    options = Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements
    out = []
    for info in Quartz.CGWindowListCopyWindowInfo(options, Quartz.kCGNullWindowID) or []:
        b = info['kCGWindowBounds']
        if info.get('kCGWindowLayer', 0) != 0 or info.get('kCGWindowAlpha', 1) == 0:
            continue
        if b['Width'] < 150 or b['Height'] < 100:
            continue
        pid = int(info['kCGWindowOwnerPID'])
        out.append({'id': int(info['kCGWindowNumber']), 'pid': pid,
                    'app': str(info.get('kCGWindowOwnerName', 'Window')),
                    'rect': tuple(float(b[k]) for k in ('X', 'Y', 'Width', 'Height')),
                    'protected': pid in own})
    return out


def make_overlay(AppKit):
    """A see-through, click-through layer over the main display."""
    class SilkcastView(AppKit.NSView):
        def isFlipped(self):           # y runs down, like window positions
            return True

        def drawRect_(self, _):
            nudge = AppKit.NSAffineTransform.transform()
            nudge.translateXBy_yBy_(0.8, 1.2)
            for kind, data, width, alpha, color in getattr(self, 'shapes', []):
                path = AppKit.NSBezierPath.bezierPath()
                if kind == 'fill':
                    x, y, w, h = data
                    path.appendBezierPathWithRoundedRect_xRadius_yRadius_(
                        ((x, y), (w, h)), 10.0, 10.0)
                elif kind == 'lines':
                    for line in data:
                        line = np.asarray(line, float).tolist()
                        path.moveToPoint_(line[0])
                        for q in line[1:]:
                            path.lineToPoint_(q)
                else:
                    for x, y, size in ([data] if kind == 'ring' else data):
                        path.appendBezierPathWithOvalInRect_(
                            ((float(x-size), float(y-size)), (float(size*2), float(size*2))))
                if kind in ('fill', 'dots'):
                    paint(*color, alpha).setFill()
                    path.fill()
                    continue
                path.setLineWidth_(width)
                path.setLineJoinStyle_(1)
                # A faint light edge beside each thread keeps black silk visible on dark windows.
                shadow = path.copy()
                shadow.transformUsingAffineTransform_(nudge)
                paint(*EDGE, alpha*0.30).setStroke()
                shadow.stroke()
                paint(*color, alpha).setStroke()
                path.stroke()

    def paint(r, g, b, a):
        return AppKit.NSColor.colorWithSRGBRed_green_blue_alpha_(r, g, b, a)

    screen = AppKit.NSScreen.screens()[0].frame()
    window = AppKit.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
        screen, AppKit.NSWindowStyleMaskBorderless, AppKit.NSBackingStoreBuffered, False)
    window.setReleasedWhenClosed_(False)
    window.setOpaque_(False)
    window.setBackgroundColor_(AppKit.NSColor.clearColor())
    window.setHasShadow_(False)
    window.setIgnoresMouseEvents_(True)
    window.setLevel_(AppKit.NSScreenSaverWindowLevel)
    window.setCollectionBehavior_(AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces
                                  | AppKit.NSWindowCollectionBehaviorFullScreenAuxiliary
                                  | AppKit.NSWindowCollectionBehaviorStationary)
    view = SilkcastView.alloc().initWithFrame_(((0, 0), (screen.size.width, screen.size.height)))
    view.shapes = []
    window.setContentView_(view)
    window.orderFrontRegardless()
    sw, sh = float(screen.size.width), float(screen.size.height)
    free = AppKit.NSScreen.screens()[0].visibleFrame()     # measured from the bottom
    usable = (float(free.origin.x), sh-float(free.origin.y+free.size.height),
              float(free.size.width), float(free.size.height))
    return window, view, sw, sh, usable


def find_model():
    for folder in (HERE, Path.home()/'ceiling-reader'):
        if (folder/MODEL_NAME).exists():
            return folder/MODEL_NAME
    print('Downloading hand-tracking model...')
    target = HERE/MODEL_NAME
    temporary = target.with_suffix('.download')
    try:
        urllib.request.urlretrieve(MODEL_URL, temporary)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def main():
    if sys.platform != 'darwin':
        raise SystemExit('Silkcast controls macOS windows, so it only runs on a Mac.')
    import AppKit
    import Quartz
    import cv2
    import mediapipe as mp
    import objc

    mode = 'close' if '--close' in sys.argv[1:] else 'minimise'
    index = int(sys.argv[sys.argv.index('--camera')+1]) if '--camera' in sys.argv else 0
    check_permission()
    vision = mp.tasks.vision
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(find_model()),
                                          delegate=mp.tasks.BaseOptions.Delegate.CPU),
        running_mode=vision.RunningMode.VIDEO, num_hands=1,
        min_hand_detection_confidence=0.6, min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6)
    camera = cv2.VideoCapture(index)
    if not camera.isOpened():
        raise SystemExit('Camera unavailable. Check Camera access for Terminal in '
                         'System Settings > Privacy & Security.')
    app = AppKit.NSApplication.sharedApplication()
    app.setActivationPolicy_(AppKit.NSApplicationActivationPolicyAccessory)
    app.finishLaunching()
    overlay, view, sw, sh, usable = make_overlay(AppKit)
    caster, own = Caster(sw, sh, usable), ancestors()
    dock = DockWatcher(sw, sh)
    windows, polled, stamp = [], 0.0, -1
    start = time.monotonic()
    print(__doc__)
    print(f'Mode: {mode}   Camera: {index}   Screen: {sw:.0f} x {sh:.0f}', flush=True)
    demo = Web({'id': -1, 'rect': (sw*.2, sh*.15, sw*.6, sh*.7)}, (sw/2, sh/2), time.monotonic())
    said, said_at, dark = '', 0.0, False
    try:
        with vision.HandLandmarker.create_from_options(options) as tracker:
            while True:
                with objc.autorelease_pool():
                    ok, frame = camera.read()
                    if not ok:
                        raise RuntimeError('Camera stopped providing frames.')
                    frame = cv2.flip(frame, 1)
                    h, w = frame.shape[:2]
                    now = time.monotonic()
                    stamp = max(stamp+1, int(now*1000))
                    result = tracker.detect_for_video(
                        mp.Image(image_format=mp.ImageFormat.SRGB,
                                 data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), stamp)
                    hand = None
                    if result.hand_landmarks:
                        hand = np.array([(q.x*w, q.y*h) for q in result.hand_landmarks[0]])
                    if now-polled > 0.1:
                        windows, polled = list_windows(Quartz, own), now
                    caster.dock = dock.icons
                    for kind, what in caster.update(hand, w, h, windows, now):
                        if kind == 'away':
                            send_away(what, mode)
                        elif kind == 'dock':
                            open_icon(Quartz, what)
                        else:
                            mouse(Quartz, kind, what)
                    if demo and demo.ended is None and now-demo.born > 3:
                        demo.end(now, pulled=True)
                    if demo and demo.alpha(now) <= 0:
                        demo = None
                    dock.watch(caster.cursor)
                    view.shapes = caster.shapes(now)+(web_shapes(demo, now) if demo else [])
                    status = describe(caster)
                    if status != said and now-said_at > 0.3:
                        print('>', status, flush=True)
                        said, said_at = status, now
                    if not dark and now-start > 4 and frame.mean() < 8:
                        dark = True
                        print('The camera picture is black. Try --camera 1, and check that the '
                              'lens is uncovered.', flush=True)
                    view.setNeedsDisplay_(True)
                    while True:
                        event = app.nextEventMatchingMask_untilDate_inMode_dequeue_(
                            AppKit.NSEventMaskAny, None, AppKit.NSDefaultRunLoopMode, True)
                        if event is None:
                            break
                        app.sendEvent_(event)
                    view.displayIfNeeded()
                    # Without this, macOS can hold back everything we drew.
                    Quartz.CATransaction.flush()
                    AppKit.NSRunLoop.currentRunLoop().runMode_beforeDate_(
                        AppKit.NSDefaultRunLoopMode,
                        AppKit.NSDate.dateWithTimeIntervalSinceNow_(0.001))
    except KeyboardInterrupt:
        print('Stopped.')
    finally:
        overlay.orderOut_(None)
        camera.release()


if __name__ == '__main__':
    main()
