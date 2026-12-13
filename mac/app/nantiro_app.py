#!/usr/bin/env python3
"""NANTIRO // ternary neural terminal.

A full-screen terminal chat for Microsoft BitNet b1.58 2B4T on a Mac. The model runs in our C engine (mac/bitnet) in a separate
process; this process only draws the screen, so the animations do not slow the answers down.
Needs Python 3.8 or newer (standard library only). Started by mac/chat.sh.

    bash mac/chat.sh                  start (intro + chat)
    bash mac/chat.sh --no-intro       skip the intro
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import random
import re
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENGINE = ROOT.parent / 'bitnet'
DRAFTS = None
MODEL = Path(os.environ.get('BITNET_MODEL', str(ROOT.parent.parent / 'model' / 'bitnet2b.ntb')))
LOGDIR = Path(tempfile.gettempdir()) / 'nantiro-bitnet'
LOGFILE = LOGDIR / 'engine.log'
VERSION = '1.0'

# =============================================================================== engine process

STATS = re.compile(r'\n?\[(\d+) tokens, ([\d.]+) tok/s, first token ([\d.]+) ms\]\s*\n\s*You: $', re.S)


def engine_main(conn, opts):
    """Child process: runs the C engine in chat mode and relays its streamed answer. Never writes to the terminal."""
    import codecs
    LOGDIR.mkdir(parents=True, exist_ok=True)
    log = open(LOGFILE, 'a', buffering=1)
    os.dup2(log.fileno(), 2)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    print(f'\n===== engine start {time.strftime("%Y-%m-%d %H:%M:%S")} =====', file=sys.stderr)
    try:
        conn.send(('stage', 'core'))
        cmd = [str(ENGINE), '--model', str(MODEL), '--chat', '--max-tokens', str(opts['max_tokens'])]
        if opts.get('threads'):
            cmd += ['--threads', str(opts['threads'])]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0)
        fd = proc.stdout.fileno()
        banner = b''
        t0 = time.time()
        while not banner.endswith(b'You: '):
            if time.time() - t0 > 30 or proc.poll() is not None:
                raise RuntimeError('engine did not start: ' + banner.decode('utf-8', 'replace')[-300:])
            r, _, _ = select.select([fd], [], [], 0.5)
            if r:
                c = os.read(fd, 4096)
                if not c:
                    raise RuntimeError('engine closed: ' + banner.decode('utf-8', 'replace')[-300:])
                banner += c
        text = banner.decode('utf-8', 'replace')
        print(text, file=sys.stderr)
        m = re.search(r'kernel ([\w-]+), (\d+) threads, drafts (\d+)', text)
        kernel, threads, drafts = (m.group(1), int(m.group(2)), int(m.group(3))) if m else ('?', 4, 1)
        conn.send(('ready', dict(params=2412820480, backend=f'Nantiro C engine · {kernel} kernels · {threads} threads · exact',
                                 context=4096, threads=threads, drafts=drafts)))
    except Exception as error:
        conn.send(('fatal', f'{type(error).__name__}: {error}'))
        return

    while True:
        try:
            msg = conn.recv()
        except EOFError:
            break
        kind = msg[0]
        if kind == 'quit':
            break
        if kind != 'ask':
            continue
        question = ' '.join(msg[1].split())
        try:
            t0 = time.time()
            proc.stdin.write(question.encode('utf-8') + b'\n'); proc.stdin.flush()
            dec = codecs.getincrementaldecoder('utf-8')('replace')
            raw, sent, started = '', 0, False
            while True:
                r, _, _ = select.select([fd], [], [], 60)
                if not r:
                    raise RuntimeError('engine timed out')
                c = os.read(fd, 4096)
                if not c:
                    raise RuntimeError('engine stopped')
                raw += dec.decode(c)
                if not started:
                    if raw.lstrip().startswith('(question too long)') and raw.endswith('You: '):
                        raise RuntimeError('that message is too long; please make it shorter')
                    i = raw.find('2B4T: ')
                    if i < 0:
                        continue
                    raw = raw[i + len('2B4T: '):]
                    started = True
                m = STATS.search(raw)
                if m:
                    answer = raw[:m.start()]
                    if len(answer) > sent:
                        conn.send(('piece', answer[sent:]))
                    n, tps, first_ms = int(m.group(1)), float(m.group(2)), float(m.group(3))
                    secs = time.time() - t0
                    conn.send(('done', dict(answer=answer, generated_tokens=n, prompt_tokens=None, seconds=secs,
                                            tokens_per_second=n / secs if secs else None,
                                            prefill_seconds=first_ms / 1000, decode_seconds=n / tps if tps else None,
                                            decode_tokens_per_second=tps, stop_reason='eos')))
                    break
                cut = raw.rfind('\n[')                  # hold back a possible start of the speed line
                safe = len(raw) if cut < 0 else cut
                safe = min(safe, max(0, len(raw) - 2))
                if safe > sent:
                    conn.send(('piece', raw[sent:safe]))
                    sent = safe
        except Exception as error:
            conn.send(('error', f'{type(error).__name__}: {error}'))
    try:
        proc.stdin.write(b'/exit\n'); proc.stdin.flush(); proc.wait(2)
    except Exception:
        proc.kill()


# =============================================================================== colour

def _supports_truecolor():
    ct = os.environ.get('COLORTERM', '').lower()
    if ct in ('truecolor', '24bit'):
        return True
    return os.environ.get('TERM_PROGRAM', '') in ('iTerm.app', 'WezTerm', 'vscode', 'ghostty', 'Hyper', 'Tabby', 'WarpTerminal')


TRUECOLOR = _supports_truecolor()


def _to256(c):
    r, g, b = c
    if abs(r - g) < 10 and abs(g - b) < 10:
        if r < 8:
            return 16
        if r > 248:
            return 231
        return 232 + min(23, round((r - 8) / 247 * 24))
    q = lambda v: 0 if v < 48 else 1 if v < 115 else (v - 35) // 40
    return 16 + 36 * q(r) + 6 * q(g) + q(b)


def sgr_fg(c):
    return f'38;2;{c[0]};{c[1]};{c[2]}' if TRUECOLOR else f'38;5;{_to256(c)}'


def sgr_bg(c):
    return f'48;2;{c[0]};{c[1]};{c[2]}' if TRUECOLOR else f'48;5;{_to256(c)}'


# Palette: only black, white and green.
GREEN = (0, 255, 102)          # phosphor green
GREEN2 = (0, 196, 80)
GREEN3 = (0, 132, 54)
CYAN = GREEN                   # role names kept: primary accent
MAG = (255, 255, 255)          # secondary accent -> white
VIO = GREEN3
ACID = GREEN
AMBER = (255, 255, 255)        # notices -> white
RED = (255, 255, 255)          # errors -> white (with a ⨯ mark)
TEXT = (238, 238, 238)
SOFT = (176, 236, 196)
DIM = (0, 104, 44)
DIM2 = (0, 48, 22)
BAR = (0, 10, 4)
BAR2 = (0, 22, 9)
WHITE = (255, 255, 255)
CODE_BG = (0, 20, 8)


def mix(a, b, t):
    t = 0.0 if t < 0 else 1.0 if t > 1 else t
    return (int(a[0] + (b[0] - a[0]) * t), int(a[1] + (b[1] - a[1]) * t), int(a[2] + (b[2] - a[2]) * t))


def scale(c, k):
    return (min(255, int(c[0] * k)), min(255, int(c[1] * k)), min(255, int(c[2] * k)))


def neon(t):
    """Cyclic green shimmer: deep green -> phosphor green -> pale green -> phosphor green."""
    t %= 1.0
    if t < 0.5:
        return mix(GREEN3, GREEN, t * 2)
    if t < 0.75:
        return mix(GREEN, (190, 255, 210), (t - 0.5) * 4)
    return mix((190, 255, 210), GREEN3, (t - 0.75) * 4)


# =============================================================================== text width

def cwidth(ch):
    o = ord(ch)
    if o < 0x300:
        return 1 if o >= 32 else 0
    if unicodedata.combining(ch) or unicodedata.category(ch) in ('Mn', 'Me', 'Cf'):
        return 0
    return 2 if unicodedata.east_asian_width(ch) in ('W', 'F') else 1


def clusters(s):
    """Split into (grapheme-ish cluster, width) pairs."""
    out = []
    for ch in s:
        w = cwidth(ch)
        if w == 0 and out:
            g, gw = out[-1]
            out[-1] = (g + ch, gw)
        elif w == 0:
            continue
        else:
            out.append((ch, w))
    return out


def swidth(s):
    return sum(w for _, w in clusters(s))


def wrap(text, width):
    """Word-wrap by display width; keeps explicit newlines."""
    lines = []
    for para in text.split('\n'):
        if not para:
            lines.append('')
            continue
        cur, cw = '', 0
        for word in re.split(r'(\s+)', para):
            if not word:
                continue
            ww = swidth(word)
            if cw + ww <= width:
                cur += word
                cw += ww
                continue
            if word.isspace():
                lines.append(cur)
                cur, cw = '', 0
                continue
            if cur:
                lines.append(cur.rstrip())
                cur, cw = '', 0
            while ww > width:   # very long word
                part, pw = '', 0
                for g, gw in clusters(word):
                    if pw + gw > width:
                        break
                    part += g
                    pw += gw
                lines.append(part)
                word = word[len(part):]
                ww = swidth(word)
            cur, cw = word, ww
        lines.append(cur.rstrip())
    return lines


# =============================================================================== screen buffer

class Screen:
    BLANK = (' ', None, None, 0)

    def __init__(self, w=None, h=None, out=None):
        self.out = out
        self.fixed = (w, h) if w else None
        self.resize()

    def resize(self):
        if self.fixed:
            self.w, self.h = self.fixed
        else:
            sz = shutil.get_terminal_size((100, 32))
            self.w, self.h = max(20, sz.columns), max(8, sz.lines)
        self.cells = [[self.BLANK] * self.w for _ in range(self.h)]
        self.prev = None

    def clear(self):
        for row in self.cells:
            row[:] = [self.BLANK] * self.w

    def put(self, x, y, text, fg=None, bg=None, attr=0):
        """Write text; returns x after the text. attr: 1 bold, 2 dim."""
        if y < 0 or y >= self.h:
            return x + swidth(text)
        row = self.cells[y]
        for g, w in clusters(text):
            if x >= self.w:
                break
            if x >= 0:
                if w == 2:
                    if x + 1 >= self.w:
                        break
                    row[x] = (g, fg, bg, attr)
                    row[x + 1] = ('', fg, bg, attr)
                else:
                    row[x] = (g, fg, bg, attr)
            x += w
        return x

    def cell(self, x, y, ch, fg=None, bg=None, attr=0):
        if 0 <= x < self.w and 0 <= y < self.h:
            self.cells[y][x] = (ch, fg, bg, attr)

    def fill(self, x, y, w, ch=' ', fg=None, bg=None):
        for i in range(max(0, x), min(self.w, x + w)):
            if 0 <= y < self.h:
                self.cells[y][i] = (ch, fg, bg, 0)

    def get(self, x, y):
        if 0 <= x < self.w and 0 <= y < self.h:
            return self.cells[y][x]
        return self.BLANK

    def render(self):
        parts = []
        cur = None
        full = self.prev is None or len(self.prev) != self.h or len(self.prev[0]) != self.w
        if full:
            parts.append('\x1b[0m\x1b[2J')
        for y in range(self.h):
            row = self.cells[y]
            prow = None if full else self.prev[y]
            x = 0
            while x < self.w:
                if prow is not None and row[x] == prow[x]:
                    x += 1
                    continue
                parts.append(f'\x1b[{y + 1};{x + 1}H')
                while x < self.w and (prow is None or row[x] != prow[x] or (row[x][0] == '' )):
                    ch, fg, bg, attr = row[x]
                    if ch == '':
                        x += 1
                        continue
                    st = (fg, bg, attr)
                    if st != cur:
                        codes = ['0']
                        if attr & 1:
                            codes.append('1')
                        if attr & 2:
                            codes.append('2')
                        if fg:
                            codes.append(sgr_fg(fg))
                        if bg:
                            codes.append(sgr_bg(bg))
                        parts.append('\x1b[' + ';'.join(codes) + 'm')
                        cur = st
                    parts.append(ch)
                    x += 1
                    if x < self.w and row[x][0] == '':
                        x += 1
        self.prev = [list(r) for r in self.cells]
        if parts and self.out is not None:
            data = ''.join(parts).encode('utf-8', 'replace')
            fd = self.out
            while data:
                try:
                    n = os.write(fd, data)
                    data = data[n:]
                except BlockingIOError:
                    time.sleep(0.001)
        return parts

    def to_html(self, title='frame'):
        def css(c):
            return f'rgb({c[0]},{c[1]},{c[2]})'
        rows = []
        for row in self.cells:
            spans = []
            for ch, fg, bg, attr in row:
                if ch == '':
                    continue
                st = f'color:{css(fg) if fg else "#cfd8e3"};' + (f'background:{css(bg)};' if bg else '') + \
                     ('font-weight:700;' if attr & 1 else '') + ('opacity:.65;' if attr & 2 else '')
                c = ch.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
                spans.append(f'<span style="{st}">{c}</span>')
            rows.append(''.join(spans))
        return ('<!doctype html><meta charset="utf-8"><title>' + title + '</title>'
                '<body style="margin:0;background:#04060a"><pre style="margin:16px;font:13px/1.18 Menlo,'
                'SFMono-Regular,Consolas,monospace;letter-spacing:0;background:#04060a;color:#cfd8e3">'
                + '\n'.join(rows) + '</pre>')


# =============================================================================== art

FONT = {
    'N': ['█   █', '██  █', '█ █ █', '█  ██', '█   █'],
    'A': [' ███ ', '█   █', '█████', '█   █', '█   █'],
    'T': ['█████', '  █  ', '  █  ', '  █  ', '  █  '],
    'I': ['███', ' █ ', ' █ ', ' █ ', '███'],
    'R': ['████ ', '█   █', '████ ', '█  █ ', '█   █'],
    'O': [' ███ ', '█   █', '█   █', '█   █', ' ███ '],
    ' ': ['  ', '  ', '  ', '  ', '  '],
}
TITLE = 'NANTIRO'
GLYPHS = '+0−·:/\\|<>[]{}=*#%&$@¦╳▚▞░▒'
RAIN = '+0−+0−·:'


def title_cells():
    """Big italic block title: list of (dx, dy) pixels and letter index; 2 columns per pixel."""
    pts = []
    x = 0
    for li, ch in enumerate(TITLE):
        rows = FONT[ch]
        for r, line in enumerate(rows):
            slant = (4 - r) // 2       # subtle cyber italic
            for c, v in enumerate(line):
                if v == '█':
                    pts.append((x + c * 2 + slant, r, li))
        x += len(rows[0]) * 2 + 2
    width = x - 2 + 2
    return pts, width


def load_logo(max_rows):
    try:
        data = json.loads((ROOT / 'terminal_logo_pixels.json').read_text())
    except (OSError, ValueError):
        return None
    for key in ('56', '48', '40', '32'):
        grid = data.get(key)
        if grid and len(grid) // 2 <= max_rows:
            return grid
    return None


def gray(code):
    if code == 16:
        return 0.0
    if code == 231:
        return 1.0
    if 232 <= code <= 255:
        return (code - 232) / 23.0
    return 0.6


# =============================================================================== app

class App:
    def __init__(self, args, screen, conn, clock=time.monotonic, interactive=True):
        self.a = args
        self.s = screen
        self.conn = conn
        self.clock = clock
        self.interactive = interactive
        self.t0 = clock()
        self.mode = 'intro'
        self.stages = {'core': None}
        self.ready = None
        self.fatal = None
        self.log = []                  # list of dict entries
        self.input = ''
        self.cur = 0
        self.history = []
        self.hpos = None
        self.scroll = 0
        self.busy = False
        self.pending = ''
        self.max_tokens = args.max_tokens
        self.stats = dict(replies=0, tokens=0, gen=[], peak=0.0)
        self.rain = None
        self.transition = None
        self.exit_t = None
        self.notice = None
        self.paste = None
        self.active = dict(kind='bot', full='', shown=0.0, done=True)
        self.dirty = True
        self._wrap_cache = {}
        random.seed(7)

    # ------------------------------------------------------------------ time
    def now(self):
        return self.clock() - self.t0

    # ------------------------------------------------------------------ engine messages
    def poll_engine(self):
        got = False
        while self.conn is not None and self.conn.poll():
            try:
                msg = self.conn.recv()
            except EOFError:
                self.fatal = self.fatal or f'The model process stopped. See {LOGFILE}.'
                self.conn = None
                break
            got = True
            kind = msg[0]
            if kind == 'stage':
                order = ['core']
                idx = order.index(msg[1])
                for k in order[:idx]:
                    if self.stages[k] is None or self.stages[k] == 'run':
                        self.stages[k] = 'ok'
                self.stages[msg[1]] = 'run'
            elif kind == 'ready':
                self.ready = msg[1]
                self.ready['at'] = self.now()
                for k in self.stages:
                    if self.stages[k] == 'run':
                        self.stages[k] = 'ok'
            elif kind == 'fatal':
                self.fatal = msg[1]
            elif kind == 'piece':
                self.pending += msg[1]
                e = self.active
                e['full'] = self.pending
                if e.get('first') is None:
                    e['first'] = self.now()
            elif kind == 'done':
                r = msg[1]
                e = self.active
                e['full'] = r['answer']
                e['stats'] = r
                e['done'] = True
                self.busy = False
                self.stats['replies'] += 1
                self.stats['tokens'] += r['generated_tokens']
                g = r.get('decode_tokens_per_second')
                if g and r['generated_tokens'] >= 4:
                    self.stats['gen'].append(g)
                    self.stats['peak'] = max(self.stats['peak'], g)
            elif kind == 'error':
                e = self.active
                e['done'] = True
                e['error'] = msg[1]
                e['full'] = e.get('full', '')
                self.busy = False
        return got

    # ------------------------------------------------------------------ chat log
    def sys_line(self, text, color=AMBER):
        self.log.append(dict(kind='sys', text=text, color=color))
        self.scroll = 0
        self._wrap_cache.clear()

    def submit(self):
        text = self.input.strip()
        self.input, self.cur, self.hpos = '', 0, None
        if not text:
            return
        if not self.history or self.history[-1] != text:
            self.history.append(text)
        if text.startswith('/'):
            return self.command(text)
        if self.busy or not self.ready or self.conn is None:
            self.sys_line('Still answering… one message at a time.' if self.busy else 'Model is not ready yet.')
            return
        self.log.append(dict(kind='user', text=text))
        self.active = dict(kind='bot', full='', shown=0.0, done=False, start=self.now(), first=None)
        self.log.append(self.active)
        self.pending = ''
        self.busy = True
        self.scroll = 0
        self.conn.send(('ask', text, self.max_tokens))

    def command(self, text):
        cmd, *rest = text.split()
        cmd = cmd.lower()
        if cmd in ('/exit', '/quit', '/q'):
            self.begin_exit()
        elif cmd == '/clear':
            self.log.clear()
            self._wrap_cache.clear()
            self.scroll = 0
        elif cmd == '/help':
            for line in ('COMMANDS',
                         '  /stats          session speed and token totals',
                         '  /about          model and engine details',
                         '  /clear          clear the screen',
                         '  /exit           close (also Ctrl+D)',
                         'KEYS  ↑/↓ history · ←/→ edit · PgUp/PgDn scroll · Ctrl+U clear line'):
                self.sys_line(line, SOFT if line.startswith(' ') else CYAN)
        elif cmd == '/stats':
            g = self.stats['gen']
            avg = sum(g) / len(g) if g else 0
            self.sys_line(f'SESSION  {self.stats["replies"]} replies · {self.stats["tokens"]} tokens · '
                          f'generation avg {avg:.0f} tok/s · peak {self.stats["peak"]:.0f} tok/s', CYAN)
        elif cmd == '/about':
            r = self.ready or {}
            self.sys_line(f'MICROSOFT BITNET b1.58 2B4T  {r.get("params", 0) / 1e9:.2f}B parameters · ternary (−1, 0, +1) core · '
                          f'context {r.get("context", 1024)} tokens · greedy decoding', CYAN)
            self.sys_line(f'ENGINE   {r.get("backend", "?")}', SOFT)
        else:
            self.sys_line(f'Unknown command {cmd}. Type /help.')

    def begin_exit(self):
        if self.mode != 'exit':
            self.mode = 'exit'
            self.exit_t = self.now()

    # ------------------------------------------------------------------ keys
    def key(self, data):
        # bracketed paste
        if self.paste is not None:
            end = data.find('\x1b[201~')
            if end < 0:
                self.paste += data
                return
            self.paste += data[:end]
            txt = self.paste.replace('\r\n', ' ').replace('\n', ' ').replace('\r', ' ').replace('\t', ' ')
            self.paste = None
            self.insert(txt)
            data = data[end + 6:]
        i = 0
        while i < len(data):
            if self.mode == 'intro' or self.mode == 'boot':
                if self.ready:
                    self.start_transition()
                return
            if self.mode == 'exit':
                return
            ch = data[i]
            if data.startswith('\x1b[200~', i):
                rest = data[i + 6:]
                self.paste = ''
                return self.key(rest)
            if ch == '\x1b':
                seq = data[i:i + 8]
                m = re.match(r'\x1b(\[[0-9;]*[A-Za-z~]|O[A-Za-z]|[bf])', seq)
                if m:
                    code = m.group(1)
                    i += len(m.group(0))
                    self.special(code)
                    continue
                i += 1
                continue
            if ch in '\r\n':
                self.submit()
            elif ch in '\x7f\x08':
                if self.cur > 0:
                    self.input = self.input[:self.cur - 1] + self.input[self.cur:]
                    self.cur -= 1
            elif ch == '\x03':
                if self.input:
                    self.input, self.cur = '', 0
                else:
                    self.begin_exit()
            elif ch == '\x04':
                if not self.input:
                    self.begin_exit()
            elif ch == '\x15':
                self.input, self.cur = '', 0
            elif ch == '\x17':
                left = self.input[:self.cur].rstrip()
                cut = left.rfind(' ') + 1
                self.input = self.input[:cut] + self.input[self.cur:]
                self.cur = cut
            elif ch == '\x01':
                self.cur = 0
            elif ch == '\x05':
                self.cur = len(self.input)
            elif ch == '\x0c':
                self.s.prev = None
            elif ord(ch) >= 32:
                self.insert(ch)
            i += 1

    def insert(self, txt):
        txt = ''.join(c for c in txt if ord(c) >= 32)
        room = 4000 - len(self.input)
        txt = txt[:max(0, room)]
        self.input = self.input[:self.cur] + txt + self.input[self.cur:]
        self.cur += len(txt)

    def special(self, code):
        if code in ('[D', 'OD'):
            self.cur = max(0, self.cur - 1)
        elif code in ('[C', 'OC'):
            self.cur = min(len(self.input), self.cur + 1)
        elif code in ('[H', 'OH', '[1~'):
            self.cur = 0
        elif code in ('[F', 'OF', '[4~'):
            self.cur = len(self.input)
        elif code == '[3~':
            self.input = self.input[:self.cur] + self.input[self.cur + 1:]
        elif code in ('[A', 'OA'):
            if self.history:
                self.hpos = len(self.history) - 1 if self.hpos is None else max(0, self.hpos - 1)
                self.input = self.history[self.hpos]
                self.cur = len(self.input)
        elif code in ('[B', 'OB'):
            if self.hpos is not None:
                self.hpos += 1
                if self.hpos >= len(self.history):
                    self.hpos, self.input = None, ''
                else:
                    self.input = self.history[self.hpos]
                self.cur = len(self.input)
        elif code == '[5~':
            self.scroll += max(1, self.chat_h() - 2)
        elif code == '[6~':
            self.scroll = max(0, self.scroll - max(1, self.chat_h() - 2))
        elif code == 'b':
            left = self.input[:self.cur].rstrip()
            self.cur = left.rfind(' ') + 1
        elif code == 'f':
            nxt = self.input.find(' ', self.cur + 1)
            self.cur = len(self.input) if nxt < 0 else nxt

    # ------------------------------------------------------------------ transitions
    def start_transition(self):
        if self.mode in ('intro', 'boot') and self.transition is None:
            self.transition = self.now()

    def update(self):
        t = self.now()
        if self.mode in ('intro', 'boot'):
            if self.fatal:
                return
            intro_len = 0.2 if self.a.no_intro else 3.2
            if self.ready and t >= intro_len and self.transition is None:
                hold = 0.25 if self.a.no_intro else 0.9
                if t >= max(intro_len, self.ready['at']) + hold:
                    self.start_transition()
            if self.transition is not None and t - self.transition > 0.45:
                self.mode = 'chat'
                self.transition = None
                self.chat_open = t
                self.s.prev = None
        if self.mode == 'chat':
            for e in self.log:
                if e['kind'] == 'bot':
                    full = len(e['full'])
                    if e['shown'] < full:
                        # catch up within ~0.25 s, never slower than 240 chars/s
                        step = max(4.0, (full - e['shown']) / 6.0)
                        e['shown'] = min(full, e['shown'] + step)
        if self.mode == 'exit' and t - self.exit_t > 0.85:
            return 'quit'

    def animating(self):
        if self.mode != 'chat':
            return True
        if self.busy:
            return True
        return any(e['kind'] == 'bot' and e['shown'] < len(e['full']) for e in self.log)

    # ------------------------------------------------------------------ drawing: intro
    def draw_rain(self, t, density):
        s = self.s
        if self.rain is None or len(self.rain) != s.w:
            self.rain = [dict(y=random.uniform(-s.h * 0.4, s.h * 0.9), v=random.uniform(10, 30), n=random.randint(5, 16),
                              seed=random.random()) for _ in range(s.w)]
        for x, d in enumerate(self.rain):
            if (x % 2 and d['seed'] > 0.35) or d['seed'] > density:
                continue
            d['y'] += d['v'] / 60.0
            if d['y'] - d['n'] > s.h:
                d['y'] = random.uniform(-8, 0)
                d['v'] = random.uniform(8, 26)
            head = int(d['y'])
            for k in range(d['n']):
                y = head - k
                if 0 <= y < s.h:
                    ch = RAIN[(x * 7 + y * 3 + int(t * 20)) % len(RAIN)] if k else random.choice('+0−')
                    fade = 1 - k / d['n']
                    col = WHITE if k == 0 else mix(DIM2, ACID if (x // 2) % 3 else CYAN, fade * 0.9)
                    s.cell(x, y, ch, col, None, 1 if k == 0 else 0)

    def draw_logo(self, cx, top, grid, t, reveal):
        s = self.s
        n = len(grid)
        ccx, ccy = (n - 1) / 2, (n - 1) / 2
        glitch = random.random() < 0.18 and reveal < 1.0
        for ry in range(0, n - 1, 2):
            shift = random.randint(-3, 3) if glitch and random.random() < 0.3 else 0
            for rx in range(n):
                vals = []
                for py in (ry, ry + 1):
                    v = gray(grid[py][rx])
                    d = math.hypot(rx - ccx, py - ccy) / (n / 2)
                    if d > reveal * 1.25 + (random.random() * 0.08):
                        v = 0
                    ang = (math.atan2(py - ccy, rx - ccx) / (2 * math.pi) + t * 0.08) % 1
                    vals.append(None if v < 0.06 else scale(mix(neon(ang), WHITE, max(0, v - 0.75) * 2), 0.35 + 0.75 * v))
                top_c, bot_c = vals
                x = cx - n // 2 + rx + shift
                y = top + ry // 2
                if top_c and bot_c:
                    s.cell(x, y, '▀', top_c, bot_c)
                elif top_c:
                    s.cell(x, y, '▀', top_c)
                elif bot_c:
                    s.cell(x, y, '▄', bot_c)

    def draw_title(self, cx, y, t, start):
        s = self.s
        pts, width = title_cells()
        x0 = cx - width // 2
        k = (t - start) / 1.1
        aberr = 0.0 < k < 1.2 and random.random() < 0.35
        for (dx, dy, li) in pts:
            lock = k * (len(TITLE) + 2) - li
            x = x0 + dx
            col = neon(dx / width * 0.66 + t * 0.05)
            if dy % 2:
                col = scale(col, 0.82)
            if lock < 0:
                continue
            if lock < 1.0:
                s.cell(x, y + dy, random.choice(GLYPHS), mix(DIM, col, lock))
                s.cell(x + 1, y + dy, random.choice(GLYPHS), mix(DIM, col, lock))
            else:
                if aberr:
                    s.cell(x - 1, y + dy, '█', scale(MAG, 0.55))
                    s.cell(x + 2, y + dy, '█', scale(CYAN, 0.55))
                s.cell(x, y + dy, '█', col)
                s.cell(x + 1, y + dy, '█', col)
        return width

    def type_line(self, x, y, text, t, start, cps, color, attr=0):
        n = int(max(0, t - start) * cps)
        shown = text[:n]
        end = self.s.put(x, y, shown, color, None, attr)
        if n < len(text) and n > 0:
            self.s.cell(end, y, random.choice(GLYPHS), CYAN)

    def draw_intro(self):
        s, t = self.s, self.now()
        s.clear()
        cx = s.w // 2
        rain_density = 1.0 if t < 1.0 else max(0.0, 1.0 - (t - 1.0) * 0.7)
        if not self.a.no_intro:
            self.draw_rain(t, rain_density)
        pts, tw = title_cells()
        compact = s.h < 26 or s.w < tw + 4
        logo = None if compact else load_logo(max(6, s.h - 17))
        logo_rows = len(logo) // 2 if logo else 0
        block_h = logo_rows + (1 if logo else 0) + (5 if not compact else 1) + 3 + 6
        top = max(1, (s.h - block_h) // 2)
        speed = 100.0 if self.a.no_intro else 1.0
        if logo:
            reveal = min(1.0, max(0.0, (t * speed - 0.5) / 1.1))
            if reveal > 0:
                self.draw_logo(cx, top, logo, t, reveal)
        ty = top + logo_rows + (1 if logo else 0)
        if not compact:
            if t * speed > 1.2:
                self.draw_title(cx, ty, t, 1.2 / speed)
            ty += 6
        else:
            if t * speed > 0.4:
                self.type_line(cx - 7, ty, 'N A N T I R O', t * speed, 0.4, 30, CYAN, 1)
            ty += 2
        sub = 'TERNARY  NEURAL  TERMINAL'
        self.type_line(cx - len(sub) // 2, ty, sub, t * speed, 1.9, 40, SOFT)
        r = self.ready
        params = f'{r["params"] / 1e9:.2f}B' if r else '2.41B'
        info = f'MICROSOFT BITNET b1.58 2B4T  ·  {params} PARAMETERS  ·  −1 0 +1'
        self.type_line(cx - len(info) // 2, ty + 1, info, t * speed, 2.3, 60, DIM)
        # boot panel
        by = ty + 3
        lines = [('core', 'TERNARY CORE', 'checksum · packed kernels · KV cache')]
        bx = cx - 30
        spin = '⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏'[int(t * 12) % 10]
        for i, (key, name, detail) in enumerate(lines):
            st = self.stages[key]
            if t * speed < 2.0 + i * 0.12 and not self.a.no_intro:
                continue
            if st == 'ok':
                mark, mc = '✓', ACID
            elif st == 'off':
                mark, mc = '–', AMBER
            elif st == 'run':
                mark, mc = spin, CYAN
            else:
                mark, mc = '·', DIM2
            s.put(bx, by + i, mark, mc, None, 1)
            s.put(bx + 3, by + i, name.ljust(14), TEXT if st else DIM, None, 1 if st == 'run' else 0)
            s.put(bx + 18, by + i, detail, SOFT if st in ('ok', 'run') else DIM2)
        # status line
        if self.fatal:
            msg = 'LINK FAILED: ' + self.fatal
            s.put(max(0, cx - swidth(msg) // 2), by + 4, msg[:s.w - 2], RED, None, 1)
            s.put(cx - 16, by + 5, 'press any key to exit · ' + str(LOGFILE), DIM)
        elif self.ready:
            msg = '◆ NEURAL LINK ESTABLISHED ◆'
            pulse = 0.6 + 0.4 * math.sin(t * 8)
            s.put(cx - swidth(msg) // 2, by + 4, msg, mix(VIO, CYAN, pulse), None, 1)
            hint = 'press any key'
            s.put(cx - len(hint) // 2, by + 5, hint, DIM)
        else:
            bar_w = 30
            phase = (t * 0.9) % 1
            bar = ''.join('▰' if abs(i / bar_w - phase) < 0.18 else '▱' for i in range(bar_w))
            s.put(cx - bar_w // 2, by + 4, bar, CYAN)
            s.put(cx - 9, by + 5, 'decoding weights…', DIM)
        # transition: scanline wipe
        if self.transition is not None:
            k = (t - self.transition) / 0.45
            line = int(k * s.h)
            for y in range(min(line, s.h)):
                s.fill(0, y, s.w)
            if 0 <= line < s.h:
                for x in range(s.w):
                    s.cell(x, line, '━', mix(CYAN, WHITE, 0.4 + 0.6 * random.random()))

    # ------------------------------------------------------------------ drawing: chat
    def chat_h(self):
        return max(1, self.s.h - 6)

    def entry_lines(self, e, width):
        """Return list of (text, color, attr, indent, style) display lines for one log entry."""
        out = []
        if e['kind'] == 'user':
            out.append(('▶ YOU', CYAN, 1, 1, 'label'))
            for ln in wrap(e['text'], width - 4):
                out.append((ln, TEXT, 0, 3, 'text'))
            out.append(('', None, 0, 0, 'gap'))
        elif e['kind'] == 'sys':
            for ln in wrap(e['text'], width - 4):
                out.append((ln, e['color'], 0, 3, 'sys'))
        elif e['kind'] == 'bot':
            out.append(('◆ MICROSOFT BITNET', MAG, 1, 1, 'label'))
            shown = e['full'][:int(e['shown'])]
            in_code = False
            for para in shown.split('\n'):
                if para.strip().startswith('```'):
                    in_code = not in_code
                    out.append((para.strip(), DIM, 0, 3, 'fence'))
                    continue
                if in_code:
                    for ln in wrap(para, width - 6) or ['']:
                        out.append((ln, ACID, 0, 5, 'code'))
                else:
                    for ln in wrap(para, width - 4):
                        out.append((ln, TEXT, 0, 3, 'text'))
            if not e['done'] or e['shown'] < len(e['full']):
                if out[-1][4] == 'text' and e['full']:
                    out[-1] = out[-1][:4] + ('tail',)
                else:
                    out.append(('', None, 0, 3, 'stream'))
            elif e.get('error'):
                out.append(('⨯ ' + e['error'], RED, 0, 3, 'sys'))
            else:
                r = e.get('stats') or {}
                g = r.get('decode_tokens_per_second')
                stat = f'⟨ {r.get("generated_tokens", 0)} tok · ' + (f'{g:.0f} tok/s · ' if g else '') + \
                       f'{r.get("seconds", 0):.2f} s ⟩'
                out.append((stat, DIM, 0, 3, 'stat'))
            out.append(('', None, 0, 0, 'gap'))
        return out

    def draw_chat(self):
        s, t = self.s, self.now()
        s.clear()
        w, h = s.w, s.h
        # ---- header
        s.fill(0, 0, w, ' ', None, BAR)
        x = s.put(1, 0, '◢◤', CYAN, BAR, 1)
        sweep = (t * 0.35) % 1.6 - 0.3
        name = ' N A N T I R O '
        for i, ch in enumerate(name):
            k = i / len(name)
            col = neon(k * 0.6 + t * 0.03)
            if abs(k - sweep) < 0.08:
                col = WHITE
            s.cell(x + i, 0, ch, col, BAR, 1)
        x += len(name)
        s.put(x, 0, '// ternary neural terminal', DIM, BAR)
        r = self.ready or {}
        right = []
        right.append((f'{r.get("params", 0) / 1e9:.2f}B', SOFT))
        right.append((time.strftime('%H:%M:%S'), CYAN))
        rx = w - 1
        for text, col in reversed(right):
            rx -= swidth(text)
            s.put(rx, 0, text, col, BAR, 1 if col in (ACID, AMBER) else 0)
            rx -= 3
            s.put(rx + 1, 0, '│', DIM2, BAR)
        # ---- scan line
        pos = int((t * 22) % (w + 20)) - 10
        for i in range(w):
            d = abs(i - pos)
            col = mix(neon(i / w * 0.6), WHITE, max(0, 1 - d / 6)) if d < 6 else scale(neon(i / w * 0.6), 0.45)
            s.cell(i, 1, '▔' if d >= 6 else '━', col)
        # ---- chat area
        top, ch_h = 2, self.chat_h()
        width = w - 3
        lines = []
        for idx, e in enumerate(self.log):
            key = (idx, width, e.get('shown', 0), e.get('done'), e.get('error'))
            cached = self._wrap_cache.get(idx)
            if cached and cached[0] == key:
                lines += cached[1]
            else:
                el = self.entry_lines(e, width)
                self._wrap_cache[idx] = (key, el)
                lines += el
        if not self.log:
            welcome = [('', None, 0, 0, 'gap'),
                       ('NEURAL LINK ONLINE', CYAN, 1, 3, 'sys'),
                       ('Type a message and press Enter.  /help for commands.', SOFT, 0, 3, 'sys')]
            lines = welcome
        max_scroll = max(0, len(lines) - ch_h)
        self.scroll = min(self.scroll, max_scroll)
        start = max(0, len(lines) - ch_h - self.scroll)
        view = lines[start:start + ch_h]
        for i, (text, col, attr, indent, style) in enumerate(view):
            y = top + i
            if style == 'label':
                s.cell(1, y, '▌', col)
                s.put(2 + indent - 1, y, text, col, None, attr)
                continue
            if style == 'code':
                s.fill(3, y, w - 6, ' ', None, CODE_BG)
                s.cell(3, y, '┃', scale(ACID, 0.6), CODE_BG)
                s.put(indent, y, text, col, CODE_BG)
                continue
            if style == 'stream':
                # waiting for the first token
                bar = ''.join('▰' if (j + int(t * 20)) % 8 < 3 else '▱' for j in range(12))
                s.put(indent, y, bar + '  decoding', MAG)
                continue
            end = s.put(indent, y, text, col, None, attr)
            if style == 'tail':
                # newest characters still "decrypting", then a neon cursor
                for k in range(2):
                    s.cell(end + k, y, random.choice(GLYPHS), scale(MAG, 0.75))
                if int(t * 6) % 2 == 0:
                    s.cell(end + 2, y, '▌', CYAN)
        if self.scroll:
            tag = f' ↑ {self.scroll} lines up · PgDn '
            s.put(w - len(tag) - 1, top, tag, AMBER, BAR2)
        # ---- HUD separator
        hy = h - 4
        g = self.stats['gen']
        last = next((e['stats'] for e in reversed(self.log) if e['kind'] == 'bot' and e.get('stats')), None)
        for i in range(w):
            s.cell(i, hy, '─', DIM2)
        hud = []
        if last and last.get('decode_tokens_per_second'):
            hud.append((f'LAST {last["decode_tokens_per_second"]:.0f} tok/s', ACID))
        if g:
            hud.append((f'AVG {sum(g) / len(g):.0f}', SOFT))
            hud.append((f'PEAK {self.stats["peak"]:.0f}', SOFT))
        hud.append((f'{self.stats["replies"]} REPLIES · {self.stats["tokens"]} TOKENS', DIM))
        hx = 2
        for text, col in hud:
            s.put(hx, hy, f' {text} ', col, None, 1 if col == ACID else 0)
            hx += swidth(text) + 3
        if self.busy:
            lab = ' ◆ GENERATING '
            s.put(w - len(lab) - 2, hy, lab, mix(MAG, WHITE, 0.5 + 0.5 * math.sin(t * 10)), None, 1)
        # ---- input box
        by = h - 3
        bc = scale(CYAN, 0.75) if not self.busy else scale(MAG, 0.6)
        s.put(0, by, '╭─', bc)
        s.put(2, by, ' YOU ', CYAN, None, 1)
        for i in range(7, w - 1):
            s.cell(i, by, '─', bc)
        s.cell(w - 1, by, '╮', bc)
        s.cell(0, by + 1, '│', bc)
        s.cell(w - 1, by + 1, '│', bc)
        prompt = '❯ '
        s.put(2, by + 1, prompt, MAG if self.busy else CYAN, None, 1)
        field_x = 4
        field_w = w - field_x - 2
        before = self.input[:self.cur]
        bw = swidth(before)
        offset_chars = 0
        if bw >= field_w:
            # scroll the field so the cursor stays visible
            acc = 0
            for idx2, ch in enumerate(reversed(before)):
                acc += cwidth(ch)
                if acc >= field_w - 1:
                    offset_chars = len(before) - idx2
                    break
        visible = self.input[offset_chars:]
        if not self.input and not self.busy:
            s.put(field_x, by + 1, 'message microsoft bitnet…', DIM2)
        cx_end = s.put(field_x, by + 1, visible, TEXT)
        cur_x = field_x + swidth(self.input[offset_chars:self.cur])
        if int(t * 2.2) % 2 == 0 or self.dirty:
            under = s.get(cur_x, by + 1)
            ch = under[0] if under[0] and under[0] != ' ' else ' '
            s.cell(cur_x, by + 1, ch, BAR, CYAN if not self.busy else MAG)
        s.cell(0, by + 2, '╰', bc)
        foot = '─ /help · /stats · /clear · /exit '
        s.put(1, by + 2, foot, DIM)
        for i in range(1 + len(foot), w - 1):
            s.cell(i, by + 2, '─', bc)
        s.cell(w - 1, by + 2, '╯', bc)
        # ternary pulse
        trits = ('−1', '0', '+1')
        px = w - 16
        s.fill(px - 1, by + 2, 15, ' ')
        s.put(px, by + 2, '⟨', DIM)
        for k, tr in enumerate(trits):
            on = int(t * 4) % 3 == k
            px2 = px + (2, 6, 9)[k]
            s.put(px2, by + 2, tr, CYAN if on else DIM2, None, 1 if on else 0)
        s.put(px + 12, by + 2, '⟩', DIM)
        # ---- opening wipe
        opened = t - getattr(self, 'chat_open', -10)
        if opened < 0.35:
            k = opened / 0.35
            line = int(k * h)
            for y in range(line, h):
                s.fill(0, y, w)
            if line < h:
                for x in range(w):
                    s.cell(x, line, '━', mix(CYAN, WHITE, random.random()))
        if self.notice:
            text, until = self.notice
            if t < until:
                s.put(max(0, (w - swidth(text)) // 2), h - 5, f' {text} ', BAR, AMBER, 1)
            else:
                self.notice = None

    # ------------------------------------------------------------------ drawing: exit (CRT power-off)
    def draw_exit(self):
        s, t = self.s, self.now()
        k = (t - self.exit_t) / 0.85
        if k < 0.35:
            self.draw_chat()
            msg = ' ▚▞ LINK TERMINATED ▞▚ '
            y = s.h // 2
            jitter = random.randint(-2, 2)
            s.put((s.w - swidth(msg)) // 2 + jitter, y, msg, BAR, MAG if random.random() < 0.5 else CYAN, 1)
            for _ in range(int(k * 400)):
                s.cell(random.randrange(s.w), random.randrange(s.h), random.choice(GLYPHS), scale(neon(random.random()), 0.6))
            return
        s.clear()
        kk = (k - 0.35) / 0.65
        y = s.h // 2
        if kk < 0.6:
            half = int((1 - kk / 0.6) * s.w / 2)
            for x in range(s.w // 2 - half, s.w // 2 + half):
                s.cell(x, y, '━', mix(WHITE, CYAN, kk))
        else:
            if int(t * 30) % 2 or kk < 0.85:
                s.cell(s.w // 2, y, '●', mix(WHITE, DIM2, (kk - 0.6) / 0.4))

    def draw(self):
        if self.s.w < 48 or self.s.h < 14:
            self.s.clear()
            msg = 'NANTIRO: please make the window bigger'
            self.s.put(max(0, (self.s.w - len(msg)) // 2), self.s.h // 2, msg[:self.s.w], AMBER)
            return
        if self.mode in ('intro', 'boot'):
            self.draw_intro()
        elif self.mode == 'chat':
            self.draw_chat()
        else:
            self.draw_exit()
        self.dirty = False


# =============================================================================== terminal driver

class Terminal:
    def __init__(self):
        import termios
        import tty
        self.termios = termios
        self.fd = sys.stdin.fileno()
        self.saved = termios.tcgetattr(self.fd)
        tty.setraw(self.fd)
        attrs = termios.tcgetattr(self.fd)
        attrs[1] |= termios.OPOST | termios.ONLCR     # keep output processing
        termios.tcsetattr(self.fd, termios.TCSADRAIN, attrs)
        os.write(1, b'\x1b[?1049h\x1b[?25l\x1b[?2004h\x1b[?7l\x1b[2J')

    def restore(self):
        try:
            os.write(1, b'\x1b[0m\x1b[?2004l\x1b[?7h\x1b[?25h\x1b[?1049l')
        finally:
            self.termios.tcsetattr(self.fd, self.termios.TCSADRAIN, self.saved)


def read_input(fd):
    try:
        data = os.read(fd, 4096)
    except (BlockingIOError, InterruptedError):
        return ''
    return data.decode('utf-8', 'replace')


def start_engine(args):
    ctx = mp.get_context('spawn')
    parent, child = ctx.Pipe()
    proc = ctx.Process(target=engine_main, args=(child, dict(threads=args.threads, drafts=args.drafts,
                                                             max_tokens=args.max_tokens)), daemon=True)
    proc.start()
    child.close()
    return proc, parent


def stop_engine(proc, conn):
    try:
        if conn is not None:
            conn.send(('quit',))
    except (BrokenPipeError, OSError):
        pass
    proc.join(2.0)
    if proc.is_alive():
        proc.terminate()
        proc.join(1.0)


def run_interactive(args):
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        print('nantiro: needs an interactive terminal. For one answer use: bash mac/chat.sh --prompt "..."')
        return 2
    try:
        os.nice(4)          # the model process gets the CPU first
    except OSError:
        pass
    proc, conn = start_engine(args)
    term = Terminal()
    screen = Screen(out=1)
    app = App(args, screen, conn)
    resized = [False]
    signal.signal(signal.SIGWINCH, lambda *_: resized.__setitem__(0, True))
    signal.signal(signal.SIGTERM, lambda *_: app.begin_exit())
    code = 0
    try:
        while True:
            if resized[0]:
                resized[0] = False
                screen.resize()
                app._wrap_cache.clear()
            fps = 60 if app.mode != 'chat' else (30 if app.animating() else 6)
            fds = [term.fd] + ([app.conn.fileno()] if app.conn is not None else [])
            try:
                ready, _, _ = select.select(fds, [], [], 1.0 / fps)
            except InterruptedError:
                ready = []
            if term.fd in ready:
                data = read_input(term.fd)
                if app.fatal and app.mode != 'chat':
                    break
                app.key(data)
                app.dirty = True
            app.poll_engine()
            if app.update() == 'quit':
                break
            app.draw()
            screen.render()
    except KeyboardInterrupt:
        pass
    finally:
        term.restore()
        stop_engine(proc, app.conn)
    g = app.stats['gen']
    summary = f'◆ NANTIRO // link closed · {app.stats["replies"]} replies'
    if g:
        summary += f' · generation avg {sum(g) / len(g):.0f} tok/s · peak {app.stats["peak"]:.0f} tok/s'
    print(summary)
    if app.fatal:
        print('Startup problem:', app.fatal, '\nDetails: ' + str(LOGFILE))
        code = 1
    return code


# =============================================================================== snapshot demo (for previews)

def run_snapshots(args, outdir):
    """Headless: real model, scripted conversation, frames saved as HTML."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    w, h = (int(v) for v in args.size.split('x'))
    fake = [0.0]
    proc, conn = start_engine(args)
    screen = Screen(w, h)
    app = App(args, screen, conn, clock=lambda: fake[0])
    shots = {}

    def step(dt=1 / 30):
        fake[0] += dt
        app.poll_engine()
        r = app.update()
        app.draw()
        return r

    def shot(name):
        (outdir / f'{name}.html').write_text(screen.to_html(name))
        shots[name] = str(outdir / f'{name}.html')

    targets = {0.5: '1-rain', 1.3: '2-logo', 2.2: '3-title'}
    while fake[0] < 3.0:
        step()
        for tt, name in list(targets.items()):
            if fake[0] >= tt:
                shot(name)
                targets.pop(tt)
    while app.ready is None and app.fatal is None:     # wait for the real model
        time.sleep(0.05)
        app.poll_engine()
    for _ in range(12):
        step()
    shot('4-boot-ready')
    while app.mode != 'chat':
        step()
    for _ in range(15):
        step()
    shot('5-chat-empty')

    def ask(text):
        app.input, app.cur = text, len(text)
        app.submit()
        while app.busy:
            time.sleep(0.01)
            step(1 / 30)
        for _ in range(40):
            step()

    ask('Who are you?')
    ask('Write a Python function to reverse a string.')
    shot('6-chat-answers')
    app.input = '/stats'
    app.submit()
    step()
    app.input = 'Explain why ice floats on '
    app.cur = len(app.input)
    step()
    shot('7-stats-typing')
    app.begin_exit()
    t_exit = fake[0]
    while fake[0] - t_exit < 0.25:
        step()
    shot('8-exit')
    stop_engine(proc, app.conn)
    print(json.dumps(shots, indent=1))


def main():
    p = argparse.ArgumentParser(description='NANTIRO // ternary neural terminal')
    p.add_argument('--no-intro', action='store_true', help='skip the cinematic intro')
    p.add_argument('--threads', type=int, default=0, help='CPU threads for the engine (default: automatic)')
    p.add_argument('--drafts', type=int, default=1, help='0 turns the guess table off (same answers, slower)')
    p.add_argument('--max-tokens', type=int, default=512, help='longest reply in tokens (1..1024)')
    p.add_argument('--snapshots', metavar='DIR', help=argparse.SUPPRESS)
    p.add_argument('--size', default='120x36', help=argparse.SUPPRESS)
    args = p.parse_args()
    args.threads = max(0, min(16, args.threads))
    args.drafts = 0 if args.drafts == 0 else 1
    args.max_tokens = max(1, min(1024, args.max_tokens))
    if args.snapshots:
        return run_snapshots(args, args.snapshots)
    return run_interactive(args)


if __name__ == '__main__':
    sys.exit(main() or 0)
