#!/usr/bin/env python3
"""--speculative mtp / --draft-sampling against a real server, on a temporary store.

usage: server_mtp_check.py NEW_SERVER MAIN_SERVER MODEL DRAFTER OUT_DIR

Part 1 (NEW_SERVER): the four combinations dflash|mtp x match|sampled, each with: a
request alone, two at once, a fork (a second request sharing the first's prefix
while it decodes), a compaction request, and, for two of them, a restart that
restores from the store. Prints counts only, never text. Part 2: seeded output with
the new flags off, NEW_SERVER against MAIN_SERVER (byte for byte), and the store a
MAIN_SERVER wrote read by NEW_SERVER. One model process at a time: take the GPU lock
before running this. Never touches ~/qwenium-cache.
"""
import http.client, json, os, subprocess, sys, threading, time, shutil, collections

NEW, MAIN, MODEL, DRAFTER, OUT = sys.argv[1:6]
PORT = 18097
HERE = os.path.dirname(os.path.abspath(__file__))
FIX = os.path.join(HERE, '..', 'fixtures', 'copy_spec_prompt.md')
TEXT = open(FIX, encoding='utf-8').read()
os.makedirs(OUT, exist_ok=True)
fails = []

def check(ok, what):
    print(('ok   ' if ok else 'FAIL ') + what, flush=True)
    if not ok: fails.append(what)

class Server:
    def __init__(self, binary, flags, store, tag):
        self.trace = os.path.join(OUT, tag + '.trace.jsonl')
        self.log = open(os.path.join(OUT, tag + '.log'), 'w')
        cmd = [binary, '-m', MODEL, '-s', '2', '-c', '32768', '--port', str(PORT), '--host', '127.0.0.1',
               '--persistent-graph', '--chat-prefix-cache', '--fast-compaction', '--conv-store', store,
               '--request-trace', self.trace] + flags
        self.p = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT)
        t0 = time.time()
        while time.time() - t0 < 600:
            if self.p.poll() is not None:
                raise RuntimeError('server exited at start: rc %s' % self.p.returncode)
            try:
                s, b = self.get('/health')
                if s == 200: return
            except Exception: pass
            time.sleep(3)
        raise RuntimeError('server did not come up')
    def get(self, path):
        c = http.client.HTTPConnection('127.0.0.1', PORT, timeout=30); c.request('GET', path); r = c.getresponse()
        return r.status, json.loads(r.read() or b'{}')
    def chat(self, messages, max_tokens=150, seed=7, temperature=1.0):
        c = http.client.HTTPConnection('127.0.0.1', PORT, timeout=900)
        c.request('POST', '/v1/chat/completions', json.dumps(dict(
            messages=messages, max_tokens=max_tokens, seed=seed, temperature=temperature, top_k=20, top_p=0.95,
            min_p=0.05)), {'Content-Type': 'application/json'})
        r = c.getresponse(); body = r.read()
        return r.status, json.loads(body)
    def stop(self):
        self.p.terminate()
        try: self.p.wait(60)
        except Exception: self.p.kill()
        self.log.close()
    def log_text(self):
        return open(self.log.name, errors='replace').read()

def conv(n):
    chunk = TEXT[: 9000 + 500 * n]
    return [{'role': 'system', 'content': 'You are a careful assistant.'},
            {'role': 'user', 'content': 'Notes %d:\n%s\n\nIn two sentences, what is this text about?' % (n, chunk)}]

def assistant_of(resp):
    return resp['choices'][0]['message'].get('content', '')

def digest(resp):
    m = resp['choices'][0]['message']
    return json.dumps([m.get('content'), m.get('reasoning_content'), resp['choices'][0].get('finish_reason')])

def routes(trace):
    c = collections.Counter(); ds = dd = da = 0
    for l in open(trace):
        r = json.loads(l); c[r.get('route', '?')] += 1
        ds += r.get('drafter_steps', 0); dd += r.get('drafter_drafted', 0); da += r.get('drafter_accepted', 0)
    return dict(c), ds, dd, da

def scenario(srv, tag, flags_desc):
    store_before = srv.get('/health')[1].get('conv_store', {})
    s, a = srv.chat(conv(1)); check(s == 200 and bool(assistant_of(a) or a['choices'][0]['message'].get('reasoning_content')), '%s: one request' % tag)
    res = {}
    def go(k):
        res[k] = srv.chat(conv(k), max_tokens=120, seed=20 + k)
    ts = [threading.Thread(target=go, args=(k,)) for k in (2, 3)]
    [t.start() for t in ts]; [t.join() for t in ts]
    check(all(res[k][0] == 200 for k in (2, 3)), '%s: two requests at once' % tag)
    follow = conv(1) + [{'role': 'assistant', 'content': assistant_of(a) or 'ok'},
                        {'role': 'user', 'content': 'Now list three details.'}]
    alt = conv(1) + [{'role': 'assistant', 'content': assistant_of(a) or 'ok'},
                     {'role': 'user', 'content': 'Now name one risk.'}]
    out = {}
    def f1(): out['a'] = srv.chat(follow, max_tokens=300, seed=31)
    t = threading.Thread(target=f1); t.start(); time.sleep(2.0)
    out['b'] = srv.chat(alt, max_tokens=100, seed=32); t.join()
    check(out['a'][0] == 200 and out['b'][0] == 200, '%s: a request sharing the prefix of a decoding one (fork)' % tag)
    comp = conv(1) + [{'role': 'assistant', 'content': assistant_of(a) or 'ok'},
                      {'role': 'user', 'content': 'Next?'},
                      {'role': 'assistant', 'content': 'Let us continue.'},
                      {'role': 'user', 'content': 'You are the component that summarizes a conversation when its context window is about to overflow. Write a <state_snapshot>.\n\nDo not call tools; tool execution is disabled for this request. First, reason in your <analysis> block. Then, produce the <state_snapshot> XML.'}]
    s, c = srv.chat(comp, max_tokens=200, seed=33)
    check(s == 200, '%s: a compaction request' % tag)
    if 'sampled' in tag or os.environ.get('SEED_ALL'):
        # A seeded request reproduces while it is the only one decoding; another seed does not.
        d = [digest(srv.chat(conv(2), max_tokens=120, seed=sd)[1]) for sd in (5, 5, 6)]
        check(d[0] == d[1], '%s: the same seed gives the same text twice' % tag)
        check(d[0] != d[2], '%s: another seed gives other text' % tag)
    time.sleep(2)
    h = srv.get('/health')[1]
    check(h.get('requests_failed', 0) == 0, '%s: no failed request (%s)' % (tag, h.get('requests_failed')))
    r = routes(srv.trace)
    print('  %s routes %s drafter steps %d drafted %d accepted %d; store %s' % (tag, r[0], r[1], r[2], r[3],
          {k: h.get('conv_store', {}).get(k) for k in ('written', 'write_errors', 'capture_errors', 'load_errors')}), flush=True)
    return a, follow

def part1():
    combos = [('dflash.match', ['--speculative', 'dflash', '--draft-model', DRAFTER, '--draft-sampling', 'match']),
              ('dflash.sampled', ['--speculative', 'dflash', '--draft-model', DRAFTER, '--draft-sampling', 'sampled']),
              ('mtp.match', ['--speculative', 'mtp', '--draft-sampling', 'match']),
              ('mtp.sampled', ['--speculative', 'mtp', '--draft-sampling', 'sampled'])]
    only = os.environ.get('ONLY_COMBOS')
    for tag, flags in combos:
        if only and tag not in only.split(','): continue
        store = os.path.join(OUT, 'store-' + tag); shutil.rmtree(store, ignore_errors=True)
        srv = Server(NEW, flags, store, tag)
        try:
            a, follow = scenario(srv, tag, flags)
            txt = srv.log_text()
            check('Traceback' not in txt and 'terminate called' not in txt and 'GGML_ASSERT' not in txt, '%s: no crash in the log' % tag)
            if tag in ('mtp.sampled', 'dflash.match', 'mtp.match') and (not only or tag == 'mtp.sampled'):
                srv.stop()
                srv = Server(NEW, flags, store, tag + '.restart')
                h0 = srv.get('/health')[1].get('conv_store', {})
                s, r = srv.chat(follow, max_tokens=80, seed=41)
                h = srv.get('/health')[1].get('conv_store', {})
                check(s == 200 and h.get('restores', 0) >= 1 and h.get('load_errors', 0) == 0,
                      '%s: restart restores from the store (restores %s, restored tokens %s, load errors %s)' %
                      (tag, h.get('restores'), h.get('restored_tokens'), h.get('load_errors')))
        finally:
            srv.stop()

def seeded(binary, flags, store, tag):
    srv = Server(binary, flags, store, tag)
    try:
        outs = []
        for k in (1, 2, 3):
            s, r = srv.chat(conv(k), max_tokens=160, seed=100 + k)
            outs.append(digest(r) if s == 200 else 'HTTP %d' % s)
        # a second turn on the same conversation: the warm path
        s, r = srv.chat(conv(1) + [{'role': 'assistant', 'content': 'ok'}, {'role': 'user', 'content': 'And then?'}],
                        max_tokens=100, seed=111)
        outs.append(digest(r) if s == 200 else 'HTTP %d' % s)
        return outs
    finally:
        srv.stop()

def part2():
    for name, flags in (('suffix', ['--speculative', 'suffix']), ('plain', [])):
        stores = {}
        res = {}
        for who, binary in (('main', MAIN), ('new', NEW)):
            stores[who] = os.path.join(OUT, 'store-%s-%s' % (name, who)); shutil.rmtree(stores[who], ignore_errors=True)
            res[who] = seeded(binary, flags, stores[who], 'off-%s-%s' % (name, who))
        check(res['main'] == res['new'] and all(not x.startswith('HTTP') for x in res['new']),
              'flags off (%s): seeded output of the new build equals main, byte for byte (%d requests)' % (name, len(res['new'])))
        if name == 'suffix':
            # the nodes main wrote, read by the new build
            srv = Server(NEW, flags, stores['main'], 'off-suffix-readmain')
            try:
                h = srv.get('/health')[1].get('conv_store', {})
                s, r = srv.chat(conv(1) + [{'role': 'assistant', 'content': 'ok'}, {'role': 'user', 'content': 'And then?'}],
                                max_tokens=60, seed=121)
                h = srv.get('/health')[1].get('conv_store', {})
                check(s == 200 and h.get('restores', 0) >= 1 and h.get('load_errors', 0) == 0,
                      'nodes written by main are read by the new build (restores %s, load errors %s, nodes %s)' %
                      (h.get('restores'), h.get('load_errors'), h.get('nodes')))
            finally:
                srv.stop()

def trace_counts(path):
    rows = []
    for l in open(path):
        r = json.loads(l)
        rows.append((r.get('route'), r.get('drafter_steps'), r.get('drafter_drafted'), r.get('drafter_accepted')))
    return rows

def daily(binary, tag):
    """The daily setup: dflash without --draft-sampling, seeded requests one at a time."""
    store = os.path.join(OUT, 'store-' + tag); shutil.rmtree(store, ignore_errors=True)
    srv = Server(binary, ['--speculative', 'dflash', '--draft-model', DRAFTER], store, tag)
    try:
        outs = []
        for k, sd in ((1, 201), (2, 202), (3, 203), (4, 204)):
            s, r = srv.chat([{'role': 'user', 'content': 'Notes %d:\n%s\n\nSummarise in one line.' % (k, TEXT[:1500 + 300 * k])}],
                            max_tokens=100, seed=sd)
            outs.append(digest(r) if s == 200 else 'HTTP %d' % s)
        s, r = srv.chat(conv(5), max_tokens=300, seed=205)                       # a long one
        outs.append(digest(r) if s == 200 else 'HTTP %d' % s)
        a = r['choices'][0]['message'].get('content', '') or 'ok'
        comp = conv(5) + [{'role': 'assistant', 'content': a},
                          {'role': 'user', 'content': 'Next?'},
                          {'role': 'assistant', 'content': 'Let us continue.'},
                          {'role': 'user', 'content': 'You are the component that summarizes a conversation when its context window is about to overflow. Write a <state_snapshot>.\n\nDo not call tools; tool execution is disabled for this request. First, reason in your <analysis> block. Then, produce the <state_snapshot> XML.'}]
        s, r = srv.chat(comp, max_tokens=200, seed=206)
        outs.append(digest(r) if s == 200 else 'HTTP %d' % s)
        time.sleep(2)
        return outs, trace_counts(srv.trace)
    finally:
        srv.stop()

def part3():
    a = daily(MAIN, 'daily-main-a'); b = daily(NEW, 'daily-new')
    same = a[0] == b[0] and a[1] == b[1] and not any(x.startswith('HTTP') for x in b[0])
    if not same:
        c = daily(MAIN, 'daily-main-b')
        print('  main against itself: text %s, trace %s' % ('same' if a[0] == c[0] else 'DIFFERENT', 'same' if a[1] == c[1] else 'DIFFERENT'))
    check(same, 'daily setup (dflash, no --draft-sampling): text and trace drafted/accepted counts equal main (%d requests; drafted %s)'
          % (len(b[0]), [t[2] for t in b[1]]))

def cold_seed(flags, tag, seed):
    """One seeded request on a fresh server and a fresh store: no warm path involved."""
    store = os.path.join(OUT, 'store-' + tag); shutil.rmtree(store, ignore_errors=True)
    srv = Server(NEW, flags, store, tag)
    try:
        s, r = srv.chat(conv(2), max_tokens=120, seed=seed)
        return digest(r) if s == 200 else 'HTTP %d' % s
    finally:
        srv.stop()

def part4():
    for tag, flags in (('mtp.sampled', ['--speculative', 'mtp', '--draft-sampling', 'sampled']),
                       ('dflash.sampled', ['--speculative', 'dflash', '--draft-model', DRAFTER, '--draft-sampling', 'sampled'])):
        a = cold_seed(flags, tag + '.c1', 5); b = cold_seed(flags, tag + '.c2', 5); c = cold_seed(flags, tag + '.c3', 6)
        check(a == b and not a.startswith('HTTP'), '%s: the same seed on a fresh server gives the same text' % tag)
        check(a != c, '%s: another seed gives other text' % tag)

if __name__ == '__main__':
    if os.environ.get('ONLY_PART4'):
        part4()
    elif os.environ.get('ONLY_PART3'):
        part3()
    else:
        part1()
        if not os.environ.get('SKIP_PART2'): part2()
    print('FAILED: %s' % fails if fails else 'all checks passed')
    sys.exit(1 if fails else 0)
