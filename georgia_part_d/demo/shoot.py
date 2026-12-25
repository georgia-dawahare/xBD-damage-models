"""Screenshot the running demo with headless Chrome over the DevTools protocol, to check
what a viewer (or the recording) sees. Dev tool only: needs `pip install websockets`.

Each step is "wait:SECONDS", "js:EXPRESSION", "hover:X,Y", "click:X,Y" or "shot:PATH".

Example:
  georgia_part_d/.venv/bin/python georgia_part_d/demo/shoot.py http://127.0.0.1:7861/ \
      wait:6 shot:/tmp/a.png "js:document.querySelector('.sweep').click()" wait:1 shot:/tmp/b.png
"""
import asyncio
import base64
import itertools
import json
import subprocess
import sys
import tempfile
import time
import urllib.request

import websockets

CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
PORT = 9333


async def run(url, steps, size=(1920, 1080)):
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        chrome = subprocess.Popen([CHROME, '--headless=new', f'--remote-debugging-port={PORT}', '--hide-scrollbars',
                                   f'--user-data-dir={profile}', f'--window-size={size[0]},{size[1]}', 'about:blank'],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(50):
                try:
                    pages = json.load(urllib.request.urlopen(f'http://127.0.0.1:{PORT}/json'))
                    break
                except OSError:
                    time.sleep(0.2)
            ws_url = next(p['webSocketDebuggerUrl'] for p in pages if p['type'] == 'page')
            async with websockets.connect(ws_url, max_size=None) as ws:
                ids = itertools.count(1)

                async def call(method, **params):
                    i = next(ids)
                    await ws.send(json.dumps(dict(id=i, method=method, params=params)))
                    while True:
                        msg = json.loads(await ws.recv())
                        if msg.get('id') == i:
                            if 'error' in msg:
                                raise RuntimeError(msg['error'])
                            return msg.get('result', {})

                await call('Page.enable')
                await call('Page.navigate', url=url)
                for step in steps:
                    kind, _, arg = step.partition(':')
                    if kind == 'wait':
                        await asyncio.sleep(float(arg))
                    elif kind == 'js':
                        r = await call('Runtime.evaluate', expression=arg, returnByValue=True, awaitPromise=True)
                        if 'exceptionDetails' in r:
                            raise RuntimeError(r['exceptionDetails'])
                        print(f'js -> {r.get("result", {}).get("value")!r}')
                    elif kind == 'hover':  # hover:X,Y moves a real mouse so :hover applies
                        x, y = map(float, arg.split(','))
                        await call('Input.dispatchMouseEvent', type='mouseMoved', x=x, y=y)
                    elif kind == 'click':  # click:X,Y is a real mouse click, so overlays that block clicks are caught
                        x, y = map(float, arg.split(','))
                        for t in ('mousePressed', 'mouseReleased'):
                            await call('Input.dispatchMouseEvent', type=t, x=x, y=y, button='left', clickCount=1)
                    elif kind == 'shot':
                        data = (await call('Page.captureScreenshot', format='png'))['data']
                        open(arg, 'wb').write(base64.b64decode(data))
                        print(f'saved {arg}')
                    else:
                        raise ValueError(f'unknown step {step!r}')
        finally:
            chrome.terminate()
            chrome.wait(timeout=10)


if __name__ == '__main__':
    asyncio.run(run(sys.argv[1], sys.argv[2:]))
