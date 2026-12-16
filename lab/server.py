import json,threading,traceback
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from .assets import ROOT
from .policy import solve
from .bench import hardware
def serve(engine,port):
    lock=threading.Lock()
    info=hardware(engine)
    class Handler(BaseHTTPRequestHandler):
        def reply(self,status,payload,kind='application/json'):
            data=payload if isinstance(payload,bytes) else json.dumps(payload).encode()
            self.send_response(status)
            self.send_header('Content-Type',kind+'; charset=utf-8')
            self.send_header('Content-Length',str(len(data)))
            self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Content-Security-Policy',"default-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'")
            self.end_headers()
            self.wfile.write(data)
        def allowed(self):
            hosts={f'{host}:{self.server.server_port}' for host in ('localhost','127.0.0.1')}
            return self.headers.get('Host') in hosts and self.headers.get('Origin') in [None,*['http://'+h for h in hosts]]
        def do_GET(self):
            if not self.allowed():return self.reply(403,{'error':'Local clients only'})
            if self.path=='/api/info':return self.reply(200,info)
            routes={'/':('index.html','text/html'),'/style.css':('style.css','text/css'),'/app.js':('app.js','application/javascript'),'/examples.json':('examples.json','application/json')}
            if self.path not in routes:return self.reply(404,{'error':'Unknown path'})
            file,kind=routes[self.path]
            self.reply(200,(ROOT/'web'/file).read_bytes(),kind)
        def do_POST(self):
            if not self.allowed():return self.reply(403,{'error':'Local clients only'})
            if self.path!='/api/solve':return self.reply(404,{'error':'Unknown path'})
            if self.headers.get_content_type()!='application/json':return self.reply(415,{'error':'Send JSON'})
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=4096:raise ValueError('Request must be 1–4096 bytes')
                data=json.loads(self.rfile.read(size))
                if not isinstance(data,dict) or 'board' not in data or set(data)-{'board','mode','seed','cap'}:raise ValueError('Expected board, optional mode, seed and cap')
                if not lock.acquire(blocking=False):return self.reply(429,{'error':'Engine busy. Retry after the current request.'})
                try:
                    result=solve(engine,**data)
                    result['hardware']=info if result['mode']!='classical' else hardware(None)
                finally:lock.release()
            except (ValueError,RecursionError) as e:return self.reply(400,{'error':str(e)})
            except Exception:
                traceback.print_exc()
                return self.reply(500,{'error':'Inference failed. See the server console.'})
            self.reply(200,result)
    with ThreadingHTTPServer(('127.0.0.1',port),Handler) as server:
        print(f'http://127.0.0.1:{server.server_port}',flush=True)
        server.serve_forever()
