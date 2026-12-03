"""Show blinded, randomized review pairs from the local, approved dataset."""

import argparse
import csv
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import re
from urllib.parse import urlsplit


def main():
    arguments = argparse.ArgumentParser(description=__doc__)
    arguments.add_argument('--media-root', type=Path,
                           default=Path('D:/HCSDLDPT/dataset_reconstruction/delivery'))
    arguments.add_argument('--port', type=int, default=8765)
    args = arguments.parse_args()
    root = args.media_root.resolve(strict=True)
    with Path(__file__).with_name('visual_pairs_key.csv').open(encoding='utf-8-sig', newline='') as f:
        pairs = {row['pair_id']: row for row in csv.DictReader(f)}

    class ReviewHandler(BaseHTTPRequestHandler):
        def reply(self, payload, content_type):
            self.send_response(200)
            self.send_header('Content-Type', content_type)
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            route = urlsplit(self.path)
            if route.path == '/':
                page = '''<!doctype html><html lang="vi"><meta charset="utf-8">
<title>Duyệt cặp ảnh</title>
<style>body{max-width:850px;margin:2rem auto;padding:1rem;font:18px system-ui}
img{width:min(40vw,320px);height:auto;border:1px solid #777}
nav{margin:1rem 0} button{margin:.4rem;padding:.4rem} b{display:block;margin:1rem 0}</style>
<h1>Duyệt cặp ảnh</h1>
<p>Ghi điểm màu, kết cấu và dáng vào phiếu CSV đã được cấp.</p>
<nav><button id="prev">Cặp trước</button><label>Mã cặp <input id="pair" maxlength="5"></label>
<button id="next">Cặp sau</button><button id="go">Mở cặp</button></nav>
<b id="current" aria-live="polite"></b>
<img id="q" alt="Ảnh truy vấn"> <img id="g" alt="Ảnh gallery">
<script>
const max = MAX_PAIRS;
const get = (id) => document.getElementById(id);
let current = 1;
function show(n) {
  if (!Number.isInteger(n) || n < 1 || n > max) {
    get('current').textContent = 'Mã cặp không hợp lệ';
    return;
  }
  current = n;
  const key = 'V' + String(n).padStart(4, '0');
  get('current').textContent = key + ' / ' + max + ' cặp';
  get('pair').value = key;
  for (const side of ['q', 'g']) get(side).src = '/pair/' + key + '/' + side;
}
get('prev').onclick = () => { if (current > 1) show(current - 1); };
get('next').onclick = () => { if (current < max) show(current + 1); };
get('go').onclick = () => {
  const code = get('pair').value.trim().toUpperCase();
  show(/^V?\d{1,4}$/.test(code) ? Number(code.replace(/^V/, '')) : NaN);
};
get('pair').onkeydown = (e) => { if (e.key === 'Enter') get('go').click(); };
show(1);
</script></html>'''
                self.reply(page.replace('MAX_PAIRS', str(len(pairs))).encode(), 'text/html; charset=utf-8')
                return
            match = re.fullmatch(r'/pair/(V[0-9]{4})/([qg])', route.path)
            if match and match[1] in pairs:
                field = 'query_path' if match[2] == 'q' else 'gallery_path'
                media = (root / pairs[match[1]][field]).resolve()
                if media.is_relative_to(root) and media.is_file():
                    self.reply(media.read_bytes(), 'image/jpeg')
                    return
            self.send_error(404)

    with HTTPServer(('127.0.0.1', args.port), ReviewHandler) as server:
        print(f'http://127.0.0.1:{server.server_port}/', flush=True)
        server.serve_forever()


if __name__ == '__main__':
    main()

