// Minimal static server: browsers refuse to load ES modules and workers from file:// URLs.
import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { extname, join, normalize, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('.', import.meta.url));
const port = Number(process.env.PORT) || 5173;
const types = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
};

createServer(async (req, res) => {
  try {
    const path = decodeURIComponent(new URL(req.url, 'http://localhost').pathname);
    const rel = normalize(path === '/' ? 'index.html' : path.slice(1));
    const allowed = rel === 'index.html' || rel === 'style.css' || rel.startsWith('src' + sep);
    if (!allowed || !types[extname(rel)]) throw new Error('not found');
    const body = await readFile(join(root, rel));
    res.writeHead(200, { 'content-type': types[extname(rel)], 'cache-control': 'no-store' });
    res.end(body);
  } catch {
    res.writeHead(404).end('Not found');
  }
})
  .on('error', (e) => {
    console.error(e.code === 'EADDRINUSE' ? `Port ${port} is busy. Try: PORT=${port + 1} npm start` : e);
    process.exit(1);
  })
  .listen(port, '127.0.0.1', () => console.log(`Carrot & Stick is running at http://localhost:${port}`));
