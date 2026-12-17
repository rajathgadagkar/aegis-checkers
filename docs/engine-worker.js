// AegisCheckers Web Worker — runs real C++17 WASM + NNUE + 4-Piece Retrograde TB

let wasmMod = null;
let wasmReady = false;
let nnueLoaded = false;
let tbMaxPieces = 3;
let engineVersion = '1.0.0';
let currentSearchId = 0;

function parseInfoLine(line) {
  if (!line.startsWith('info ')) return null;
  const toks = line.trim().split(/\s+/);
  const info = { multipv: 1, depth: 0, seldepth: 0, score: 0, mate: null, nodes: 0, nps: 0, tbhits: 0, pv: [] };
  for (let i = 1; i < toks.length; i++) {
    const t = toks[i];
    if (t === 'depth' && i + 1 < toks.length) info.depth = parseInt(toks[++i], 10);
    else if (t === 'seldepth' && i + 1 < toks.length) info.seldepth = parseInt(toks[++i], 10);
    else if (t === 'multipv' && i + 1 < toks.length) info.multipv = parseInt(toks[++i], 10);
    else if (t === 'score' && i + 2 < toks.length) {
      const kind = toks[++i];
      const val = parseInt(toks[++i], 10);
      if (kind === 'mate') {
        info.mate = val;
        info.score = val > 0 ? 30000 - val : -30000 - val;
      } else {
        info.score = val;
      }
    } else if (t === 'nodes' && i + 1 < toks.length) info.nodes = parseInt(toks[++i], 10);
    else if (t === 'nps' && i + 1 < toks.length) info.nps = parseInt(toks[++i], 10);
    else if (t === 'tbhits' && i + 1 < toks.length) info.tbhits = parseInt(toks[++i], 10);
    else if (t === 'pv') {
      info.pv = toks.slice(i + 1);
      break;
    }
  }
  return info.depth > 0 ? info : null;
}

async function initWasm() {
  try {
    importScripts('aegis-wasm.js');
    if (typeof AegisCheckersWasm !== 'function') {
      throw new Error('AegisCheckersWasm factory not found');
    }
    wasmMod = await AegisCheckersWasm({
      print: (line) => {
        const info = parseInfoLine(line);
        if (info) {
          self.postMessage({ type: 'info', searchId: currentSearchId, info });
        }
      },
      printErr: () => {}
    });

    // Fetch NNUE v5 weights (v4/v3/v2/v1 fallback) and 4-piece retrograde TB in parallel
    const [nnueBuf, tbBuf] = await Promise.all([
      fetch('aegis-ck-v5.nnue').then(r => r.ok ? r.arrayBuffer() : null)
        .then(buf => buf || fetch('aegis-ck-v4.nnue').then(r => r.ok ? r.arrayBuffer() : null))
        .then(buf => buf || fetch('aegis-ck-v3.nnue').then(r => r.ok ? r.arrayBuffer() : null))
        .then(buf => buf || fetch('aegis-ck-v2.nnue').then(r => r.ok ? r.arrayBuffer() : null))
        .then(buf => buf || fetch('aegis-ck-v1.nnue').then(r => r.ok ? r.arrayBuffer() : null))
        .catch(() => null),
      fetch('aegis-4pc.tb').then(r => r.ok ? r.arrayBuffer() : null).catch(() => null)
    ]);

    if (nnueBuf && wasmMod.FS) {
      wasmMod.FS.writeFile('/aegis-ck-v5.nnue', new Uint8Array(nnueBuf));
    }
    if (tbBuf && wasmMod.FS) {
      wasmMod.FS.writeFile('/aegis-4pc.tb', new Uint8Array(tbBuf));
    }

    wasmMod.ccall('aegis_init', 'number', ['number'], [32]);

    if (nnueBuf) {
      nnueLoaded = wasmMod.ccall('aegis_load_nnue', 'number', ['string'], ['/aegis-ck-v5.nnue']) === 1;
    }
    if (tbBuf) {
      wasmMod.ccall('aegis_load_tb', 'number', ['string'], ['/aegis-4pc.tb']);
    }

    tbMaxPieces = wasmMod.ccall('aegis_tb_max_pieces', 'number', [], []);
    engineVersion = wasmMod.ccall('aegis_version', 'string', [], []);
    wasmReady = true;

    self.postMessage({
      type: 'ready',
      wasm: true,
      nnue: nnueLoaded,
      tbMaxPieces,
      version: engineVersion
    });
  } catch (err) {
    wasmReady = false;
    self.postMessage({
      type: 'ready',
      wasm: false,
      nnue: false,
      tbMaxPieces: 0,
      version: '1.0.0',
      error: String(err)
    });
  }
}

self.onmessage = async (e) => {
  const msg = e.data;
  if (msg.type === 'init') {
    await initWasm();
    return;
  }
  if (!wasmReady) {
    self.postMessage({ type: 'error', searchId: msg.searchId || 0, message: 'WASM engine not ready' });
    return;
  }

  if (msg.type === 'setOptions') {
    if (msg.multipv !== undefined) wasmMod.ccall('aegis_set_multipv', null, ['number'], [msg.multipv]);
    if (msg.rule40 !== undefined) wasmMod.ccall('aegis_set_rule40', null, ['number'], [msg.rule40 ? 1 : 0]);
    if (msg.ownBook !== undefined) wasmMod.ccall('aegis_set_book', null, ['number'], [msg.ownBook ? 1 : 0]);
    return;
  }

  if (msg.type === 'clearTT') {
    wasmMod.ccall('aegis_clear_tt', null, [], []);
    return;
  }

  if (msg.type === 'tbprobe') {
    const wdl = wasmMod.ccall('aegis_tb_probe', 'string', ['string'], [msg.fen]);
    const opening = wasmMod.ccall('aegis_opening_name', 'string', ['string'], [msg.fen]);
    self.postMessage({ type: 'tbprobe', id: msg.id, wdl, opening });
    return;
  }

  if (msg.type === 'search') {
    currentSearchId = msg.searchId || 0;
    if (msg.multipv !== undefined) wasmMod.ccall('aegis_set_multipv', null, ['number'], [msg.multipv]);
    if (msg.ownBook !== undefined) wasmMod.ccall('aegis_set_book', null, ['number'], [msg.ownBook ? 1 : 0]);

    const raw = wasmMod.ccall(
      'aegis_search', 'string',
      ['string', 'number', 'number', 'number', 'number', 'number', 'number'],
      [
        msg.fen,
        msg.maxDepth || 16,
        msg.movetimeMs || 0,
        msg.btimeMs || 0,
        msg.wtimeMs || 0,
        msg.bincMs || 0,
        msg.wincMs || 0
      ]
    );
    const parts = raw.split('|');
    self.postMessage({
      type: 'result',
      searchId: currentSearchId,
      bestMove: parts[0] || 'none',
      score: parseInt(parts[1] || '0', 10),
      depth: parseInt(parts[2] || '0', 10),
      nodes: parseInt(parts[3] || '0', 10),
      tbhits: parseInt(parts[4] || '0', 10),
      elapsedMs: parseInt(parts[5] || '0', 10),
      tbWdl: parts[6] || 'UNKNOWN',
      pv: parts[7] ? parts[7].trim().split(/\s+/).filter(Boolean) : []
    });
    return;
  }

  if (msg.type === 'solve') {
    currentSearchId = msg.searchId || 0;
    const raw = wasmMod.ccall(
      'aegis_solve', 'string',
      ['string', 'number', 'number'],
      [msg.fen, msg.maxDepth || 32, msg.movetimeMs || 4000]
    );
    const parts = raw.split('|');
    self.postMessage({
      type: 'solveResult',
      searchId: currentSearchId,
      outcome: parts[0] || 'UNKNOWN',
      bestMove: parts[1] || 'none',
      depth: parseInt(parts[2] || '0', 10),
      nodes: parseInt(parts[3] || '0', 10),
      tbhits: parseInt(parts[4] || '0', 10),
      elapsedMs: parseInt(parts[5] || '0', 10),
      pv: parts[6] ? parts[6].trim().split(/\s+/).filter(Boolean) : []
    });
  }
};
