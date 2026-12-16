// AegisCheckers Play, Analysis & Exact Solver Studio (vanilla JS + C++17 WASM Worker)

(() => {
  'use strict';

  // --- Board Helpers (32 dark squares, 0..31 -> PDN 1..32) ---
  const START_FEN = 'B:W21,22,23,24,25,26,27,28,29,30,31,32:B1,2,3,4,5,6,7,8,9,10,11,12';

  function sqToRC(sq) {
    const r = Math.floor(sq / 4);
    const c = (sq % 4) * 2 + (r % 2 === 0 ? 1 : 0);
    return [r, c];
  }

  function rcToSq(r, c) {
    if (r < 0 || r > 7 || c < 0 || c > 7 || (r + c) % 2 === 0) return -1;
    return r * 4 + Math.floor(c / 2);
  }

  function parseFen(fen) {
    const pieces = new Int8Array(32); // 0=empty, 1=bMan, 2=bKing, -1=wMan, -2=wKing
    const parts = fen.trim().split(':');
    if (parts.length < 3) return null;
    const side = parts[0].toUpperCase() === 'W' ? 'W' : 'B';
    let quietPlies = 0;
    for (let i = 1; i < parts.length; i++) {
      const p = parts[i];
      if (!p) continue;
      const head = p[0].toUpperCase();
      if (head === 'H') {
        quietPlies = parseInt(p.slice(1), 10) || 0;
        continue;
      }
      if (head !== 'B' && head !== 'W') return null;
      const sign = head === 'B' ? 1 : -1;
      const items = p.slice(1).split(',').filter(Boolean);
      for (const it of items) {
        const isK = it[0] === 'K' || it[0] === 'k';
        const num = parseInt(isK ? it.slice(1) : it, 10);
        if (isNaN(num) || num < 1 || num > 32) return null;
        pieces[num - 1] = sign * (isK ? 2 : 1);
      }
    }
    return { pieces, side, quietPlies };
  }

  function toFen(st) {
    const w = [], b = [];
    for (let i = 0; i < 32; i++) {
      const v = st.pieces[i];
      if (v < 0) w.push((v === -2 ? 'K' : '') + (i + 1));
      else if (v > 0) b.push((v === 2 ? 'K' : '') + (i + 1));
    }
    let fen = `${st.side}:W${w.join(',')}:B${b.join(',')}`;
    if (st.quietPlies > 0) fen += `:H${st.quietPlies}`;
    return fen;
  }

  function cloneState(st) {
    return { pieces: new Int8Array(st.pieces), side: st.side, quietPlies: st.quietPlies };
  }

  // Exact WCDF English Draughts legal move generator (matches C++ engine 100%)
  function generateMoves(st) {
    const sign = st.side === 'B' ? 1 : -1;
    const dirsAll = [[1, -1], [1, 1], [-1, -1], [-1, 1]];
    const captures = [];

    function extendJump(startSq, curSq, isKing, pieces, captured, path) {
      const [r, c] = sqToRC(curSq);
      const dirs = isKing ? dirsAll : (sign === 1 ? dirsAll.slice(0, 2) : dirsAll.slice(2, 4));
      let extended = false;

      for (const [dr, dc] of dirs) {
        const mid = rcToSq(r + dr, c + dc);
        const dst = rcToSq(r + 2 * dr, c + 2 * dc);
        if (mid < 0 || dst < 0) continue;
        if (pieces[mid] * sign >= 0) continue; // must be enemy
        if (captured.includes(mid)) continue;  // cannot jump same piece twice
        if (pieces[dst] !== 0 && dst !== startSq) continue;

        extended = true;
        const nextCap = [...captured, mid];
        const nextPath = [...path, dst];
        const promo = !isKing && ((sign === 1 && dst >= 28) || (sign === -1 && dst <= 3));
        if (promo) {
          captures.push({ from: startSq, to: dst, captured: nextCap, path: nextPath, isCapture: true, promo: true });
        } else {
          extendJump(startSq, dst, isKing, pieces, nextCap, nextPath);
        }
      }

      if (!extended && path.length > 0) {
        captures.push({ from: startSq, to: curSq, captured, path, isCapture: true, promo: false });
      }
    }

    for (let sq = 0; sq < 32; sq++) {
      if (st.pieces[sq] * sign <= 0) continue;
      const isKing = Math.abs(st.pieces[sq]) === 2;
      extendJump(sq, sq, isKing, st.pieces, [], []);
    }
    if (captures.length > 0) return captures;

    const quiets = [];
    for (let sq = 0; sq < 32; sq++) {
      if (st.pieces[sq] * sign <= 0) continue;
      const isKing = Math.abs(st.pieces[sq]) === 2;
      const [r, c] = sqToRC(sq);
      const dirs = isKing ? dirsAll : (sign === 1 ? dirsAll.slice(0, 2) : dirsAll.slice(2, 4));
      for (const [dr, dc] of dirs) {
        const dst = rcToSq(r + dr, c + dc);
        if (dst < 0 || st.pieces[dst] !== 0) continue;
        const promo = !isKing && ((sign === 1 && dst >= 28) || (sign === -1 && dst <= 3));
        quiets.push({ from: sq, to: dst, captured: [], path: [], isCapture: false, promo });
      }
    }
    return quiets;
  }

  function moveToPdn(m) {
    if (!m.isCapture) return `${m.from + 1}-${m.to + 1}`;
    return `${m.from + 1}x${m.path.map(s => s + 1).join('x')}`;
  }

  function applyMove(st, m) {
    const next = cloneState(st);
    const piece = next.pieces[m.from];
    const wasKing = Math.abs(piece) === 2;
    next.pieces[m.from] = 0;
    for (const c of m.captured) next.pieces[c] = 0;
    next.pieces[m.to] = m.promo ? (piece > 0 ? 2 : -2) : piece;
    next.quietPlies = (!wasKing || m.isCapture) ? 0 : (st.quietPlies + 1);
    next.side = st.side === 'B' ? 'W' : 'B';
    return next;
  }

  function findMoveByPdn(st, pdn) {
    const moves = generateMoves(st);
    let m = moves.find(mv => moveToPdn(mv) === pdn);
    if (!m) {
      m = moves.find(mv => `${mv.from + 1}${mv.isCapture ? 'x' : '-'}${mv.to + 1}` === pdn);
    }
    return m || null;
  }

  // --- Studio State ---
  let state = parseFen(START_FEN);
  let history = [{ fen: START_FEN, move: null, pdn: null, evalCp: 0 }];
  let viewIdx = 0;
  let flipped = false;
  let selectedSq = -1;
  let activeTab = 'play';
  let gameOver = false;
  let gameResultText = '';

  let clocks = { B: 300000, W: 300000 };
  let tcInc = 0;
  let clockInterval = null;
  let lastTick = 0;

  let worker = null;
  let wasmReady = false;
  let searchSeq = 0;
  let pvLines = {};
  let arrows = [];
  let reviewing = false;

  // --- DOM Refs ---
  const $ = id => document.getElementById(id);
  const boardGrid = $('boardGrid');
  const arrowLayer = $('arrowLayer');

  function currentViewState() {
    return parseFen(history[viewIdx].fen);
  }

  function isLiveView() {
    return viewIdx === history.length - 1;
  }

  function formatClock(ms) {
    if (ms <= 0) return '00:00';
    const totalSec = Math.ceil(ms / 1000);
    const m = Math.floor(totalSec / 60);
    const s = totalSec % 60;
    return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
  }

  function formatScore(cp, side) {
    // Convert side-to-move cp into Black-relative display
    const bcp = side === 'B' ? cp : -cp;
    if (Math.abs(bcp) >= 29000) return bcp > 0 ? '+WIN' : '-WIN';
    if (Math.abs(bcp) >= 19000) return bcp > 0 ? 'TB+' : 'TB-';
    const val = (bcp / 100).toFixed(2);
    return bcp > 0 ? `+${val}` : val;
  }

  function updateEvalBar(blackCp, tbWdl, side) {
    let pct = 50;
    let label = '0.0';
    if (tbWdl === 'WIN' || tbWdl === 'LOSS') {
      const blackWins = (tbWdl === 'WIN' && side === 'B') || (tbWdl === 'LOSS' && side === 'W');
      pct = blackWins ? 96 : 4;
      label = blackWins ? 'TB+' : 'TB-';
    } else if (tbWdl === 'DRAW') {
      pct = 50;
      label = 'TB=';
    } else {
      const clamped = Math.max(-600, Math.min(600, blackCp));
      pct = 50 + (clamped / 600) * 46;
      label = (blackCp >= 0 ? '+' : '') + (blackCp / 100).toFixed(1);
    }
    // evalFill represents bottom side (Black if not flipped, White if flipped)
    const fillPct = flipped ? (100 - pct) : pct;
    $('evalFill').style.height = `${Math.max(4, Math.min(96, fillPct))}%`;
    $('evalBot').textContent = fillPct >= 50 ? label : '';
    $('evalTop').textContent = fillPct < 50 ? label : '';
  }

  function renderArrows() {
    arrowLayer.innerHTML = '';
    if (!arrows.length) return;
    const defs = document.createElementNS('http://www.w3.org/2000/svg', 'defs');
    const colors = ['#38bdf8', '#22c55e', '#f59e0b'];
    colors.forEach((col, i) => {
      const marker = document.createElementNS('http://www.w3.org/2000/svg', 'marker');
      marker.setAttribute('id', `ah-${i}`);
      marker.setAttribute('markerWidth', '4');
      marker.setAttribute('markerHeight', '4');
      marker.setAttribute('refX', '2.6');
      marker.setAttribute('refY', '2');
      marker.setAttribute('orient', 'auto');
      const poly = document.createElementNS('http://www.w3.org/2000/svg', 'polygon');
      poly.setAttribute('points', '0 0, 4 2, 0 4');
      poly.setAttribute('fill', col);
      marker.appendChild(poly);
      defs.appendChild(marker);
    });
    arrowLayer.appendChild(defs);

    arrows.forEach((a, idx) => {
      const [r1, c1] = sqToRC(a.from);
      const [r2, c2] = sqToRC(a.to);
      const vr1 = flipped ? 7 - r1 : r1;
      const vc1 = flipped ? 7 - c1 : c1;
      const vr2 = flipped ? 7 - r2 : r2;
      const vc2 = flipped ? 7 - c2 : c2;
      const x1 = vc1 * 100 + 50, y1 = vr1 * 100 + 50;
      const x2 = vc2 * 100 + 50, y2 = vr2 * 100 + 50;
      const dx = x2 - x1, dy = y2 - y1;
      const len = Math.hypot(dx, dy) || 1;
      const ex = x2 - (dx / len) * 22;
      const ey = y2 - (dy / len) * 22;

      const line = document.createElementNS('http://www.w3.org/2000/svg', 'line');
      line.setAttribute('x1', x1);
      line.setAttribute('y1', y1);
      line.setAttribute('x2', ex);
      line.setAttribute('y2', ey);
      line.setAttribute('stroke', colors[idx % colors.length]);
      line.setAttribute('stroke-width', idx === 0 ? '14' : '10');
      line.setAttribute('stroke-opacity', idx === 0 ? '0.78' : '0.52');
      line.setAttribute('stroke-linecap', 'round');
      line.setAttribute('marker-end', `url(#ah-${idx % colors.length})`);
      arrowLayer.appendChild(line);
    });
  }

  function renderBoard() {
    const st = currentViewState();
    const legal = isLiveView() && !gameOver ? generateMoves(st) : [];
    const hasCap = legal.length > 0 && legal[0].isCapture;
    const forcedSources = new Set(hasCap ? legal.map(m => m.from) : []);
    const targetsForSel = new Map();
    if (selectedSq >= 0) {
      for (const m of legal) {
        if (m.from === selectedSq) {
          targetsForSel.set(m.to, m);
        }
      }
    }
    const lastMove = history[viewIdx].move;
    const showCoords = $('optCoords').checked;

    boardGrid.innerHTML = '';
    for (let vr = 0; vr < 8; vr++) {
      for (let vc = 0; vc < 8; vc++) {
        const r = flipped ? 7 - vr : vr;
        const c = flipped ? 7 - vc : vc;
        const isDark = (r + c) % 2 === 1;
        const sq = isDark ? rcToSq(r, c) : -1;

        const cell = document.createElement('div');
        cell.className = 'sq ' + (isDark ? 'dark' : 'light');

        if (isDark) {
          if (lastMove && (lastMove.from === sq || lastMove.to === sq)) cell.classList.add('last');
          if (sq === selectedSq) cell.classList.add('selected');
          else if (forcedSources.has(sq)) cell.classList.add('forced-src');

          if (showCoords) {
            const num = document.createElement('span');
            num.className = 'sq-num';
            num.textContent = String(sq + 1);
            cell.appendChild(num);
          }

          const piece = st.pieces[sq];
          if (piece !== 0) {
            const disc = document.createElement('div');
            disc.className = 'checker ' + (piece > 0 ? 'black' : 'white');
            if (Math.abs(piece) === 2) {
              disc.innerHTML = `<svg class="crown" viewBox="0 0 24 24" fill="${piece > 0 ? '#fde047' : '#d97706'}"><path d="M5 16L3 5l5.5 5L12 4l3.5 6L21 5l-2 11H5zm14 3c0 .6-.4 1-1 1H6c-.6 0-1-.4-1-1v-1h14v1z"/></svg>`;
            }
            cell.appendChild(disc);
          }

          if (targetsForSel.has(sq)) {
            const hint = document.createElement('div');
            hint.className = 'sq-hint' + (targetsForSel.get(sq).isCapture ? ' capture' : '');
            cell.appendChild(hint);
          }

          cell.addEventListener('click', () => onSquareClick(sq));
        }

        boardGrid.appendChild(cell);
      }
    }

    renderArrows();
    renderPlayerBars(st);
    renderMovesList();
    renderEvalGraph();
  }

  function renderPlayerBars(st) {
    let bm = 0, bk = 0, wm = 0, wk = 0;
    for (let i = 0; i < 32; i++) {
      if (st.pieces[i] === 1) bm++;
      else if (st.pieces[i] === 2) bk++;
      else if (st.pieces[i] === -1) wm++;
      else if (st.pieces[i] === -2) wk++;
    }
    const bMat = bm + bk * 1.75;
    const wMat = wm + wk * 1.75;
    const diff = Math.round(bMat - wMat);

    const topIsWhite = !flipped;
    $('topSwatch').className = 'piece-swatch ' + (topIsWhite ? 'white' : 'black');
    $('botSwatch').className = 'piece-swatch ' + (topIsWhite ? 'black' : 'white');

    const playSide = $('sideSelect').value;
    const bName = playSide === 'B' ? 'You (Black)' : (playSide === 'both' ? 'Black' : 'AegisCheckers');
    const wName = playSide === 'W' ? 'You (White)' : (playSide === 'both' ? 'White' : 'AegisCheckers');
    $('topName').textContent = topIsWhite ? wName : bName;
    $('botName').textContent = topIsWhite ? bName : wName;

    $('topMat').textContent = topIsWhite ? (diff < 0 ? `+${-diff}` : '') : (diff > 0 ? `+${diff}` : '');
    $('botMat').textContent = topIsWhite ? (diff > 0 ? `+${diff}` : '') : (diff < 0 ? `+${-diff}` : '');

    $('topDot').classList.toggle('active', !gameOver && st.side === (topIsWhite ? 'W' : 'B'));
    $('botDot').classList.toggle('active', !gameOver && st.side === (topIsWhite ? 'B' : 'W'));

    const unlimited = $('tcSelect').value === '0,0';
    const topColor = topIsWhite ? 'W' : 'B';
    const botColor = topIsWhite ? 'B' : 'W';
    $('topClock').textContent = unlimited ? '∞' : formatClock(clocks[topColor]);
    $('botClock').textContent = unlimited ? '∞' : formatClock(clocks[botColor]);
    $('topClock').classList.toggle('running', !unlimited && !gameOver && st.side === topColor);
    $('botClock').classList.toggle('running', !unlimited && !gameOver && st.side === botColor);
  }

  function renderMovesList() {
    const box = $('movesBox');
    box.innerHTML = '';
    for (let i = 1; i < history.length; i += 2) {
      const num = document.createElement('div');
      num.className = 'mv-num';
      num.textContent = `${Math.floor((i + 1) / 2)}.`;
      box.appendChild(num);

      for (let j = 0; j < 2; j++) {
        const idx = i + j;
        const cell = document.createElement('div');
        cell.className = 'mv-cell' + (idx === viewIdx ? ' active' : '');
        if (idx < history.length) {
          const badge = history[idx].badge ? ` ${history[idx].badge}` : '';
          cell.textContent = history[idx].pdn + badge;
          cell.addEventListener('click', () => {
            viewIdx = idx;
            selectedSq = -1;
            arrows = [];
            renderBoard();
            probeCurrentPos();
          });
        }
        box.appendChild(cell);
      }
    }
    box.scrollTop = box.scrollHeight;
  }

  function renderEvalGraph() {
    const svg = $('evalGraph');
    if (history.length < 2) {
      svg.innerHTML = '<line x1="0" y1="34" x2="360" y2="34" stroke="#334768" stroke-dasharray="3 3"/>';
      return;
    }
    const pts = history.map((h, i) => {
      const x = (i / Math.max(1, history.length - 1)) * 360;
      const cp = Math.max(-500, Math.min(500, h.evalCp || 0));
      const y = 34 - (cp / 500) * 30;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    });
    svg.innerHTML = `
      <line x1="0" y1="34" x2="360" y2="34" stroke="#334768" stroke-dasharray="3 3"/>
      <polyline fill="none" stroke="#38bdf8" stroke-width="2" points="${pts.join(' ')}"/>
    `;
  }

  function updateStatus() {
    if (gameOver) {
      $('statusText').textContent = gameResultText;
      return;
    }
    const st = currentViewState();
    const legal = generateMoves(st);
    const hasCap = legal.length > 0 && legal[0].isCapture;
    $('statusText').textContent = `${st.side === 'B' ? 'Black' : 'White'} to move${hasCap ? ' (Forced Jump!)' : ''}`;
  }

  function isHumanTurn() {
    if (activeTab !== 'play') return true;
    const playSide = $('sideSelect').value;
    if (playSide === 'both') return true;
    return state.side === playSide;
  }

  function onSquareClick(sq) {
    if (!isLiveView() || gameOver) return;
    if (activeTab === 'play' && !isHumanTurn()) return;

    const legal = generateMoves(state);
    if (selectedSq >= 0) {
      const matching = legal.filter(m => m.from === selectedSq && m.to === sq);
      if (matching.length > 0) {
        makeMoveAndContinue(matching[0]);
        return;
      }
    }

    const sign = state.side === 'B' ? 1 : -1;
    if (state.pieces[sq] * sign > 0 && legal.some(m => m.from === sq)) {
      selectedSq = sq;
    } else {
      selectedSq = -1;
    }
    renderBoard();
  }

  function makeMoveAndContinue(move) {
    const pdn = moveToPdn(move);
    const prevSide = state.side;
    state = applyMove(state, move);
    if ($('tcSelect').value !== '0,0' && tcInc > 0) {
      clocks[prevSide] += tcInc;
    }
    const fen = toFen(state);
    history.push({ fen, move, pdn, evalCp: history[history.length - 1].evalCp || 0 });
    viewIdx = history.length - 1;
    selectedSq = -1;
    arrows = [];

    // Check game termination
    const nextLegal = generateMoves(state);
    if (nextLegal.length === 0) {
      gameOver = true;
      gameResultText = `${prevSide === 'B' ? 'Black' : 'White'} wins! (No legal moves)`;
      stopClock();
    } else if (state.quietPlies >= 80) {
      gameOver = true;
      gameResultText = 'Draw by 40-move rule';
      stopClock();
    }

    renderBoard();
    updateStatus();
    probeCurrentPos();

    if (!gameOver && activeTab === 'play' && !isHumanTurn()) {
      requestEngineMove();
    } else if (!gameOver && activeTab === 'analyze') {
      runAnalysis();
    }
  }

  function probeCurrentPos() {
    if (!wasmReady) return;
    worker.postMessage({ type: 'tbprobe', id: ++searchSeq, fen: history[viewIdx].fen });
  }

  function requestEngineMove() {
    if (!wasmReady || gameOver) return;
    const [dStr, tStr] = $('levelSelect').value.split(',');
    const maxDepth = parseInt(dStr, 10) || 12;
    const movetimeMs = parseInt(tStr, 10) || 500;
    const id = ++searchSeq;
    $('statusText').textContent = 'AegisCheckers thinking...';
    worker.postMessage({
      type: 'search',
      searchId: id,
      fen: toFen(state),
      maxDepth,
      movetimeMs,
      multipv: 1,
      ownBook: $('optBook').checked
    });
  }

  function runAnalysis() {
    if (!wasmReady) return;
    pvLines = {};
    arrows = [];
    const mpv = parseInt($('multipvSelect').value, 10) || 3;
    const id = ++searchSeq;
    worker.postMessage({
      type: 'search',
      searchId: id,
      fen: history[viewIdx].fen,
      maxDepth: 20,
      movetimeMs: 1800,
      multipv: mpv,
      ownBook: false
    });
  }

  async function runGameReview() {
    if (!wasmReady || reviewing || history.length < 2) return;
    reviewing = true;
    $('btnReview').disabled = true;
    $('reviewSummary').textContent = 'Reviewing game ply-by-ply with WASM + NNUE + 4pc TB...';

    let bAcc = [], wAcc = [];
    for (let i = 0; i < history.length; i++) {
      const fen = history[i].fen;
      const st = parseFen(fen);
      const res = await new Promise(resolve => {
        const id = ++searchSeq;
        const handler = (e) => {
          if (e.data.type === 'result' && e.data.searchId === id) {
            worker.removeEventListener('message', handler);
            resolve(e.data);
          }
        };
        worker.addEventListener('message', handler);
        worker.postMessage({ type: 'search', searchId: id, fen, maxDepth: 10, movetimeMs: 120, multipv: 1, ownBook: false });
      });
      const bcp = st.side === 'B' ? res.score : -res.score;
      history[i].evalCp = bcp;

      if (i > 0) {
        const prevBcp = history[i - 1].evalCp || 0;
        const moverWasBlack = (parseFen(history[i - 1].fen).side === 'B');
        const loss = moverWasBlack ? Math.max(0, prevBcp - bcp) : Math.max(0, bcp - prevBcp);
        const acc = Math.max(0, Math.min(100, 100 * Math.exp(-loss / 140)));
        if (moverWasBlack) bAcc.push(acc); else wAcc.push(acc);
        if (loss <= 15) history[i].badge = '★';
        else if (loss >= 150) history[i].badge = '??';
        else if (loss >= 75) history[i].badge = '?';
        else if (loss >= 35) history[i].badge = '?!';
        else history[i].badge = '';
      }
      renderMovesList();
      renderEvalGraph();
    }

    const avg = arr => arr.length ? (arr.reduce((a, b) => a + b, 0) / arr.length).toFixed(1) : '-';
    $('reviewSummary').textContent = `Review complete — Black Accuracy: ${avg(bAcc)}% | White Accuracy: ${avg(wAcc)}%`;
    reviewing = false;
    $('btnReview').disabled = false;
  }

  function startClock() {
    stopClock();
    if ($('tcSelect').value === '0,0') return;
    lastTick = performance.now();
    clockInterval = setInterval(() => {
      if (gameOver || activeTab !== 'play') return;
      const now = performance.now();
      const dt = now - lastTick;
      lastTick = now;
      clocks[state.side] = Math.max(0, clocks[state.side] - dt);
      if (clocks[state.side] <= 0) {
        gameOver = true;
        gameResultText = `${state.side === 'B' ? 'White' : 'Black'} wins on time!`;
        stopClock();
        updateStatus();
      }
      renderPlayerBars(currentViewState());
    }, 100);
  }

  function stopClock() {
    if (clockInterval) {
      clearInterval(clockInterval);
      clockInterval = null;
    }
  }

  function resetGame(fen = START_FEN) {
    const parsed = parseFen(fen);
    if (!parsed) return;
    state = parsed;
    history = [{ fen: toFen(state), move: null, pdn: null, evalCp: 0 }];
    viewIdx = 0;
    selectedSq = -1;
    gameOver = false;
    gameResultText = '';
    arrows = [];
    pvLines = {};

    const [sec, inc] = $('tcSelect').value.split(',').map(Number);
    clocks = { B: sec * 1000, W: sec * 1000 };
    tcInc = inc * 1000;
    if (wasmReady) worker.postMessage({ type: 'clearTT' });

    flipped = ($('sideSelect').value === 'W');
    renderBoard();
    updateStatus();
    updateEvalBar(0, 'UNKNOWN', state.side);
    probeCurrentPos();
    startClock();

    if (activeTab === 'play' && !isHumanTurn()) {
      requestEngineMove();
    }
  }

  // --- Worker Setup ---
  function initWorker() {
    worker = new Worker('engine-worker.js');
    worker.onmessage = (e) => {
      const msg = e.data;
      if (msg.type === 'ready') {
        wasmReady = msg.wasm;
        $('verBadge').textContent = `v${msg.version}`;
        if (msg.wasm) {
          $('engineBadge').textContent = `WASM${msg.nnue ? ' + NNUE' : ' + HCE'} + ${msg.tbMaxPieces}pc TB`;
          $('engineBadge').classList.add('ok');
          probeCurrentPos();
          if (activeTab === 'play' && !isHumanTurn() && !gameOver) {
            requestEngineMove();
          }
        } else {
          $('engineBadge').textContent = 'WASM unavailable';
        }
        return;
      }

      if (msg.type === 'tbprobe') {
        const badge = $('tbBadge');
        if (msg.wdl && msg.wdl !== 'UNKNOWN') {
          badge.innerHTML = `<span class="tb-pill ${msg.wdl}">TB ${msg.wdl}</span>`;
        } else {
          badge.innerHTML = '';
        }
        if (msg.opening) $('openingLabel').textContent = msg.opening;
        return;
      }

      if (msg.type === 'info' && msg.searchId === searchSeq) {
        const info = msg.info;
        $('stDepth').textContent = `${info.depth}/${info.seldepth}`;
        $('stNps').textContent = `${(info.nodes / 1000).toFixed(1)}k (${(info.nps / 1000).toFixed(0)}k/s)`;
        $('stTb').textContent = String(info.tbhits);

        pvLines[info.multipv] = info;
        if (activeTab === 'analyze') {
          renderPvLines();
        }
        if (info.multipv === 1) {
          const st = currentViewState();
          const bcp = st.side === 'B' ? info.score : -info.score;
          updateEvalBar(bcp, 'UNKNOWN', st.side);
        }
        return;
      }

      if (msg.type === 'result' && msg.searchId === searchSeq) {
        const st = currentViewState();
        const bcp = st.side === 'B' ? msg.score : -msg.score;
        history[viewIdx].evalCp = bcp;
        updateEvalBar(bcp, msg.tbWdl, st.side);
        $('stDepth').textContent = String(msg.depth);
        $('stTb').textContent = String(msg.tbhits);

        if (activeTab === 'play' && !isHumanTurn() && !gameOver && msg.bestMove !== 'none') {
          const mv = findMoveByPdn(state, msg.bestMove);
          if (mv) makeMoveAndContinue(mv);
        }
        return;
      }

      if (msg.type === 'solveResult' && msg.searchId === searchSeq) {
        $('btnSolve').disabled = false;
        const out = msg.outcome;
        const pvStr = msg.pv.slice(0, 8).join(' ');
        $('solveOutput').innerHTML = `
          <span><strong>${out === 'UNKNOWN' ? 'UNPROVEN' : 'PROVEN ' + out}</strong> · Best: <code>${msg.bestMove}</code> (d${msg.depth}, ${msg.tbhits} TB hits, ${msg.elapsedMs}ms)${pvStr ? `<br/>PV: ${pvStr}` : ''}</span>
        `;
        if (msg.bestMove !== 'none') {
          const mv = findMoveByPdn(currentViewState(), msg.bestMove);
          if (mv) {
            arrows = [{ from: mv.from, to: mv.to }];
            renderArrows();
          }
        }
      }
    };
    worker.postMessage({ type: 'init' });
  }

  function renderPvLines() {
    const list = $('pvList');
    const st = currentViewState();
    const keys = Object.keys(pvLines).map(Number).sort((a, b) => a - b);
    list.innerHTML = '';
    arrows = [];

    keys.forEach((k) => {
      const info = pvLines[k];
      const item = document.createElement('div');
      item.className = 'pv-item';
      item.innerHTML = `<span class="pv-score">${formatScore(info.score, st.side)}</span><span class="pv-moves">${info.pv.join(' ')}</span>`;
      if (info.pv.length > 0) {
        const mv = findMoveByPdn(st, info.pv[0]);
        if (mv) {
          arrows.push({ from: mv.from, to: mv.to });
          item.addEventListener('click', () => {
            if (isLiveView()) makeMoveAndContinue(mv);
          });
        }
      }
      list.appendChild(item);
    });
    renderArrows();
  }

  // --- UI Event Listeners ---
  document.querySelectorAll('.tab-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      activeTab = btn.dataset.tab;
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.toggle('active', b === btn));
      ['play', 'analyze', 'solve'].forEach(t => $(`tab-${t}`).classList.toggle('hidden', t !== activeTab));
      arrows = [];
      renderArrows();
      if (activeTab === 'analyze') runAnalysis();
    });
  });

  $('themeSelect').addEventListener('change', (e) => {
    document.documentElement.setAttribute('data-theme', e.target.value);
  });
  $('optCoords').addEventListener('change', renderBoard);
  $('btnNewGame').addEventListener('click', () => resetGame(START_FEN));
  $('sideSelect').addEventListener('change', () => resetGame(START_FEN));
  $('tcSelect').addEventListener('change', () => resetGame(START_FEN));
  $('btnFlip').addEventListener('click', () => { flipped = !flipped; renderBoard(); });
  $('btnResign').addEventListener('click', () => {
    if (gameOver) return;
    gameOver = true;
    gameResultText = `${state.side === 'B' ? 'White' : 'Black'} wins by resignation`;
    stopClock();
    updateStatus();
  });
  $('btnUndo').addEventListener('click', () => {
    if (history.length <= 1) return;
    const steps = ($('sideSelect').value !== 'both' && history.length >= 3) ? 2 : 1;
    history.splice(history.length - steps, steps);
    state = parseFen(history[history.length - 1].fen);
    viewIdx = history.length - 1;
    gameOver = false;
    selectedSq = -1;
    arrows = [];
    renderBoard();
    updateStatus();
    probeCurrentPos();
  });

  $('btnAnalyze').addEventListener('click', runAnalysis);
  $('btnReview').addEventListener('click', runGameReview);
  $('multipvSelect').addEventListener('change', runAnalysis);

  $('btnSolve').addEventListener('click', () => {
    if (!wasmReady) return;
    $('btnSolve').disabled = true;
    $('solveOutput').textContent = 'Running exact WDL proof solver...';
    const id = ++searchSeq;
    worker.postMessage({ type: 'solve', searchId: id, fen: history[viewIdx].fen, maxDepth: 32, movetimeMs: 4000 });
  });

  document.querySelectorAll('.preset-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      $('fenInput').value = btn.dataset.fen;
      resetGame(btn.dataset.fen);
    });
  });
  $('btnLoadFen').addEventListener('click', () => {
    const f = $('fenInput').value.trim();
    if (f) resetGame(f);
  });

  $('btnNavStart').addEventListener('click', () => { viewIdx = 0; selectedSq = -1; arrows = []; renderBoard(); probeCurrentPos(); });
  $('btnNavPrev').addEventListener('click', () => { if (viewIdx > 0) { viewIdx--; selectedSq = -1; arrows = []; renderBoard(); probeCurrentPos(); } });
  $('btnNavNext').addEventListener('click', () => { if (viewIdx < history.length - 1) { viewIdx++; selectedSq = -1; arrows = []; renderBoard(); probeCurrentPos(); } });
  $('btnNavEnd').addEventListener('click', () => { viewIdx = history.length - 1; selectedSq = -1; arrows = []; renderBoard(); probeCurrentPos(); });

  $('btnCopyFen').addEventListener('click', () => navigator.clipboard?.writeText(history[viewIdx].fen));
  $('btnCopyPdn').addEventListener('click', () => {
    const pdn = history.slice(1).map((h, i) => (i % 2 === 0 ? `${Math.floor(i / 2) + 1}. ` : '') + h.pdn).join(' ');
    navigator.clipboard?.writeText(pdn);
  });

  // Boot
  renderBoard();
  updateStatus();
  initWorker();
})();
