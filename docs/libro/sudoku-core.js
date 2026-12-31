// Nucleo sudoku del libro web WSP-Lang: deduccion por pares
// (fila/columna/caja, la regla heredada de 8 bytes) con el
// por que de cada paso, y busqueda MRV declarada como arnes
// cuando ninguna celda tiene un solo candidato.
// Sin dependencias: corre igual en el navegador y en node,
// para que lo que se ve en la web sea lo que se verifica.
(function (global) {
  "use strict";

  function peersOf(r, c) {
    var peers = [], seen = {};
    function add(rr, cc, via) {
      if (rr === r && cc === c) return;
      var k = rr * 9 + cc;
      if (!seen[k]) { seen[k] = via; peers.push([rr, cc, via]); }
    }
    for (var i = 0; i < 9; i++) { add(r, i, "fila"); add(i, c, "columna"); }
    var br = Math.floor(r / 3) * 3, bc = Math.floor(c / 3) * 3;
    for (var dr = 0; dr < 3; dr++)
      for (var dc = 0; dc < 3; dc++) add(br + dr, bc + dc, "caja");
    return peers;
  }

  var PEERS = [];
  for (var r0 = 0; r0 < 9; r0++)
    for (var c0 = 0; c0 < 9; c0++) PEERS.push(peersOf(r0, c0));

  function candidates(board, r, c, peerMap) {
    var used = {};
    var peers = peerMap ? peerMap[r * 9 + c] : PEERS[r * 9 + c];
    for (var i = 0; i < peers.length; i++) {
      var v = board[peers[i][0]][peers[i][1]];
      if (v) used[v] = peers[i];
    }
    var cand = [];
    for (var d = 1; d <= 9; d++) if (!used[d]) cand.push(d);
    return { cand: cand, used: used };
  }

  // Traza paso a paso: [{r,c,d,kind,why}] kind='deduce' lleva
  // why: {digitoDescartado: [fila, columna, via]} cubriendo los
  // otros 8 digitos; kind='busqueda' es el arnes MRV declarado.
  function solveTrace(puzzle, peerMap) {
    var board = puzzle.map(function (row) { return row.slice(); });
    var steps = [];

    function propagate() {
      var progressed = true;
      while (progressed) {
        progressed = false;
        for (var r = 0; r < 9; r++) {
          for (var c = 0; c < 9; c++) {
            if (board[r][c]) continue;
            var info = candidates(board, r, c, peerMap);
            if (info.cand.length === 0) return false;
            if (info.cand.length === 1) {
              var d = info.cand[0], why = {};
              for (var x = 1; x <= 9; x++)
                if (x !== d) why[x] = info.used[x];
              board[r][c] = d;
              steps.push({ r: r, c: c, d: d, kind: "deduce",
                           why: why });
              progressed = true;
            }
          }
        }
      }
      return true;
    }

    function search() {
      var savedBoard = board.map(function (row) { return row.slice(); });
      var savedSteps = steps.length;
      if (!propagate()) { restore(savedBoard, savedSteps); return false; }
      // Celda vacia con menos candidatos (MRV, arnes declarado)
      var best = null;
      for (var r = 0; r < 9; r++)
        for (var c = 0; c < 9; c++) {
          if (board[r][c]) continue;
          var cand = candidates(board, r, c, peerMap).cand;
          if (!best || cand.length < best.cand.length)
            best = { r: r, c: c, cand: cand };
        }
      if (!best) return true; // tablero completo
      for (var i = 0; i < best.cand.length; i++) {
        var b2 = board.map(function (row) { return row.slice(); });
        var s2 = steps.length;
        board[best.r][best.c] = best.cand[i];
        steps.push({ r: best.r, c: best.c, d: best.cand[i],
                     kind: "busqueda", why: null });
        if (search()) return true;
        restore(b2, s2);
      }
      restore(savedBoard, savedSteps);
      return false;
    }
    function restore(b, s) {
      board = b.map(function (row) { return row.slice(); });
      steps.length = s;
    }

    var ok = search();
    return { ok: ok, solution: board, steps: steps };
  }

  var api = { peersOf: peersOf, candidates: candidates,
              solveTrace: solveTrace };
  if (typeof module !== "undefined" && module.exports)
    module.exports = api;
  global.SudokuCore = api;
})(typeof window !== "undefined" ? window : globalThis);
