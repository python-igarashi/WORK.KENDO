/**
 * 剣道大会 試合結果入力 Web アプリ
 *
 * - トーナメント表は Web ページ（Index.html）のブラウザ側で描画する。
 * - このスプレッドシートには「トーナメント構造（_トーナメント）」と「試合結果」を保存する。
 * - 初期化は Web ページの「管理」から Excel ファイル（Tournament_*.xlsx）を指定して行う。
 *
 * スクリプト プロパティ（プロジェクトの設定 → スクリプト プロパティ）:
 *   ADMIN_PIN : 初期化に必要な管理用の暗証番号（必須）
 *   INPUT_PIN : 結果入力に必要な暗証番号（空なら URL を知っている人は誰でも入力可）
 *
 * Web ページから呼べるのは末尾に _ が付いていない関数（doGet / getState / saveResult / checkPin / initialize）だけ。
 */

var BRACKET_SHEET = '_トーナメント';
var RESULT_SHEET = '試合結果';
var CHUNK = 40000;   // 1セルに入れる JSON の最大文字数（セルの上限は 50,000 文字）
var RHEADER = ['部門', '試合', '赤(上)の選手', '白(下)の選手', '勝者',
  '赤1', '赤2', '赤3', '白1', '白2', '白3', '更新日時'];
var RC = { DIV: 0, NO: 1, UPPER: 2, LOWER: 3, WIN: 4, U: 5, L: 8, TIME: 11 };
var MARKS = ['メ', 'コ', 'ド', 'ツ', '反', '△'];
var WINS = ['', '赤', '白'];

// ---------------------------------------------------------------- 画面

function doGet(e) {
  return HtmlService.createHtmlOutputFromFile('Index')
    .setTitle('試合結果入力')
    .addMetaTag('viewport', 'width=device-width, initial-scale=1');
}

// ---------------------------------------------------------------- Web ページから呼ぶ関数

/** 現在の状態を返す。トーナメント構造は、版が変わったときだけ送る。 */
function getState(pin, knownVersion) {
  var ss = SpreadsheetApp.getActiveSpreadsheet();
  var props = PropertiesService.getScriptProperties();
  var version = props.getProperty('BRACKET_VERSION') || '';
  var res = {
    version: version,
    needPin: !!props.getProperty('INPUT_PIN'),
    canEdit: canEdit_(pin),
    results: readResults_(ss),
    serverTime: now_()
  };
  if (version && version !== knownVersion) res.bracket = readBracket_(ss);
  return res;
}

/** 入力用の暗証番号が正しいか。 */
function checkPin(pin) {
  return canEdit_(pin);
}

/**
 * 1試合ぶんの結果を保存する。
 * data = { w: '' | '赤' | '白', u: ['メ', '〇コ', ...], l: [...] }
 */
function saveResult(pin, version, div, no, data) {
  if (!canEdit_(pin)) throw new Error('暗証番号が違います。');
  var lock = LockService.getScriptLock();
  lock.waitLock(20000);
  try {
    var ss = SpreadsheetApp.getActiveSpreadsheet();
    var props = PropertiesService.getScriptProperties();
    var cur = props.getProperty('BRACKET_VERSION') || '';
    if (version !== cur) throw new Error('トーナメント表が初期化し直されています。画面を再読み込みしてください。');
    var sheet = ss.getSheetByName(RESULT_SHEET);
    if (!sheet || sheet.getLastRow() < 2) throw new Error('試合結果シートがありません。初期化してください。');
    var values = sheet.getRange(2, 1, sheet.getLastRow() - 1, RHEADER.length).getValues();
    var target = null;
    for (var i = 0; i < values.length; i++) {
      if (String(values[i][RC.DIV]) === String(div) && Number(values[i][RC.NO]) === Number(no)) { target = values[i]; break; }
    }
    if (!target) throw new Error(div + ' 第' + no + '試合 が見つかりません。');
    var d = normalizeResult_(data);
    target[RC.WIN] = d.w;
    for (var k = 0; k < 3; k++) {
      target[RC.U + k] = d.u[k] || '';
      target[RC.L + k] = d.l[k] || '';
    }
    target[RC.TIME] = now_();
    fillNames_(readBracket_(ss), values);
    sheet.getRange(2, 1, values.length, RHEADER.length).setValues(values);
    SpreadsheetApp.flush();
    return { version: cur, results: rowsToResults_(values), serverTime: now_() };
  } finally {
    lock.releaseLock();
  }
}

/**
 * Excel から読み取ったトーナメント構造で初期化する。
 * keepResults = true なら、部門と試合番号が同じ試合の結果を引き継ぐ。
 */
function initialize(adminPin, payload, keepResults) {
  var props = PropertiesService.getScriptProperties();
  var admin = props.getProperty('ADMIN_PIN');
  if (!admin) throw new Error('スクリプト プロパティ ADMIN_PIN が設定されていません。');
  if (String(adminPin || '') !== admin) throw new Error('管理用の暗証番号が違います。');
  validatePayload_(payload);

  var lock = LockService.getScriptLock();
  lock.waitLock(30000);
  try {
    var ss = SpreadsheetApp.getActiveSpreadsheet();
    var old = keepResults ? readResults_(ss) : {};

    // トーナメント構造（JSON を分割して A 列に保存）
    var bs = ss.getSheetByName(BRACKET_SHEET) || ss.insertSheet(BRACKET_SHEET);
    bs.clear();
    var json = JSON.stringify(payload);
    var chunks = [];
    for (var p = 0; p < json.length; p += CHUNK) chunks.push([json.substring(p, p + CHUNK)]);
    bs.getRange(1, 1, chunks.length, 1).setValues(chunks);
    bs.hideSheet();

    // 試合結果（全部門の全試合を1行ずつ）
    var rows = [];
    payload.divisions.forEach(function (dv) {
      dv.matches.slice().sort(function (a, b) { return a.no - b.no; }).forEach(function (m) {
        var row = [dv.key, m.no, '', '', '', '', '', '', '', '', '', ''];
        var o = old[dv.key + '|' + m.no];
        if (o) {
          row[RC.WIN] = o.w;
          for (var k = 0; k < 3; k++) { row[RC.U + k] = o.u[k] || ''; row[RC.L + k] = o.l[k] || ''; }
          row[RC.TIME] = o.t || '';
        }
        rows.push(row);
      });
    });
    fillNames_(payload, rows);
    var rs = ss.getSheetByName(RESULT_SHEET) || ss.insertSheet(RESULT_SHEET, 0);
    rs.clear();
    rs.getRange(1, 1, 1, RHEADER.length).setValues([RHEADER]).setFontWeight('bold');
    if (rows.length) {
      rs.getRange(2, 1, rows.length, RHEADER.length).setValues(rows);
      rs.getRange(2, 3, rows.length, 1).setBackground('#f4cccc');
      rs.getRange(2, 5, rows.length, 1).setBackground('#f3f3f3');
      rs.getRange(2, 6, rows.length, 3).setBackground('#f4cccc');
    }
    rs.setFrozenRows(1);

    var version = String(new Date().getTime());
    props.setProperty('BRACKET_VERSION', version);
    SpreadsheetApp.flush();
    var kept = 0;
    rows.forEach(function (r) { if (r[RC.TIME]) kept++; });
    return { version: version, divisions: payload.divisions.length, matches: rows.length, kept: kept };
  } finally {
    lock.releaseLock();
  }
}

// ---------------------------------------------------------------- 内部処理

function canEdit_(pin) {
  var p = PropertiesService.getScriptProperties().getProperty('INPUT_PIN');
  return !p || String(pin || '') === p;
}

function now_() {
  return Utilities.formatDate(new Date(), Session.getScriptTimeZone(), 'yyyy/MM/dd HH:mm:ss');
}

function readBracket_(ss) {
  var bs = ss.getSheetByName(BRACKET_SHEET);
  if (!bs || bs.getLastRow() < 1) return null;
  var vals = bs.getRange(1, 1, bs.getLastRow(), 1).getValues();
  return JSON.parse(vals.map(function (r) { return String(r[0]); }).join(''));
}

function readResults_(ss) {
  var sheet = ss.getSheetByName(RESULT_SHEET);
  if (!sheet || sheet.getLastRow() < 2) return {};
  return rowsToResults_(sheet.getRange(2, 1, sheet.getLastRow() - 1, RHEADER.length).getValues());
}

/** 試合結果シートの行 → { '部門|試合番号': { w, u, l, t } }（未入力の試合は含めない） */
function rowsToResults_(values) {
  var out = {};
  values.forEach(function (row) {
    var d = normalizeResult_({
      w: row[RC.WIN],
      u: [row[RC.U], row[RC.U + 1], row[RC.U + 2]],
      l: [row[RC.L], row[RC.L + 1], row[RC.L + 2]]
    });
    if (!d.w && !d.u.length && !d.l.length) return;
    var t = row[RC.TIME];
    if (t instanceof Date) t = Utilities.formatDate(t, Session.getScriptTimeZone(), 'yyyy/MM/dd HH:mm:ss');
    d.t = String(t || '');
    out[row[RC.DIV] + '|' + Number(row[RC.NO])] = d;
  });
  return out;
}

/** 勝者と決まり手を正しい形に揃える（不正な値は捨てる）。 */
function normalizeResult_(data) {
  data = data || {};
  var w = String(data.w == null ? '' : data.w).trim();
  if (w === '上') w = '赤';
  if (w === '下') w = '白';
  if (WINS.indexOf(w) < 0) w = '';
  function marks(list) {
    var out = [];
    (list || []).forEach(function (v) {
      var s = String(v == null ? '' : v).trim();
      var circled = s.charAt(0) === '〇';
      var body = circled ? s.substring(1) : s;
      if (MARKS.indexOf(body) >= 0 && out.length < 3) out.push((circled ? '〇' : '') + body);
    });
    return out;
  }
  return { w: w, u: marks(data.u), l: marks(data.l) };
}

/** 各試合の「赤(上)の選手」「白(下)の選手」を、ここまでの勝敗から求めて書き込む。 */
function fillNames_(bracket, values) {
  if (!bracket) return;
  var divs = {};
  bracket.divisions.forEach(function (dv) {
    var players = {}, matches = {};
    dv.players.forEach(function (p) { players[p.row] = p; });
    dv.matches.forEach(function (m) { matches[m.no] = m; });
    divs[dv.key] = { players: players, matches: matches };
  });
  var winners = {};
  values.forEach(function (row) {
    var w = String(row[RC.WIN]);
    if (w === '赤' || w === '白') winners[row[RC.DIV] + '|' + Number(row[RC.NO])] = w;
  });
  function sideName(div, d, src) {
    if (!src) return '';
    if (src.p != null) return d.players[src.p] ? d.players[src.p].name : '';
    var w = winners[div + '|' + src.m];
    if (!w) return '（第' + src.m + '試合の勝者）';
    var pm = d.matches[src.m];
    return sideName(div, d, w === '赤' ? pm.upper : pm.lower);
  }
  values.forEach(function (row) {
    var div = String(row[RC.DIV]);
    var d = divs[div];
    var m = d && d.matches[Number(row[RC.NO])];
    if (!m) return;
    row[RC.UPPER] = sideName(div, d, m.upper);
    row[RC.LOWER] = sideName(div, d, m.lower);
  });
}

function validatePayload_(payload) {
  if (!payload || !payload.divisions || !payload.divisions.length) throw new Error('部門が1つもありません。');
  var keys = {};
  payload.divisions.forEach(function (dv) {
    if (!dv.key) throw new Error('部門名が空です。');
    if (keys[dv.key]) throw new Error('部門名が重複しています: ' + dv.key);
    keys[dv.key] = true;
    if (!dv.players || !dv.matches) throw new Error(dv.key + ' のデータが不正です。');
  });
}
