"""Static single-page UI of the WebChat medium (served by ``GET /``).

One channel in a dark, Slack-like layout: channel header and tabs, the message list
with day dividers, and a thread pane on the right (full screen on narrow screens).
Images are attached with the + button, drag and drop or paste, and sent through
``POST /files``. The page is ASCII only; non-ASCII glyphs are ``\\u`` escapes in JS.
"""

from __future__ import annotations

__all__: list[str] = ["INDEX_HTML"]

INDEX_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="color-scheme" content="dark">
<link rel="manifest" href="/manifest.webmanifest">
<meta name="theme-color" content="#1a1d21">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<link rel="apple-touch-icon" href="/pwa/icon-192.png">
<title>general</title>
<style>
  :root {
    --bg: #1a1d21; --bg-hover: #222529; --bg-raised: #222529; --bg-chip: #2c2d31;
    --border: #35373b; --border-strong: #565856;
    --text: #d1d2d3; --text-strong: #f8f8f8; --muted: #9a9b9e;
    --link: #1d9bd1; --mention-bg: rgba(29, 155, 209, 0.12); --selected: rgba(242, 199, 68, 0.08);
    --send: #007a5a;
    --meter-track: #35373b; --meter-fill: #2bac76; --meter-fill-warn: #e8912d; --meter-marker: #f8f8f8;
  }
  @media (prefers-color-scheme: light) {
    :root {
      --meter-track: #d8d8da; --meter-fill: #007a5a; --meter-fill-warn: #c7743c; --meter-marker: #1a1d21;
    }
  }
  * { box-sizing: border-box; }
  html, body { height: 100%; }
  body {
    margin: 0; background: var(--bg); color: var(--text);
    font-family: Lato, "Slack-Lato", "Hiragino Sans", "Hiragino Kaku Gothic ProN", "Yu Gothic UI", "Meiryo UI", "Segoe UI", "Noto Sans JP", sans-serif;
    font-size: 15px; line-height: 1.46668; -webkit-font-smoothing: antialiased;
  }
  button { font: inherit; color: inherit; background: none; border: none; cursor: pointer; padding: 0; }
  svg { width: 18px; height: 18px; fill: none; stroke: currentColor; stroke-width: 1.8; stroke-linecap: round; stroke-linejoin: round; display: block; }
  #app { display: flex; height: 100vh; height: 100dvh; box-sizing: border-box; padding: env(safe-area-inset-top) env(safe-area-inset-right) 0 env(safe-area-inset-left); }
  #channel-list { width: 220px; flex-shrink: 0; border-right: 1px solid var(--border); background: var(--bg-raised); display: none; flex-direction: column; padding: 8px 0; overflow-y: auto; }
  #channel-list.show { display: flex; }
  .channel-list-title { padding: 8px 16px 4px; font-size: 13px; font-weight: 700; color: var(--muted); flex-shrink: 0; }
  #channel-list a { display: flex; align-items: center; gap: 6px; padding: 6px 16px; font-size: 15px; font-weight: 400; color: var(--muted); text-decoration: none; }
  #channel-list a:hover { background: var(--bg-hover); color: var(--text-strong); }
  #channel-list a.active { color: var(--text-strong); background: var(--bg-hover); }
  #channel-list a.has-unread { font-weight: 900; color: var(--text-strong); }
  #channel-back { display: none; position: relative; }
  #channel-back.has-unread::after { content: ""; position: absolute; top: 2px; right: 2px; width: 8px; height: 8px; border-radius: 50%; background: var(--link); }
  #main { flex: 1; display: flex; flex-direction: column; min-width: 0; position: relative; }
  #header { display: flex; align-items: center; gap: 8px; min-height: 49px; padding: 4px 12px 4px 16px; flex-shrink: 0; min-width: 0; }
  #header .star { color: var(--muted); }
  #channel-title { font-size: 18px; font-weight: 900; color: var(--text-strong); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  #channel-title .hash { font-weight: 400; margin-right: 2px; }
  #header-meters { display: flex; flex-wrap: wrap; column-gap: 16px; min-width: 0; overflow: hidden; flex: 1; max-width: 560px; font-size: 11px; line-height: 1.3; color: var(--muted); }
  #header-meters[hidden] { display: none !important; }
  .hm-title { flex-basis: 100%; font-size: 10px; margin-bottom: 2px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .hm-group { flex: 1 1 0; min-width: 0; }
  .hm-group-name { font-weight: 700; color: var(--text-strong); }
  .hm-meter { display: grid; grid-template-columns: auto minmax(24px, 1fr) auto; align-items: center; column-gap: 6px; }
  .hm-meter-head { display: contents; }
  .hm-meter .meter-bar { order: 1; margin-top: 0; }
  .hm-used { order: 2; }
  .hm-meter .meter-footer { order: 3; grid-column: 1 / -1; }
  .meter-name { min-width: 0; max-width: 6em; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .hm-used { font-weight: 700; color: var(--text-strong); min-width: 2.5em; text-align: right; }
  .meter-bar { height: 6px; position: relative; background: var(--meter-track); border-radius: 3px; margin-top: 2px; }
  .meter-bar-fill { height: 100%; border-radius: 3px; background: var(--meter-fill); max-width: 100%; }
  .meter-warn .meter-bar-fill { background: var(--meter-fill-warn); }
  .meter-bar-prog { position: absolute; top: 0; bottom: 0; width: 2px; margin-left: -1px; background: var(--meter-marker); pointer-events: none; }
  .meter-footer { font-size: 10px; margin-top: 1px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .spacer { flex: 1; }
  #header-badges { display: inline-flex; align-items: center; gap: 10px; flex-shrink: 0; font-size: 12px; font-weight: 700; color: var(--text-strong); white-space: nowrap; font-variant-numeric: tabular-nums; }
  #header-badges[hidden] { display: none !important; }
  #push-btn[hidden] { display: none !important; }
  #activity-count[hidden] { display: none !important; }
  .activity-row { padding: 12px 16px; cursor: pointer; border-bottom: 1px solid var(--border); }
  .activity-row:hover { background: var(--bg-hover); }
  .activity-row.unread { font-weight: 700; }
  .activity-channel { font-size: 12px; color: var(--muted); margin-bottom: 2px; }
  .activity-name { font-size: 15px; font-weight: 900; color: var(--text-strong); }
  .activity-text { font-size: 14px; color: var(--text); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; margin-top: 2px; }
  .activity-time { font-size: 12px; color: var(--muted); margin-top: 4px; }
  #push-ios-hint { font-size: 12px; color: var(--muted); max-width: 180px; }
  .hicon { display: inline-flex; align-items: center; gap: 4px; height: 28px; padding: 0 6px; border-radius: 6px; color: var(--text); }
  .hicon:hover { background: var(--bg-hover); }
  .hicon svg { width: 18px; height: 18px; }
  .hicon .count { font-size: 13px; }
  #channel-tabs { display: flex; gap: 2px; padding: 0 12px; border-bottom: 1px solid var(--border); flex-shrink: 0; }
  .tab { display: inline-flex; align-items: center; gap: 6px; padding: 8px 10px; font-size: 13px; font-weight: 700; color: var(--muted); text-decoration: none; border-bottom: 2px solid transparent; margin-bottom: -1px; }
  .tab svg { width: 15px; height: 15px; }
  .tab:hover { color: var(--text-strong); }
  .tab.active { color: var(--text-strong); border-bottom-color: var(--text-strong); }
  .scroll { flex: 1; overflow-y: auto; overflow-x: hidden; }
  #log { padding: 8px 0 12px; }
  .channel-intro { padding: 40px 20px 12px; }
  .channel-intro .title { font-size: 22px; font-weight: 900; color: var(--text-strong); }
  .channel-intro .sub { color: var(--muted); margin-top: 4px; }
  .history-loading { text-align: center; font-size: 13px; color: var(--muted); padding: 12px 0; }
  .day-section { position: relative; }
  .day-divider { position: sticky; top: 0; z-index: 2; display: flex; justify-content: center; margin: 16px 0 4px; }
  .day-divider::before { content: ""; position: absolute; left: 0; right: 0; top: 50%; border-top: 1px solid var(--border); z-index: -1; }
  .day-pill { background: var(--bg); border: 1px solid var(--border); border-radius: 24px; padding: 2px 16px; font-size: 13px; font-weight: 700; color: var(--text-strong); }
  .msg { display: flex; gap: 8px; padding: 8px 20px; position: relative; }
  .msg.cont { padding-top: 2px; padding-bottom: 2px; }
  .msg:hover { background: var(--bg-hover); }
  .msg.selected { background: var(--selected); }
  .gutter { width: 36px; flex-shrink: 0; }
  .gutter-time { display: none; font-size: 11px; color: var(--muted); text-align: right; padding-top: 4px; }
  .msg.cont:hover .gutter-time { display: block; }
  .content { flex: 1; min-width: 0; }
  .avatar { width: 36px; height: 36px; border-radius: 6px; object-fit: cover; display: block; }
  .avatar.initial { display: flex; align-items: center; justify-content: center; color: #fff; font-size: 15px; font-weight: 900; }
  .avatar.tiny { width: 24px; height: 24px; border-radius: 4px; font-size: 11px; }
  .meta { display: flex; align-items: baseline; gap: 8px; line-height: 1.3; }
  .meta .name { font-weight: 900; color: var(--text-strong); }
  .meta .time { font-size: 12px; color: var(--muted); }
  .state { font-size: 12px; }
  .body { white-space: pre-wrap; word-wrap: break-word; overflow-wrap: anywhere; }
  .body a { color: var(--link); text-decoration: none; }
  .body a:hover { text-decoration: underline; }
  .body code { font-family: Monaco, Menlo, Consolas, monospace; font-size: 12px; color: #e8912d; background: var(--bg-chip); border: 1px solid var(--border); border-radius: 3px; padding: 1px 3px; }
  .body pre { font-family: Monaco, Menlo, Consolas, monospace; font-size: 12px; background: var(--bg-raised); border: 1px solid var(--border); border-radius: 4px; padding: 8px; margin: 4px 0; white-space: pre-wrap; }
  .body blockquote { margin: 2px 0; padding-left: 12px; border-left: 4px solid var(--border-strong); }
  .mention { color: var(--link); background: var(--mention-bg); border-radius: 3px; padding: 0 2px; }
  .files { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 4px; }
  .file-name { font-size: 13px; color: var(--muted); margin-bottom: 4px; }
  .file img { display: block; max-width: min(360px, 100%); max-height: 360px; border-radius: 8px; border: 1px solid var(--border); cursor: zoom-in; background: var(--bg-raised); }
  .reactions { display: flex; flex-wrap: wrap; gap: 4px; margin-top: 4px; }
  .chip { display: inline-flex; align-items: center; gap: 4px; height: 24px; padding: 0 8px; border-radius: 12px; background: var(--bg-chip); border: 1px solid transparent; font-size: 12px; font-weight: 700; color: var(--text); }
  .chip.mine { background: rgba(29, 155, 209, 0.15); border-color: var(--link); color: var(--link); }
  .chip .emoji { font-size: 15px; }
  .thread-summary { display: inline-flex; align-items: center; gap: 8px; margin-top: 4px; padding: 4px 8px 4px 4px; border-radius: 6px; border: 1px solid transparent; cursor: pointer; font-size: 13px; max-width: 100%; }
  .thread-summary:hover { background: var(--bg); border-color: var(--border); }
  .thread-summary .avatars { display: flex; gap: 4px; }
  .thread-summary .count { color: var(--link); font-weight: 700; white-space: nowrap; }
  .thread-summary .last { color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .actions { display: none; position: absolute; top: -14px; right: 20px; background: var(--bg); border: 1px solid var(--border); border-radius: 6px; padding: 2px; z-index: 3; box-shadow: 0 1px 3px rgba(0, 0, 0, 0.3); }
  .msg:hover .actions { display: flex; }
  .msg.actions-open .actions { display: flex; }
  .actions button { width: 32px; height: 32px; border-radius: 4px; display: inline-flex; align-items: center; justify-content: center; color: var(--muted); }
  .actions button:hover { background: var(--bg-hover); color: var(--text-strong); }
  .save.on, .save.on:hover { color: #e01e5a; }
  .save.on svg { fill: currentColor; }
  .divider { display: flex; align-items: center; gap: 12px; margin: 4px 20px; font-size: 13px; color: var(--muted); }
  .divider::after { content: ""; flex: 1; border-top: 1px solid var(--border); }
  .composer { padding: 0 20px max(20px, env(safe-area-inset-bottom)); flex-shrink: 0; }
  .composer-box { border: 1px solid var(--border-strong); border-radius: 8px; background: var(--bg-raised); position: relative; }
  .composer-box:focus-within { border-color: #8e8e8e; }
  .composer-box.dragging { border-color: var(--link); box-shadow: 0 0 0 1px var(--link); }
  .fmt-bar { display: flex; align-items: center; gap: 2px; padding: 4px 6px 0; color: var(--muted); }
  .composer-box.no-fmt .fmt-bar { display: none; }
  .fmt-bar button { width: 28px; height: 28px; border-radius: 4px; display: inline-flex; align-items: center; justify-content: center; font-weight: 700; }
  .fmt-bar button:hover { background: var(--bg-chip); color: var(--text-strong); }
  .fmt-bar .sep { width: 1px; height: 20px; background: var(--border); margin: 0 4px; }
  .composer textarea { display: block; width: 100%; min-height: 40px; max-height: 40vh; resize: none; border: none; outline: none; background: transparent; color: var(--text); font: inherit; padding: 8px 12px; }
  .composer textarea::placeholder { color: var(--muted); }
  .attachments { display: none; flex-wrap: wrap; gap: 8px; padding: 8px 12px 0; }
  .attachments.show { display: flex; }
  .attach { position: relative; width: 64px; height: 64px; border-radius: 8px; overflow: hidden; border: 1px solid var(--border); }
  .attach img { width: 100%; height: 100%; object-fit: cover; display: block; }
  .attach.uploading img { opacity: 0.4; }
  .attach.failed { border-color: #e01e5a; }
  .attach.failed img { opacity: 0.3; }
  .attach .remove { position: absolute; top: 2px; right: 2px; width: 20px; height: 20px; border-radius: 50%; background: rgba(0, 0, 0, 0.7); color: #fff; display: flex; align-items: center; justify-content: center; }
  .attach .remove svg { width: 12px; height: 12px; stroke-width: 2.5; }
  .composer-actions { display: flex; align-items: center; gap: 2px; padding: 4px 6px 6px; color: var(--muted); }
  .composer-actions > button { width: 28px; height: 28px; border-radius: 50%; display: inline-flex; align-items: center; justify-content: center; }
  .composer-actions > button:hover { background: var(--bg-chip); color: var(--text-strong); }
  .composer-actions .attach-btn { background: var(--bg-chip); }
  .composer-actions .aa { font-size: 14px; font-weight: 700; text-decoration: underline; border-radius: 4px; }
  .send { width: 32px; height: 28px; border-radius: 4px; display: inline-flex; align-items: center; justify-content: center; color: var(--muted); }
  .send:not(:disabled) { background: var(--send); color: #fff; }
  .send:disabled { cursor: default; }
  .notice { font-size: 12px; color: #e01e5a; padding: 0 12px 4px; min-height: 0; }
  .emoji-pop { display: none; position: absolute; bottom: 100%; left: 0; margin-bottom: 4px; background: var(--bg-raised); border: 1px solid var(--border); border-radius: 8px; padding: 6px; z-index: 5; flex-wrap: wrap; width: 260px; box-shadow: 0 4px 12px rgba(0, 0, 0, 0.4); }
  .emoji-pop.open { display: flex; }
  .emoji-pop button { width: 32px; height: 32px; border-radius: 4px; font-size: 20px; }
  .emoji-pop button:hover { background: var(--bg-chip); }
  #panel { width: 440px; max-width: 45%; display: none; flex-direction: column; min-width: 0; border-left: 1px solid var(--border); background: var(--bg); }
  #panel.open { display: flex; }
  #panel-header { display: flex; align-items: center; gap: 8px; height: 49px; padding: 0 12px 0 16px; border-bottom: 1px solid var(--border); flex-shrink: 0; }
  #panel-title { font-size: 18px; font-weight: 900; color: var(--text-strong); }
  #panel-sub { font-size: 13px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  #panel-back { display: none; }
  #panel-body { padding: 8px 0 12px; }
  #panel-form.hidden { display: none; }
  #lightbox { display: none; position: fixed; inset: 0; z-index: 20; background: rgba(0, 0, 0, 0.85); align-items: center; justify-content: center; flex-direction: column; gap: 8px; cursor: zoom-out; }
  #lightbox.open { display: flex; }
  #lightbox img { max-width: 92vw; max-height: 86vh; border-radius: 4px; }
  #lightbox .caption { color: var(--text); font-size: 13px; }
  @media (max-width: 760px) {
    #app.has-channels:not(.show-channels) #channel-list { display: none !important; }
    #app.show-channels #channel-list { width: 100%; max-width: none; flex-shrink: 1; border-right: none; padding: env(safe-area-inset-top) env(safe-area-inset-right) env(safe-area-inset-bottom) env(safe-area-inset-left); }
    #app.show-channels #channel-list a { font-size: 17px; min-height: 44px; padding: 8px 16px; }
    #app.show-channels #main { display: none; }
    #app.has-channels #channel-back { display: inline-flex; }
    #panel { position: fixed; inset: 0; width: 100%; max-width: none; z-index: 10; border-left: none; box-sizing: border-box; padding: env(safe-area-inset-top) env(safe-area-inset-right) env(safe-area-inset-bottom) env(safe-area-inset-left); }
    #panel-back { display: inline-flex; }
    #panel-close { display: none; }
    .hide-narrow { display: none; }
    #push-label { display: none; }
    #push-ios-hint { max-width: 120px; font-size: 11px; line-height: 1.2; }
    .msg { padding-left: 12px; padding-right: 12px; }
    .composer { padding: 0 8px max(8px, env(safe-area-inset-bottom)); }
    .composer textarea { font-size: 16px; }
    .actions { right: 12px; }
  }
  @media (max-width: 479px) {
    #header { flex-wrap: wrap; }
    #header-meters { order: 1; flex-basis: 100%; max-width: none; padding-bottom: 2px; }
    .hm-title, .meter-name, .meter-footer { display: none; }
    .hm-meter { grid-template-columns: minmax(24px, 1fr) auto; }
  }
</style>
</head>
<body>
<div id="app">
  <nav id="channel-list" hidden aria-label="Channels"></nav>
  <div id="main">
    <div id="header">
      <button type="button" class="hicon" id="channel-back" title="Channels"><svg viewBox="0 0 24 24"><path d="M15 5l-7 7 7 7"/></svg></button>
      <span class="star"><svg viewBox="0 0 24 24"><polygon points="12 3 14.8 8.9 21 9.6 16.4 13.9 17.7 20 12 16.9 6.3 20 7.6 13.9 3 9.6 9.2 8.9"/></svg></span>
      <span id="channel-title"><span class="hash">#</span><span id="channel-name">general</span></span>
      <div id="header-meters" hidden></div>
      <span class="spacer"></span>
      <span id="header-badges" hidden></span>
      <span class="hicon hide-narrow" title="Members"><svg viewBox="0 0 24 24"><circle cx="9" cy="8" r="3.5"/><path d="M2.5 20c0-3.6 2.9-6 6.5-6s6.5 2.4 6.5 6"/><path d="M16 4.5a3.5 3.5 0 0 1 0 7M18 14.3c2 .7 3.5 2.7 3.5 5.7"/></svg><span class="count" id="member-count">1</span></span>
      <span class="hicon hide-narrow" title="Huddle"><svg viewBox="0 0 24 24"><path d="M4 15v-3a8 8 0 0 1 16 0v3"/><rect x="3" y="14" width="4" height="6" rx="1.5"/><rect x="17" y="14" width="4" height="6" rx="1.5"/></svg></span>
      <button type="button" class="hicon" id="activity-btn" title="Activity"><svg viewBox="0 0 24 24"><path d="M13 2L4 14h7l-1 8 10-14h-7z"/></svg><span class="count" id="activity-count" hidden></span></button>
      <button type="button" class="hicon" id="push-btn" title="Notifications" hidden><svg viewBox="0 0 24 24"><path d="M6 16v-5a6 6 0 0 1 12 0v5l1.5 2h-15z"/><path d="M10 20.5a2 2 0 0 0 4 0"/></svg><span class="count" id="push-label"></span></button>
      <span id="push-ios-hint" style="display:none;"></span>
      <span class="hicon" title="Search"><svg viewBox="0 0 24 24"><circle cx="11" cy="11" r="6.5"/><path d="M16 16l5 5"/></svg></span>
      <span class="hicon" title="More"><svg viewBox="0 0 24 24"><circle cx="12" cy="5" r="1" fill="currentColor"/><circle cx="12" cy="12" r="1" fill="currentColor"/><circle cx="12" cy="19" r="1" fill="currentColor"/></svg></span>
    </div>
    <div id="channel-tabs">
      <a href="#" class="tab active" id="messages-tab"><svg viewBox="0 0 24 24"><path d="M4 5h16v11H9l-5 4z"/></svg>Messages</a>
      <a href="#" class="tab" id="saved-link"><svg viewBox="0 0 24 24"><path d="M7 4h10v16l-5-4-5 4z"/></svg>Saved</a>
    </div>
    <div id="log" class="scroll"></div>
    <form id="form" class="composer">
      <div class="composer-box">
        <div class="fmt-bar">
          <button type="button" data-fmt="bold" title="Bold">B</button>
          <button type="button" data-fmt="italic" title="Italic"><i>I</i></button>
          <button type="button" data-fmt="strike" title="Strikethrough"><s>S</s></button>
          <span class="sep"></span>
          <button type="button" data-fmt="link" title="Link"><svg viewBox="0 0 24 24"><path d="M10 14a4 4 0 0 0 5.7 0l3-3a4 4 0 0 0-5.7-5.7l-1 1"/><path d="M14 10a4 4 0 0 0-5.7 0l-3 3a4 4 0 0 0 5.7 5.7l1-1"/></svg></button>
          <button type="button" data-fmt="ol" title="Ordered list"><svg viewBox="0 0 24 24"><path d="M10 6h10M10 12h10M10 18h10M4 5h1v4M4 18h2l-2 2h2"/></svg></button>
          <button type="button" data-fmt="ul" title="Bulleted list"><svg viewBox="0 0 24 24"><path d="M10 6h10M10 12h10M10 18h10"/><circle cx="5" cy="6" r="1" fill="currentColor"/><circle cx="5" cy="12" r="1" fill="currentColor"/><circle cx="5" cy="18" r="1" fill="currentColor"/></svg></button>
          <span class="sep"></span>
          <button type="button" data-fmt="code" title="Code"><svg viewBox="0 0 24 24"><path d="M9 7l-5 5 5 5M15 7l5 5-5 5"/></svg></button>
          <button type="button" data-fmt="codeblock" title="Code block"><svg viewBox="0 0 24 24"><rect x="3" y="4" width="18" height="16" rx="2"/><path d="M10 10l-2 2 2 2M14 10l2 2-2 2"/></svg></button>
        </div>
        <div class="attachments" id="attachments"></div>
        <textarea id="text" rows="1" placeholder="Message #general"></textarea>
        <div class="notice" id="notice"></div>
        <div class="composer-actions">
          <button type="button" class="attach-btn" id="attach-btn" title="Attach image"><svg viewBox="0 0 24 24"><path d="M12 5v14M5 12h14"/></svg></button>
          <button type="button" class="aa" title="Formatting">Aa</button>
          <button type="button" class="emoji-btn" title="Emoji"><svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M8.5 14.5a4.5 4.5 0 0 0 7 0"/><circle cx="9" cy="10" r=".6" fill="currentColor"/><circle cx="15" cy="10" r=".6" fill="currentColor"/></svg></button>
          <button type="button" class="at-btn" title="Mention"><svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="3.5"/><path d="M15.5 12v1.5a2.5 2.5 0 0 0 5 0V12a8.5 8.5 0 1 0-3.4 6.8"/></svg></button>
          <span class="spacer"></span>
          <button type="submit" class="send" title="Send" disabled><svg viewBox="0 0 24 24"><path d="M4 20l16-8L4 4l2 8z"/><path d="M6 12h7"/></svg></button>
        </div>
        <div class="emoji-pop"></div>
      </div>
      <input type="file" id="file-input" accept="image/png,image/jpeg,image/gif,image/webp" multiple hidden>
    </form>
  </div>
  <div id="panel">
    <div id="panel-header">
      <button type="button" class="hicon" id="panel-back" title="Back"><svg viewBox="0 0 24 24"><path d="M15 5l-7 7 7 7"/></svg></button>
      <span id="panel-title">Thread</span>
      <span id="panel-sub"></span>
      <span class="spacer"></span>
      <button type="button" class="hicon" id="panel-close" title="Close"><svg viewBox="0 0 24 24"><path d="M6 6l12 12M18 6L6 18"/></svg></button>
    </div>
    <div id="panel-body" class="scroll"></div>
    <form id="panel-form" class="composer hidden">
      <div class="composer-box no-fmt">
        <div class="fmt-bar">
          <button type="button" data-fmt="bold" title="Bold">B</button>
          <button type="button" data-fmt="italic" title="Italic"><i>I</i></button>
          <button type="button" data-fmt="strike" title="Strikethrough"><s>S</s></button>
          <span class="sep"></span>
          <button type="button" data-fmt="link" title="Link"><svg viewBox="0 0 24 24"><path d="M10 14a4 4 0 0 0 5.7 0l3-3a4 4 0 0 0-5.7-5.7l-1 1"/><path d="M14 10a4 4 0 0 0-5.7 0l-3 3a4 4 0 0 0 5.7 5.7l1-1"/></svg></button>
          <button type="button" data-fmt="ul" title="Bulleted list"><svg viewBox="0 0 24 24"><path d="M10 6h10M10 12h10M10 18h10"/><circle cx="5" cy="6" r="1" fill="currentColor"/><circle cx="5" cy="12" r="1" fill="currentColor"/><circle cx="5" cy="18" r="1" fill="currentColor"/></svg></button>
          <button type="button" data-fmt="code" title="Code"><svg viewBox="0 0 24 24"><path d="M9 7l-5 5 5 5M15 7l5 5-5 5"/></svg></button>
        </div>
        <div class="attachments" id="panel-attachments"></div>
        <textarea id="panel-text" rows="1" placeholder="Reply..."></textarea>
        <div class="notice" id="panel-notice"></div>
        <div class="composer-actions">
          <button type="button" class="attach-btn" id="panel-attach-btn" title="Attach image"><svg viewBox="0 0 24 24"><path d="M12 5v14M5 12h14"/></svg></button>
          <button type="button" class="aa" title="Formatting">Aa</button>
          <button type="button" class="emoji-btn" title="Emoji"><svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M8.5 14.5a4.5 4.5 0 0 0 7 0"/><circle cx="9" cy="10" r=".6" fill="currentColor"/><circle cx="15" cy="10" r=".6" fill="currentColor"/></svg></button>
          <button type="button" class="at-btn" title="Mention"><svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="3.5"/><path d="M15.5 12v1.5a2.5 2.5 0 0 0 5 0V12a8.5 8.5 0 1 0-3.4 6.8"/></svg></button>
          <span class="spacer"></span>
          <button type="submit" class="send" title="Send" disabled><svg viewBox="0 0 24 24"><path d="M4 20l16-8L4 4l2 8z"/><path d="M6 12h7"/></svg></button>
        </div>
        <div class="emoji-pop"></div>
      </div>
      <input type="file" id="panel-file-input" accept="image/png,image/jpeg,image/gif,image/webp" multiple hidden>
    </form>
  </div>
</div>
<div id="lightbox"><img alt=""><div class="caption"></div></div>
<script>
(function () {
  "use strict";
  var log = document.getElementById("log");
  var panel = document.getElementById("panel");
  var panelBody = document.getElementById("panel-body");
  var panelTitle = document.getElementById("panel-title");
  var panelSub = document.getElementById("panel-sub");
  var panelForm = document.getElementById("panel-form");
  var savedLink = document.getElementById("saved-link");
  var messagesTab = document.getElementById("messages-tab");
  var lightbox = document.getElementById("lightbox");
  var threadTs = null;
  var panelMode = null;
  var config = { avatars: {}, display_names: {}, channels: [], default_channel: "general", max_upload_bytes: 20971520, push_enabled: false, header_meters_url: null };
  var appEl = document.getElementById("app");
  var channelListEl = document.getElementById("channel-list");
  var channelBackEl = document.getElementById("channel-back");
  var CHANNEL_POLL_MS = 15000;
  var channelPollTimer = null;
  var ACTIVITY_SEEN_KEY = "webchat.activity.seen";
  var activityPollTimer = null;
  var headerMetersEl = document.getElementById("header-meters");
  var headerBadgesEl = document.getElementById("header-badges");
  var headerMetersUrl = null;
  var headerMetersPayload = null;
  var headerMetersFetchTimer = null;
  var headerMetersTickTimer = null;
  var headerMetersWarned = false;
  var HEADER_METERS_FETCH_MS = 300000;
  var HEADER_METERS_TICK_MS = 60000;
  var METER_LABEL_USAGE = String.fromCharCode(0x5229, 0x7528, 0x91cf);
  var METER_LABEL_FETCHED = String.fromCharCode(0x53d6, 0x5f97);
  var METER_LABEL_PROGRESS = String.fromCharCode(0x7d1a, 0x9032);
  var METER_LABEL_REMAIN = String.fromCharCode(0x3042, 0x3068);
  var METER_LABEL_RESET = String.fromCharCode(0x30ea, 0x30bb, 0x30c3, 0x30c8, 0x6e08, 0x307f);
  var METER_LEGEND = " | = " + String.fromCharCode(0x671f, 0x9593, 0x306e, 0x9032, 0x6357);
  var METER_WD = [
    String.fromCharCode(0x65e5), String.fromCharCode(0x6708), String.fromCharCode(0x706b),
    String.fromCharCode(0x6c34), String.fromCharCode(0x6728), String.fromCharCode(0x91d1),
    String.fromCharCode(0x571f)
  ];
  var PUSH_ENABLE = String.fromCharCode(0x901a, 0x77e5, 0x3092, 0x53d7, 0x3051, 0x53d6, 0x308b);
  var PUSH_DISABLE = String.fromCharCode(0x901a, 0x77e5, 0x3092, 0x6b62, 0x3081, 0x308b);
  var PUSH_IOS_HINT = String.fromCharCode(
    0x30db, 0x30fc, 0x30e0, 0x753b, 0x9762, 0x306b, 0x8ffd, 0x52a0, 0x3059, 0x308b, 0x3068,
    0x901a, 0x77e5, 0x3092, 0x53d7, 0x3051, 0x53d6, 0x308c, 0x307e, 0x3059
  );
  var PUSH_DENIED = String.fromCharCode(0x901a, 0x77e5, 0x304c, 0x62d2, 0x5426, 0x3055, 0x308c, 0x307e, 0x3057, 0x305f);
  var PUSH_FAIL = String.fromCharCode(0x901a, 0x77e5, 0x306e, 0x66f4, 0x65b0, 0x306b, 0x5931, 0x6557, 0x3057, 0x305f);
  var restoring = false;
  var rowsById = {};
  var stick = { "log": true, "panel-body": true };
  var touch = window.matchMedia && window.matchMedia("(hover: none)").matches;
  var GROUP_MS = 5 * 60 * 1000;
  var PAGE = 100;
  var logOrder = [];
  var rebuilding = false;
  var backlog = { loading: false, more: true };
  var IMAGE_TYPES = /^image\/(png|jpeg|gif|webp)$/;
  var AVATAR_COLORS = ["#7c5cfc", "#2bac76", "#e8912d", "#1d9bd1", "#e01e5a", "#9b59b6", "#4a9b8e", "#c7743c"];
  var EMOJI = {
    thumbsup: "\uD83D\uDC4D", "+1": "\uD83D\uDC4D", thumbsdown: "\uD83D\uDC4E", "-1": "\uD83D\uDC4E",
    bulb: "\uD83D\uDCA1", eyes: "\uD83D\uDC40", thinking_face: "\uD83E\uDD14", white_check_mark: "\u2705",
    heavy_check_mark: "\u2714\uFE0F", x: "\u274C", hourglass: "\u231B", hourglass_flowing_sand: "\u23F3",
    pray: "\uD83D\uDE4F", clap: "\uD83D\uDC4F", tada: "\uD83C\uDF89", raised_hands: "\uD83D\uDE4C",
    ok_hand: "\uD83D\uDC4C", muscle: "\uD83D\uDCAA", fire: "\uD83D\uDD25", sparkles: "\u2728", star: "\u2B50",
    heart: "\u2764\uFE0F", smile: "\uD83D\uDE04", smiley: "\uD83D\uDE03", grin: "\uD83D\uDE01", joy: "\uD83D\uDE02",
    sweat_smile: "\uD83D\uDE05", wink: "\uD83D\uDE09", blush: "\uD83D\uDE0A", relieved: "\uD83D\uDE0C",
    sob: "\uD83D\uDE2D", cry: "\uD83D\uDE22", scream: "\uD83D\uDE31", rocket: "\uD83D\uDE80", memo: "\uD83D\uDCDD",
    pencil2: "\u270F\uFE0F", books: "\uD83D\uDCDA", book: "\uD83D\uDCD6", mag: "\uD83D\uDD0D", warning: "\u26A0\uFE0F",
    question: "\u2753", exclamation: "\u2757", bow: "\uD83D\uDE47", wave: "\uD83D\uDC4B", point_up: "\u261D\uFE0F",
    100: "\uD83D\uDCAF", calendar: "\uD83D\uDCC5", spiral_calendar_pad: "\uD83D\uDDD3\uFE0F", clipboard: "\uD83D\uDCCB",
    pushpin: "\uD83D\uDCCC", link: "\uD83D\uDD17", bell: "\uD83D\uDD14", coffee: "\u2615", sunny: "\u2600\uFE0F",
    zap: "\u26A1", seedling: "\uD83C\uDF31", chart_with_upwards_trend: "\uD83D\uDCC8", saluting_face: "\uD83E\uDEE1",
    slightly_smiling_face: "\uD83D\uDE42", upside_down_face: "\uD83D\uDE43", sweat: "\uD83D\uDE13", ok: "\uD83C\uDD97"
  };
  var PICKER = ["thumbsup", "pray", "bow", "white_check_mark", "eyes", "bulb", "thinking_face", "sweat_smile",
    "smile", "joy", "sob", "clap", "tada", "fire", "sparkles", "heart", "muscle", "ok_hand", "memo", "warning",
    "rocket", "100", "coffee", "saluting_face"];
  var ICON_THREAD = '<svg viewBox="0 0 24 24"><path d="M4 5h16v11H9l-5 4z"/></svg>';
  var ICON_SAVE = '<svg viewBox="0 0 24 24"><path d="M7 4h10v16l-5-4-5 4z"/></svg>';
  var ICON_X = '<svg viewBox="0 0 24 24"><path d="M6 6l12 12M18 6L6 18"/></svg>';

  function channelSlugFromPath() {
    var parts = location.pathname.split("/").filter(Boolean);
    if (parts[0] === "c" && parts[1]) { return parts[1]; }
    return null;
  }

  function channelSlug() {
    return channelSlugFromPath() || config.default_channel || "general";
  }

  function apiPrefix() {
    return "/api/c/" + channelSlug();
  }

  function currentChannelName() {
    var slug = channelSlug();
    var list = config.channels || [];
    for (var i = 0; i < list.length; i++) {
      if (list[i].slug === slug) { return list[i].name; }
    }
    return slug;
  }

  function channelPath() {
    return "/c/" + channelSlug();
  }

  function readStorageKey(slug) {
    return "webchat.read." + slug;
  }

  function markChannelRead(ts) {
    if (!ts) { return; }
    try { localStorage.setItem(readStorageKey(channelSlug()), ts); } catch (e) {}
    refreshChannelListBadges();
  }

  function syncChannelsView() {
    if (!appEl) { return; }
    var base = channelPath();
    var onTop = location.pathname === base || location.pathname === base + "/";
    if (appEl.classList.contains("has-channels") && onTop && location.hash === "#channels") {
      appEl.classList.add("show-channels");
    } else {
      appEl.classList.remove("show-channels");
    }
  }

  function refreshChannelListBadges() {
    if (!channelListEl || channelListEl.hidden) { return; }
    fetch("/api/channels").then(function (r) { return r.json(); }).then(function (rows) {
      if (!Array.isArray(rows)) { return; }
      var bySlug = {};
      rows.forEach(function (row) { bySlug[row.slug] = row; });
      var links = channelListEl.querySelectorAll("a[data-slug]");
      var anyUnread = false;
      for (var i = 0; i < links.length; i++) {
        var link = links[i];
        var slug = link.getAttribute("data-slug");
        var info = bySlug[slug];
        var last = info && info.last_ts;
        var read = null;
        try { read = localStorage.getItem(readStorageKey(slug)); } catch (e) {}
        var show = slug !== channelSlug() && last && (!read || last > read);
        if (show) {
          link.classList.add("has-unread");
          anyUnread = true;
        } else {
          link.classList.remove("has-unread");
        }
      }
      if (channelBackEl) {
        if (anyUnread) { channelBackEl.classList.add("has-unread"); }
        else { channelBackEl.classList.remove("has-unread"); }
      }
    }).catch(function () {});
  }

  function renderChannelList() {
    var list = config.channels || [];
    channelListEl.innerHTML = "";
    if (list.length <= 1) {
      channelListEl.hidden = true;
      channelListEl.classList.remove("show");
      if (appEl) {
        appEl.classList.remove("has-channels");
        appEl.classList.remove("show-channels");
      }
      syncChannelsView();
      return;
    }
    if (appEl) { appEl.classList.add("has-channels"); }
    channelListEl.hidden = false;
    channelListEl.classList.add("show");
    var title = document.createElement("div");
    title.className = "channel-list-title";
    title.textContent = "Channels";
    channelListEl.appendChild(title);
    var cur = channelSlug();
    list.forEach(function (ch) {
      var a = document.createElement("a");
      a.href = "/c/" + ch.slug;
      a.setAttribute("data-slug", ch.slug);
      if (ch.slug === cur) { a.className = "active"; }
      a.appendChild(document.createTextNode("# " + ch.name));
      channelListEl.appendChild(a);
    });
    refreshChannelListBadges();
    if (channelPollTimer === null) {
      channelPollTimer = setInterval(refreshChannelListBadges, CHANNEL_POLL_MS);
    }
    syncChannelsView();
  }

  function threadPath(id) {
    return channelPath() + "/t/" + id;
  }

  function messagePath(id) {
    return channelPath() + "/p/" + id;
  }

  function bookmarksPath() {
    return channelPath() + "/bookmarks";
  }

  function pushPath(path) {
    if (restoring) { return; }
    if (location.pathname + location.hash === path) { return; }
    history.pushState(null, "", path);
    syncChannelsView();
  }

  function replacePath(path) {
    if (location.pathname + location.hash === path) { return; }
    history.replaceState(null, "", path);
    syncChannelsView();
  }

  function esc(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }

  function anchor(href, label) {
    return '<a href="' + href.replace(/'/g, "&#39;") + '" target="_blank" rel="noopener noreferrer">' + label + "</a>";
  }

  function md(text) {
    var keep = [];
    function stash(html) { keep.push(html); return "\u0000" + (keep.length - 1) + "\u0000"; }
    var s = esc(text || "");
    s = s.replace(/```(?:[A-Za-z0-9_+-]*\n)?([\s\S]*?)```\n?/g, function (_m, code) {
      return stash("<pre>" + code.replace(/\n$/, "") + "</pre>");
    });
    s = s.replace(/`([^`\n]+)`/g, function (_m, code) { return stash("<code>" + code + "</code>"); });
    s = s.replace(/\[([^\]\n]+)\]\(([^)\s]+)\)/g, function (_m, label, href) {
      var value = href.trim();
      if (!/^(https?:\/\/|mailto:|\/|#)/i.test(value)) { return label; }
      return stash(anchor(value, label));
    });
    s = s.replace(/https?:\/\/[^\s<>"'\u0000]+/g, function (url) {
      var trail = (url.match(/[.,;:!?)\]]+$/) || [""])[0];
      var bare = url.slice(0, url.length - trail.length);
      return stash(anchor(bare, bare)) + trail;
    });
    s = s.replace(/^([ \t]*)[-*] (?=\S)/gm, "$1\u2022 ");
    s = s.replace(/^#{1,6} +(.+)$/gm, "<strong>$1</strong>");
    s = s.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/(^|[^*\w])\*([^*\n]+)\*(?!\w)/g, "$1<em>$2</em>");
    s = s.replace(/~~([^~\n]+)~~/g, "<del>$1</del>");
    s = s.replace(/(^|[\s(])@([^\s@<>()\u0000]+)/g, '$1<span class="mention">@$2</span>');
    s = s.replace(/^(?:&gt; ?.*(?:\n|$))+/gm, function (block) {
      return "<blockquote>" + block.replace(/\n$/, "").replace(/^&gt; ?/gm, "") + "</blockquote>";
    });
    for (var i = 0; i < 3 && s.indexOf("\u0000") !== -1; i++) {
      s = s.replace(/\u0000(\d+)\u0000/g, function (_m, n) { return keep[Number(n)]; });
    }
    return s;
  }

  function displayName(author) {
    return config.display_names[author] || author || "";
  }

  function avatarSrc(author) {
    var file = config.avatars[author];
    if (!file) { return ""; }
    if (/^(https?:\/\/|data:image\/)/i.test(file)) { return file; }
    return "/assets/" + encodeURIComponent(file);
  }

  function avatarColor(author) {
    var h = 0;
    var s = String(author || "");
    for (var i = 0; i < s.length; i++) { h = (h * 31 + s.charCodeAt(i)) | 0; }
    return AVATAR_COLORS[Math.abs(h) % AVATAR_COLORS.length];
  }

  function makeAvatar(author, tiny) {
    var src = avatarSrc(author);
    if (src) {
      var img = document.createElement("img");
      img.className = "avatar" + (tiny ? " tiny" : "");
      img.src = src;
      img.alt = "";
      return img;
    }
    var el = document.createElement("div");
    el.className = "avatar initial" + (tiny ? " tiny" : "");
    el.style.background = avatarColor(author);
    var name = displayName(author);
    el.textContent = name ? name.charAt(0).toUpperCase() : "?";
    return el;
  }

  function rowName(row) {
    if (row.display && typeof row.display.name === "string" && row.display.name) {
      return row.display.name;
    }
    return displayName(row.author);
  }

  function rowAvatar(row, tiny) {
    var icon = row.display && row.display.icon_url;
    if (typeof icon === "string" && /^https?:\/\//i.test(icon)) {
      var img = document.createElement("img");
      img.className = "avatar" + (tiny ? " tiny" : "");
      img.src = icon;
      img.alt = "";
      return img;
    }
    var src = avatarSrc(row.author);
    if (src) {
      var img2 = document.createElement("img");
      img2.className = "avatar" + (tiny ? " tiny" : "");
      img2.src = src;
      img2.alt = "";
      return img2;
    }
    var el = document.createElement("div");
    el.className = "avatar initial" + (tiny ? " tiny" : "");
    el.style.background = avatarColor(row.author);
    var name = rowName(row);
    el.textContent = name ? name.charAt(0).toUpperCase() : "?";
    return el;
  }

  function pad2(n) { return String(n).padStart(2, "0"); }

  function sameDay(a, b) {
    return a.getFullYear() === b.getFullYear() && a.getMonth() === b.getMonth() && a.getDate() === b.getDate();
  }

  function formatClock(ts) {
    if (!ts) { return ""; }
    var d = new Date(ts);
    if (isNaN(d.getTime())) { return ts; }
    return pad2(d.getHours()) + ":" + pad2(d.getMinutes());
  }

  function dayLabel(ts) {
    var d = new Date(ts);
    if (isNaN(d.getTime())) { return ""; }
    var now = new Date();
    var yesterday = new Date(now.getFullYear(), now.getMonth(), now.getDate() - 1);
    if (sameDay(d, now)) { return "Today"; }
    if (sameDay(d, yesterday)) { return "Yesterday"; }
    var WD = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];
    var MO = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
    var n = d.getDate();
    var suffix = (n % 10 === 1 && n !== 11) ? "st" : (n % 10 === 2 && n !== 12) ? "nd" : (n % 10 === 3 && n !== 13) ? "rd" : "th";
    var label = WD[d.getDay()] + ", " + MO[d.getMonth()] + " " + n + suffix;
    return d.getFullYear() === now.getFullYear() ? label : label + ", " + d.getFullYear();
  }

  function formatLastReply(ts) {
    if (!ts) { return ""; }
    var d = new Date(ts);
    if (isNaN(d.getTime())) { return ""; }
    var now = new Date();
    var clock = pad2(d.getHours()) + ":" + pad2(d.getMinutes());
    if (sameDay(d, now)) { return "Last reply today at " + clock; }
    var yesterday = new Date(now.getFullYear(), now.getMonth(), now.getDate() - 1);
    if (sameDay(d, yesterday)) { return "Last reply yesterday at " + clock; }
    return "Last reply " + d.getFullYear() + "-" + pad2(d.getMonth() + 1) + "-" + pad2(d.getDate()) + " " + clock;
  }

  function reactionEmoji(name) {
    return EMOJI[name] || (":" + name + ":");
  }

  function atBottom(c) { return c.scrollHeight - c.scrollTop - c.clientHeight < 80; }
  function scrollBottom(c) { c.scrollTop = c.scrollHeight; }
  [log, panelBody].forEach(function (c) {
    c.addEventListener("scroll", function () {
      stick[c.id] = atBottom(c);
      if (c === log && c.scrollTop < 300) { loadOlder(); }
    });
  });

  function renderState(meta, status) {
    var old = meta.querySelector(".state");
    if (old) { old.remove(); }
    var glyph = status === "working" ? "\u23F3" : (status === "failed" || status === "cancelled") ? "\u274C" : "";
    if (!glyph) { return; }
    var span = document.createElement("span");
    span.className = "state";
    span.title = status;
    span.textContent = glyph;
    if (status === "cancelled") { span.style.opacity = "0.5"; }
    meta.appendChild(span);
  }

  function renderReactions(el, reactions, messageId) {
    var old = el.querySelector(".reactions");
    if (old) { old.remove(); }
    if (!reactions || !reactions.length) { return; }
    var counts = {};
    var order = [];
    reactions.forEach(function (name) {
      if (!counts[name]) { order.push(name); }
      counts[name] = (counts[name] || 0) + 1;
    });
    var box = document.createElement("div");
    box.className = "reactions";
    order.forEach(function (name) {
      var chip = document.createElement("span");
      chip.className = "chip";
      chip.setAttribute("role", "button");
      chip.style.cursor = "pointer";
      chip.title = ":" + name + ":";
      var emoji = document.createElement("span");
      emoji.className = "emoji";
      emoji.textContent = reactionEmoji(name);
      chip.appendChild(emoji);
      chip.appendChild(document.createTextNode(String(counts[name])));
      chip.addEventListener("click", function (e) {
        e.stopPropagation();
        fetch(apiPrefix() + "/messages/" + messageId + "/reactions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: name }),
        }).catch(function () {});
      });
      box.appendChild(chip);
    });
    el.appendChild(box);
  }

  function renderFiles(el, files) {
    if (!files || !files.length) { return; }
    var box = document.createElement("div");
    box.className = "files";
    files.forEach(function (f) {
      var fig = document.createElement("div");
      fig.className = "file";
      var label = document.createElement("div");
      label.className = "file-name";
      label.textContent = (f.name || "image") + " \u25BE";
      var img = document.createElement("img");
      img.src = "/files/" + f.id;
      img.alt = f.name || "";
      img.loading = "lazy";
      img.addEventListener("load", function () {
        var sc = img.closest(".scroll");
        if (sc && stick[sc.id]) { scrollBottom(sc); }
      });
      img.addEventListener("click", function (e) {
        e.stopPropagation();
        openLightbox(img.src, f.name || "");
      });
      fig.appendChild(label);
      fig.appendChild(img);
      box.appendChild(fig);
    });
    el.appendChild(box);
  }

  function renderThreadSummary(el, row) {
    var old = el.querySelector(".thread-summary");
    if (old) { old.remove(); }
    if (!row.reply_count) { return; }
    var summary = document.createElement("div");
    summary.className = "thread-summary";
    var avatars = document.createElement("span");
    avatars.className = "avatars";
    var parts = row.participants || [];
    for (var i = 0; i < parts.length && i < 5; i++) {
      avatars.appendChild(makeAvatar(parts[i], true));
    }
    summary.appendChild(avatars);
    var count = document.createElement("span");
    count.className = "count";
    count.textContent = row.reply_count + (row.reply_count === 1 ? " reply" : " replies");
    summary.appendChild(count);
    if (row.last_reply_ts) {
      var last = document.createElement("span");
      last.className = "last";
      last.textContent = formatLastReply(row.last_reply_ts);
      summary.appendChild(last);
    }
    summary.addEventListener("click", function (e) {
      e.stopPropagation();
      openThread(row.message_id);
    });
    el.appendChild(summary);
  }

  function renderSave(bar, row) {
    var old = bar.querySelector(".save");
    if (old) { old.remove(); }
    if (row.thread_ts) { return; }
    var btn = document.createElement("button");
    btn.type = "button";
    btn.className = "save" + (row.bookmarked ? " on" : "");
    btn.innerHTML = ICON_SAVE;
    btn.title = row.bookmarked ? "Remove from saved items" : "Save for later";
    btn.addEventListener("click", function (e) {
      e.stopPropagation();
      var current = rowsById[row.message_id] || row;
      fetch(apiPrefix() + "/messages/" + current.message_id + "/bookmark", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ bookmarked: !current.bookmarked })
      });
    });
    bar.appendChild(btn);
  }

  function renderCopyLink(bar, row) {
    var btn = document.createElement("button");
    btn.type = "button";
    btn.className = "copy-link";
    btn.textContent = "Link";
    btn.title = "Copy link";
    btn.addEventListener("click", function (e) {
      e.stopPropagation();
      var url = location.origin + messagePath(row.message_id);
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(url);
      }
    });
    bar.appendChild(btn);
  }

  function isContinuation(prev, row) {
    if (!prev || !prev.classList.contains("msg") || prev.dataset.author !== (row.author || "")) { return false; }
    var a = new Date(prev.dataset.ts).getTime();
    var b = new Date(row.ts).getTime();
    return !isNaN(a) && !isNaN(b) && b - a >= 0 && b - a < GROUP_MS && sameDay(new Date(a), new Date(b));
  }

  function fillMessage(el, row, container) {
    el.textContent = "";
    el.dataset.author = row.author || "";
    el.dataset.ts = row.ts || "";
    var cont = isContinuation(el.previousElementSibling, row);
    el.classList.toggle("cont", cont);
    var gutter = document.createElement("div");
    gutter.className = "gutter";
    if (cont) {
      var gt = document.createElement("div");
      gt.className = "gutter-time";
      gt.textContent = formatClock(row.ts);
      gutter.appendChild(gt);
    } else {
      gutter.appendChild(rowAvatar(row, false));
    }
    var content = document.createElement("div");
    content.className = "content";
    var meta = document.createElement("div");
    meta.className = "meta";
    if (!cont) {
      var name = document.createElement("span");
      name.className = "name";
      name.textContent = rowName(row);
      meta.appendChild(name);
      var time = document.createElement("span");
      time.className = "time";
      time.textContent = formatClock(row.ts);
      if (row.ts) { time.title = row.ts; }
      meta.appendChild(time);
    }
    renderState(meta, row.status);
    if (meta.childNodes.length) { content.appendChild(meta); }
    if (row.text) {
      var body = document.createElement("div");
      body.className = "body";
      body.innerHTML = md(row.text);
      content.appendChild(body);
    }
    renderFiles(content, row.files);
    renderReactions(content, row.reactions, row.message_id);
    if (container === log && !row.thread_ts) {
      renderThreadSummary(content, row);
    }
    el.appendChild(gutter);
    el.appendChild(content);
    var bar = document.createElement("div");
    bar.className = "actions";
    if (container === log && !row.thread_ts) {
      var reply = document.createElement("button");
      reply.type = "button";
      reply.title = "Reply in thread";
      reply.innerHTML = ICON_THREAD;
      reply.addEventListener("click", function (e) {
        e.stopPropagation();
        openThread(row.message_id);
      });
      bar.appendChild(reply);
    }
    renderSave(bar, row);
    renderCopyLink(bar, row);
    if (bar.childNodes.length) { el.appendChild(bar); }
  }

  // Each day gets its own section so its sticky pill only sticks while that day is in view.
  function daySection(container, row) {
    var last = container.lastElementChild;
    var section = last && last.classList.contains("day-section") ? last : null;
    var d = new Date(row.ts);
    if (isNaN(d.getTime())) { return section || container; }
    if (section && sameDay(new Date(section.dataset.ts), d)) { return section; }
    section = document.createElement("div");
    section.className = "day-section";
    section.dataset.ts = row.ts;
    var div = document.createElement("div");
    div.className = "day-divider";
    var pill = document.createElement("span");
    pill.className = "day-pill";
    pill.textContent = dayLabel(row.ts);
    div.appendChild(pill);
    section.appendChild(div);
    container.appendChild(section);
    return section;
  }

  function updateMemberCount() {
    var seen = {};
    Object.keys(rowsById).forEach(function (id) { seen[rowsById[id].author || ""] = true; });
    document.getElementById("member-count").textContent = String(Math.max(1, Object.keys(seen).length));
  }

  function upsertRow(row) {
    rowsById[row.message_id] = row;
    if (!row.thread_ts && row.ts) { markChannelRead(row.ts); }
    if (panelMode === "thread" && (row.message_id === threadTs || row.thread_ts === threadTs)) {
      render(row, panelBody);
    }
    if (panelMode === "saved" && !row.thread_ts) {
      var panelRow = document.getElementById("panel-body-m-" + row.message_id);
      if (row.bookmarked) { render(row, panelBody); }
      else if (panelRow) { panelRow.remove(); }
    }
    if (!row.thread_ts) {
      render(row, log);
    }
  }

  function refreshParent(threadId) {
    fetch(apiPrefix() + "/threads/" + threadId).then(function (r) { return r.json(); }).then(function (rows) {
      rows.forEach(function (row) {
        if (row.message_id === threadId) {
          rowsById[row.message_id] = row;
          render(row, log);
        }
      });
    });
  }

  function showActions(el) {
    var open = document.querySelectorAll(".msg.actions-open");
    for (var i = 0; i < open.length; i++) {
      if (open[i] !== el) { open[i].classList.remove("actions-open"); }
    }
    if (el) { el.classList.add("actions-open"); }
  }

  if (touch) {
    document.addEventListener("click", function (e) {
      if (!e.target.closest(".msg")) { showActions(null); }
    });
  }

  function render(row, container) {
    var id = container.id + "-m-" + row.message_id;
    var el = document.getElementById(id);
    var created = false;
    if (!el) {
      var parent = container === log ? daySection(container, row) : container;
      el = document.createElement("div");
      el.id = id;
      el.className = "msg";
      el.addEventListener("click", function (e) {
        if (!touch) { return; }
        if (e.target.closest("a, img, button")) { return; }
        showActions(el);
      });
      parent.appendChild(el);
      created = true;
    }
    fillMessage(el, row, container);
    el.classList.toggle("selected", panelMode === "thread" && threadTs === row.message_id && container === log);
    if (created && !rebuilding) {
      if (container === log) { logOrder.push(row.message_id); }
      updateMemberCount();
      if (stick[container.id]) { scrollBottom(container); }
    }
  }

  function channelIntro() {
    var box = document.createElement("div");
    box.className = "channel-intro";
    var title = document.createElement("div");
    title.className = "title";
    title.textContent = "# " + currentChannelName();
    var sub = document.createElement("div");
    sub.className = "sub";
    sub.textContent = "This is the very beginning of the #" + currentChannelName() + " channel.";
    box.appendChild(title);
    box.appendChild(sub);
    return box;
  }

  function rebuildLog() {
    rebuilding = true;
    log.textContent = "";
    if (!backlog.more) { log.appendChild(channelIntro()); }
    logOrder.forEach(function (id) {
      if (rowsById[id]) { render(rowsById[id], log); }
    });
    rebuilding = false;
    updateMemberCount();
  }

  function addRoots(rows) {
    var ids = [];
    rows.forEach(function (row) {
      if (row.thread_ts || logOrder.indexOf(row.message_id) !== -1 || ids.indexOf(row.message_id) !== -1) { return; }
      rowsById[row.message_id] = row;
      ids.push(row.message_id);
    });
    return ids;
  }

  function loadOlder() {
    if (backlog.loading || !backlog.more || !logOrder.length) { return; }
    var oldest = rowsById[logOrder[0]];
    if (!oldest || !oldest.ts) { return; }
    backlog.loading = true;
    var spinner = document.createElement("div");
    spinner.className = "history-loading";
    spinner.textContent = "Loading older messages...";
    log.insertBefore(spinner, log.firstChild);
    fetch(apiPrefix() + "/messages?limit=" + PAGE + "&before=" + encodeURIComponent(oldest.ts)).then(function (r) {
      if (!r.ok) { throw new Error("HTTP " + r.status); }
      return r.json();
    }).then(function (rows) {
      var ids = addRoots(rows);
      if (rows.length < PAGE) { backlog.more = false; }
      var height = log.scrollHeight;
      var top = log.scrollTop;
      logOrder = ids.concat(logOrder);
      rebuildLog();
      log.scrollTop = log.scrollHeight - height + top;
      markSelected();
    }).catch(function () {
      spinner.remove();
    }).then(function () {
      backlog.loading = false;
      if (backlog.more && log.scrollHeight <= log.clientHeight) { loadOlder(); }
    });
  }

  function renderThreadDivider(count) {
    var old = document.getElementById("panel-divider");
    if (old) { old.remove(); }
    if (!count) { return; }
    var div = document.createElement("div");
    div.id = "panel-divider";
    div.className = "divider";
    div.textContent = count + (count === 1 ? " reply" : " replies");
    panelBody.appendChild(div);
  }

  function markSelected() {
    var nodes = log.querySelectorAll(".msg");
    for (var i = 0; i < nodes.length; i++) {
      nodes[i].classList.toggle("selected", panelMode === "thread" && nodes[i].id === "log-m-" + threadTs);
    }
  }

  function openPanel(mode, title) {
    panelMode = mode;
    panel.classList.add("open");
    panelTitle.textContent = title;
    panelSub.textContent = mode === "thread" ? "# " + currentChannelName() : "";
    panelBody.textContent = "";
    stick["panel-body"] = true;
    savedLink.classList.toggle("active", mode === "saved");
    messagesTab.classList.toggle("active", mode !== "saved");
  }

  function highlightMessage(id) {
    var el = document.getElementById("log-m-" + id) || document.getElementById("panel-body-m-" + id);
    if (!el) { return; }
    el.classList.add("selected");
    el.scrollIntoView({ block: "center", behavior: "smooth" });
  }

  function openThread(rootId, opts) {
    opts = opts || {};
    threadTs = rootId;
    openPanel("thread", "Thread");
    panelForm.classList.remove("hidden");
    clearComposer(panelComposer);
    markSelected();
    fetch(apiPrefix() + "/threads/" + rootId).then(function (r) { return r.json(); }).then(function (rows) {
      if (threadTs !== rootId) { return; }
      if (!rows.length) {
        closePanel({ push: false });
        replacePath(channelPath());
        return;
      }
      panelBody.textContent = "";
      var replyCount = 0;
      rows.forEach(function (row) {
        rowsById[row.message_id] = row;
        if (row.message_id === rootId) {
          render(row, panelBody);
        } else if (row.thread_ts === rootId) {
          replyCount += 1;
        }
      });
      renderThreadDivider(replyCount);
      rows.forEach(function (row) {
        if (row.thread_ts === rootId) {
          render(row, panelBody);
        }
      });
      scrollBottom(panelBody);
      if (!touch) { panelComposer.input.focus(); }
      if (opts.push !== false && !restoring) { pushPath(threadPath(rootId)); }
      if (opts.onReady) { opts.onReady(); }
    });
  }

  function closePanel(opts) {
    opts = opts || {};
    threadTs = null;
    panelMode = null;
    panel.classList.remove("open");
    panelBody.textContent = "";
    panelForm.classList.add("hidden");
    savedLink.classList.remove("active");
    messagesTab.classList.add("active");
    markSelected();
    if (!touch) { mainComposer.input.focus(); }
    if (opts.push !== false && !restoring) { pushPath(channelPath()); }
  }

  function loadSaved(opts) {
    opts = opts || {};
    threadTs = null;
    openPanel("saved", "Saved items");
    panelForm.classList.add("hidden");
    markSelected();
    fetch(apiPrefix() + "/bookmarks").then(function (r) { return r.json(); }).then(function (rows) {
      panelBody.textContent = "";
      rows.forEach(function (row) {
        rowsById[row.message_id] = row;
        render(row, panelBody);
      });
      panelBody.scrollTop = 0;
      if (opts.push !== false && !restoring) { pushPath(bookmarksPath()); }
    });
  }

  function activitySeen() {
    try { return localStorage.getItem(ACTIVITY_SEEN_KEY); } catch (e) { return null; }
  }

  function setActivitySeen(ts) {
    if (!ts) { return; }
    try { localStorage.setItem(ACTIVITY_SEEN_KEY, ts); } catch (e) {}
  }

  function refreshActivityCount() {
    return fetch("/api/activity?limit=200").then(function (r) { return r.json(); }).then(function (rows) {
      if (!Array.isArray(rows)) { return; }
      var seen = activitySeen();
      var count = 0;
      var badge = document.getElementById("activity-count");
      if (!seen) {
        if (rows.length) { setActivitySeen(rows[0].ts); }
      } else {
        for (var i = 0; i < rows.length; i++) {
          if (rows[i].ts && rows[i].ts > seen) { count += 1; }
        }
      }
      if (count > 0) {
        badge.hidden = false;
        badge.textContent = String(count);
      } else {
        badge.hidden = true;
        badge.textContent = "";
      }
      if (navigator.setAppBadge) {
        if (count > 0) {
          navigator.setAppBadge(count).catch(function () {});
        } else if (navigator.clearAppBadge) {
          navigator.clearAppBadge().catch(function () {});
        }
      }
    }).catch(function () {});
  }

  function startActivityPoll() {
    refreshActivityCount();
    if (activityPollTimer === null) {
      activityPollTimer = setInterval(refreshActivityCount, CHANNEL_POLL_MS);
    }
  }

  function loadActivity(opts) {
    opts = opts || {};
    var seenBefore = activitySeen();
    threadTs = null;
    openPanel("activity", "Activity");
    panelForm.classList.add("hidden");
    markSelected();
    fetch("/api/activity?limit=50").then(function (r) { return r.json(); }).then(function (rows) {
      panelBody.textContent = "";
      var newest = null;
      if (!Array.isArray(rows)) { return; }
      rows.forEach(function (row) {
        if (row.ts && (!newest || row.ts > newest)) { newest = row.ts; }
        var el = document.createElement("div");
        el.className = "activity-row";
        if (seenBefore && row.ts && row.ts > seenBefore) { el.classList.add("unread"); }
        var ch = document.createElement("div");
        ch.className = "activity-channel";
        ch.textContent = "# " + (row.channel_name || row.slug || "");
        var name = document.createElement("div");
        name.className = "activity-name";
        name.textContent = rowName(row);
        var text = document.createElement("div");
        text.className = "activity-text";
        text.textContent = row.text || "";
        var time = document.createElement("div");
        time.className = "activity-time";
        time.textContent = formatClock(row.ts);
        el.appendChild(ch);
        el.appendChild(name);
        el.appendChild(text);
        el.appendChild(time);
        el.addEventListener("click", function () {
          location.href = "/c/" + row.slug + "/p/" + row.message_id;
        });
        panelBody.appendChild(el);
      });
      panelBody.scrollTop = 0;
      if (newest) { setActivitySeen(newest); }
      refreshActivityCount();
      if (opts.push !== false && !restoring) { pushPath("/activity"); }
    });
  }

  function restoreFromPath() {
    restoring = true;
    var path = location.pathname;
    if (path === "/activity") {
      loadActivity({ push: false });
      restoring = false;
      return;
    }
    var base = channelPath();
    if (path === base || path === base + "/") {
      closePanel({ push: false });
      restoring = false;
      return;
    }
    var match = path.match(/^\/c\/[^/]+\/t\/([^/]+)$/);
    if (match) {
      openThread(match[1], { push: false });
      restoring = false;
      return;
    }
    if (/^\/c\/[^/]+\/bookmarks$/.test(path)) {
      loadSaved({ push: false });
      restoring = false;
      return;
    }
    match = path.match(/^\/c\/[^/]+\/p\/([^/]+)$/);
    if (match) {
      var messageId = match[1];
      fetch(apiPrefix() + "/threads/" + messageId).then(function (r) { return r.json(); }).then(function (rows) {
        var row = null;
        for (var i = 0; i < rows.length; i++) {
          if (rows[i].message_id === messageId) { row = rows[i]; break; }
        }
        if (!row) {
          replacePath(channelPath());
          restoring = false;
          return;
        }
        if (row.thread_ts) {
          openThread(row.thread_ts, {
            push: false,
            onReady: function () { highlightMessage(messageId); }
          });
        } else if (logOrder.indexOf(messageId) !== -1) {
          highlightMessage(messageId);
        } else {
          openThread(messageId, { push: false });
        }
        restoring = false;
      }).catch(function () {
        replacePath(channelPath());
        restoring = false;
      });
      return;
    }
    replacePath(channelPath());
    restoring = false;
  }

  function openLightbox(src, caption) {
    lightbox.querySelector("img").src = src;
    lightbox.querySelector(".caption").textContent = caption;
    lightbox.classList.add("open");
  }

  function closeLightbox() {
    lightbox.classList.remove("open");
    lightbox.querySelector("img").removeAttribute("src");
  }

  lightbox.addEventListener("click", closeLightbox);
  document.getElementById("panel-close").addEventListener("click", closePanel);
  document.getElementById("panel-back").addEventListener("click", closePanel);
  if (channelBackEl) {
    channelBackEl.addEventListener("click", function () {
      pushPath(channelPath() + "#channels");
      syncChannelsView();
    });
  }
  channelListEl.addEventListener("click", function (e) {
    var link = e.target.closest ? e.target.closest("a[data-slug]") : null;
    if (!link || !link.classList.contains("active")) { return; }
    e.preventDefault();
    replacePath(channelPath());
    syncChannelsView();
  });
  window.addEventListener("hashchange", syncChannelsView);
  savedLink.addEventListener("click", function (e) {
    e.preventDefault();
    if (panelMode === "saved") { closePanel(); } else { loadSaved(); }
  });
  document.getElementById("activity-btn").addEventListener("click", function () { loadActivity(); });
  messagesTab.addEventListener("click", function (e) {
    e.preventDefault();
    if (panelMode === "saved") { closePanel(); }
  });

  function insertAtCursor(input, text) {
    var s = input.selectionStart;
    var e = input.selectionEnd;
    input.value = input.value.slice(0, s) + text + input.value.slice(e);
    input.selectionStart = input.selectionEnd = s + text.length;
    input.focus();
    input.dispatchEvent(new Event("input"));
  }

  function applyFormat(input, fmt) {
    var s = input.selectionStart;
    var e = input.selectionEnd;
    var v = input.value;
    if (fmt === "ul" || fmt === "ol") {
      var lineStart = v.lastIndexOf("\n", s - 1) + 1;
      var prefix = fmt === "ul" ? "- " : "1. ";
      input.value = v.slice(0, lineStart) + prefix + v.slice(lineStart);
      input.selectionStart = input.selectionEnd = e + prefix.length;
    } else {
      var marks = {
        bold: ["**", "**"], italic: ["*", "*"], strike: ["~~", "~~"], code: ["`", "`"],
        codeblock: ["```\n", "\n```"], link: ["[", "](https://)"]
      }[fmt];
      if (!marks) { return; }
      input.value = v.slice(0, s) + marks[0] + v.slice(s, e) + marks[1] + v.slice(e);
      input.selectionStart = s + marks[0].length;
      input.selectionEnd = e + marks[0].length;
    }
    input.focus();
    input.dispatchEvent(new Event("input"));
  }

  function autoGrow(input) {
    input.style.height = "auto";
    input.style.height = Math.min(input.scrollHeight, window.innerHeight * 0.4) + "px";
  }

  function notice(c, text) {
    c.notice.textContent = text;
    clearTimeout(c.noticeTimer);
    if (text) { c.noticeTimer = setTimeout(function () { c.notice.textContent = ""; }, 5000); }
  }

  function isUploading(c) {
    return c.pending.some(function (p) { return !p.id && !p.failed; });
  }

  function readyFiles(c) {
    return c.pending.filter(function (p) { return p.id; });
  }

  function updateSend(c) {
    c.send.disabled = c.sending || isUploading(c) || (!c.input.value.trim() && !readyFiles(c).length);
  }

  function renderPending(c) {
    c.preview.textContent = "";
    c.preview.classList.toggle("show", c.pending.length > 0);
    c.pending.forEach(function (item) {
      var box = document.createElement("div");
      box.className = "attach" + (item.failed ? " failed" : item.id ? "" : " uploading");
      box.title = item.failed ? "Upload failed: " + item.name : item.name;
      var img = document.createElement("img");
      img.src = item.url;
      img.alt = "";
      box.appendChild(img);
      var remove = document.createElement("button");
      remove.type = "button";
      remove.className = "remove";
      remove.title = "Remove";
      remove.innerHTML = ICON_X;
      remove.addEventListener("click", function () {
        URL.revokeObjectURL(item.url);
        c.pending.splice(c.pending.indexOf(item), 1);
        renderPending(c);
        updateSend(c);
      });
      box.appendChild(remove);
      c.preview.appendChild(box);
    });
  }

  function uploadOne(c, item) {
    fetch("/files?name=" + encodeURIComponent(item.name), {
      method: "POST",
      headers: { "Content-Type": item.file.type },
      body: item.file
    }).then(function (r) {
      if (!r.ok) { throw new Error("HTTP " + r.status); }
      return r.json();
    }).then(function (entry) {
      item.id = entry.id;
      item.name = entry.name;
    }).catch(function (err) {
      item.failed = true;
      notice(c, "Upload failed (" + err.message + "): " + item.name);
    }).then(function () {
      renderPending(c);
      updateSend(c);
    });
  }

  function addFiles(c, list) {
    for (var i = 0; i < list.length; i++) {
      var f = list[i];
      if (!IMAGE_TYPES.test(f.type)) {
        notice(c, "Only PNG, JPEG, GIF and WebP images can be attached.");
        continue;
      }
      if (f.size > config.max_upload_bytes) {
        notice(c, "Too large (max " + Math.round(config.max_upload_bytes / 1048576) + " MB): " + f.name);
        continue;
      }
      var item = { file: f, name: f.name || "image", url: URL.createObjectURL(f), id: null, failed: false };
      c.pending.push(item);
      uploadOne(c, item);
    }
    renderPending(c);
    updateSend(c);
  }

  function clearComposer(c) {
    c.pending.forEach(function (p) { URL.revokeObjectURL(p.url); });
    c.pending = [];
    c.input.value = "";
    autoGrow(c.input);
    renderPending(c);
    notice(c, "");
    updateSend(c);
  }

  function submit(c) {
    if (c.threaded && !threadTs) { return; }
    if (c.sending || isUploading(c)) { return; }
    var text = c.input.value;
    var files = readyFiles(c);
    if (!text.trim() && !files.length) { return; }
    var body = { text: text };
    if (files.length) {
      body.files = files.map(function (p) { return { id: p.id, name: p.name }; });
    }
    if (c.threaded) { body.thread_ts = threadTs; }
    c.sending = true;
    updateSend(c);
    fetch(apiPrefix() + "/messages", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body)
    }).then(function (r) {
      if (r.ok) {
        clearComposer(c);
        stick[c.threaded ? "panel-body" : "log"] = true;
      } else {
        notice(c, "Send failed (HTTP " + r.status + ")");
      }
    }).catch(function () {
      notice(c, "Send failed (network)");
    }).then(function () {
      c.sending = false;
      updateSend(c);
    });
  }

  function makeComposer(form, input, preview, fileInput, attachBtn, noticeEl, threaded) {
    var box = form.querySelector(".composer-box");
    if (touch) { box.classList.add("no-fmt"); }
    var pop = form.querySelector(".emoji-pop");
    var c = {
      form: form, input: input, preview: preview, notice: noticeEl, pending: [], threaded: threaded,
      send: form.querySelector(".send"), sending: false, noticeTimer: null
    };
    attachBtn.addEventListener("click", function () { fileInput.click(); });
    fileInput.addEventListener("change", function () {
      addFiles(c, fileInput.files);
      fileInput.value = "";
    });
    input.addEventListener("paste", function (e) {
      var data = e.clipboardData;
      if (!data || !data.files || !data.files.length || data.getData("text/plain")) { return; }
      var images = [];
      for (var i = 0; i < data.files.length; i++) {
        if (/^image\//.test(data.files[i].type)) { images.push(data.files[i]); }
      }
      if (images.length) {
        e.preventDefault();
        addFiles(c, images);
      }
    });
    input.addEventListener("keydown", function (e) {
      if (e.key === "Enter" && !e.shiftKey && !e.isComposing && e.keyCode !== 229) {
        e.preventDefault();
        submit(c);
      }
    });
    input.addEventListener("input", function () {
      autoGrow(input);
      updateSend(c);
    });
    form.addEventListener("submit", function (e) {
      e.preventDefault();
      submit(c);
    });
    var fmtButtons = form.querySelectorAll("[data-fmt]");
    for (var i = 0; i < fmtButtons.length; i++) {
      (function (btn) {
        btn.addEventListener("mousedown", function (e) { e.preventDefault(); });
        btn.addEventListener("click", function () { applyFormat(input, btn.getAttribute("data-fmt")); });
      })(fmtButtons[i]);
    }
    form.querySelector(".aa").addEventListener("click", function () { box.classList.toggle("no-fmt"); });
    form.querySelector(".at-btn").addEventListener("click", function () { insertAtCursor(input, "@"); });
    PICKER.forEach(function (name) {
      var b = document.createElement("button");
      b.type = "button";
      b.title = ":" + name + ":";
      b.textContent = reactionEmoji(name);
      b.addEventListener("click", function () {
        pop.classList.remove("open");
        insertAtCursor(input, reactionEmoji(name));
      });
      pop.appendChild(b);
    });
    form.querySelector(".emoji-btn").addEventListener("click", function (e) {
      e.stopPropagation();
      pop.classList.toggle("open");
    });
    document.addEventListener("click", function (e) {
      if (!pop.contains(e.target)) { pop.classList.remove("open"); }
    });
    var dropTarget = threaded ? panel : document.getElementById("main");
    var depth = 0;
    dropTarget.addEventListener("dragenter", function (e) {
      if (!e.dataTransfer || Array.prototype.indexOf.call(e.dataTransfer.types, "Files") === -1) { return; }
      if (threaded && panelMode !== "thread") { return; }
      e.preventDefault();
      depth += 1;
      box.classList.add("dragging");
    });
    dropTarget.addEventListener("dragover", function (e) {
      if (e.dataTransfer && Array.prototype.indexOf.call(e.dataTransfer.types, "Files") !== -1) { e.preventDefault(); }
    });
    dropTarget.addEventListener("dragleave", function () {
      depth = Math.max(0, depth - 1);
      if (!depth) { box.classList.remove("dragging"); }
    });
    dropTarget.addEventListener("drop", function (e) {
      depth = 0;
      box.classList.remove("dragging");
      if (!e.dataTransfer || !e.dataTransfer.files.length) { return; }
      if (threaded && panelMode !== "thread") { return; }
      e.preventDefault();
      e.stopPropagation();
      addFiles(c, e.dataTransfer.files);
    });
    return c;
  }

  var mainComposer = makeComposer(
    document.getElementById("form"), document.getElementById("text"), document.getElementById("attachments"),
    document.getElementById("file-input"), document.getElementById("attach-btn"), document.getElementById("notice"), false
  );
  var panelComposer = makeComposer(
    panelForm, document.getElementById("panel-text"), document.getElementById("panel-attachments"),
    document.getElementById("panel-file-input"), document.getElementById("panel-attach-btn"),
    document.getElementById("panel-notice"), true
  );
  document.addEventListener("dragover", function (e) { e.preventDefault(); });
  document.addEventListener("drop", function (e) { e.preventDefault(); });

  document.addEventListener("keydown", function (e) {
    if (e.key !== "Escape") { return; }
    if (lightbox.classList.contains("open")) { closeLightbox(); return; }
    closePanel();
  });

  function clamp01(n) {
    if (typeof n !== "number" || !isFinite(n)) { return 0; }
    if (n < 0) { return 0; }
    if (n > 1) { return 1; }
    return n;
  }

  function meterView(meter, nowMs) {
    var usedPct = Math.round(clamp01(meter.used) * 100);
    var footer = "";
    var progressPct = null;
    var windowSec = meter.window_seconds;
    var resetsAtMs = meter.resetsAtMs;
    if (typeof windowSec === "number" && isFinite(windowSec) && windowSec > 0 && typeof resetsAtMs === "number" && isFinite(resetsAtMs)) {
      var progress = clamp01(1 - (resetsAtMs - nowMs) / (meter.window_seconds * 1000));
      progressPct = Math.round(progress * 100);
      if (nowMs >= resetsAtMs) {
        footer = METER_LABEL_RESET;
      } else if (windowSec >= 86400) {
        footer = METER_LABEL_PROGRESS + " " + progressPct + "%";
        var resetDate = new Date(resetsAtMs);
        footer += "  " + (resetDate.getMonth() + 1) + "/" + resetDate.getDate() + "(" + METER_WD[resetDate.getDay()] + ") ";
        var hh = resetDate.getHours();
        var mm = resetDate.getMinutes();
        footer += (hh < 10 ? "0" : "") + hh + ":" + (mm < 10 ? "0" : "") + mm;
      } else {
        var remainSec = Math.max(0, Math.floor((resetsAtMs - nowMs) / 1000));
        var rh = Math.floor(remainSec / 3600);
        var rm = Math.floor((remainSec % 3600) / 60);
        footer = METER_LABEL_REMAIN + " " + rh + "h" + rm + "m";
      }
    }
    return { usedPct: usedPct, progressPct: progressPct, footer: footer, used: clamp01(meter.used), progress: progressPct === null ? null : progress };
  }

  function validateHeaderMetersPayload(data) {
    if (!data || typeof data !== "object" || !Array.isArray(data.groups)) { return null; }
    var groups = [];
    for (var gi = 0; gi < data.groups.length; gi++) {
      var group = data.groups[gi];
      if (!group || typeof group !== "object" || typeof group.name !== "string" || !Array.isArray(group.meters)) { return null; }
      var meters = [];
      for (var mi = 0; mi < group.meters.length; mi++) {
        var meter = group.meters[mi];
        if (!meter || typeof meter !== "object" || typeof meter.name !== "string") { return null; }
        if (typeof meter.used !== "number" || !isFinite(meter.used)) { return null; }
        var entry = { name: meter.name, used: meter.used, window_seconds: null, resetsAtMs: null };
        var parsed = typeof meter.resets_at === "string" ? Date.parse(meter.resets_at) : NaN;
        if (typeof meter.window_seconds === "number" && isFinite(meter.window_seconds) && meter.window_seconds > 0 && isFinite(parsed)) {
          entry.window_seconds = meter.window_seconds;
          entry.resetsAtMs = parsed;
        }
        meters.push(entry);
      }
      groups.push({ name: group.name, meters: meters });
    }
    var fetchedAt = null;
    if (typeof data.fetched_at === "string") {
      var fetchedMs = Date.parse(data.fetched_at);
      if (isFinite(fetchedMs)) { fetchedAt = fetchedMs; }
    }
    var badges = [];
    if (Array.isArray(data.badges)) {
      for (var bi = 0; bi < data.badges.length; bi++) {
        var badge = data.badges[bi];
        if (badge && typeof badge === "object" && typeof badge.text === "string" && badge.text) {
          badges.push({ text: badge.text, title: typeof badge.title === "string" ? badge.title : "" });
        }
      }
    }
    return { fetched_at: fetchedAt, groups: groups, badges: badges };
  }

  function hideHeaderMeters() {
    headerMetersPayload = null;
    headerMetersEl.hidden = true;
    while (headerMetersEl.firstChild) { headerMetersEl.removeChild(headerMetersEl.firstChild); }
    renderHeaderBadges([]);
  }

  function renderHeaderBadges(badges) {
    while (headerBadgesEl.firstChild) { headerBadgesEl.removeChild(headerBadgesEl.firstChild); }
    for (var bi = 0; bi < badges.length; bi++) {
      var el = document.createElement("span");
      el.className = "header-badge";
      el.textContent = badges[bi].text;
      if (badges[bi].title) { el.title = badges[bi].title; }
      headerBadgesEl.appendChild(el);
    }
    headerBadgesEl.hidden = badges.length === 0;
  }

  function renderHeaderMeters(payload, nowMs) {
    renderHeaderBadges(payload.badges);
    while (headerMetersEl.firstChild) { headerMetersEl.removeChild(headerMetersEl.firstChild); }
    var title = document.createElement("div");
    title.className = "hm-title";
    var titleParts = [METER_LABEL_USAGE];
    if (payload.fetched_at !== null) {
      var ft = new Date(payload.fetched_at);
      titleParts.push(METER_LABEL_FETCHED + " " + (ft.getHours() < 10 ? "0" : "") + ft.getHours() + ":" + (ft.getMinutes() < 10 ? "0" : "") + ft.getMinutes());
    }
    titleParts.push(METER_LEGEND);
    title.textContent = titleParts.join("  ");
    headerMetersEl.appendChild(title);
    for (var gi = 0; gi < payload.groups.length; gi++) {
      var group = payload.groups[gi];
      var groupEl = document.createElement("div");
      groupEl.className = "hm-group";
      var groupName = document.createElement("div");
      groupName.className = "hm-group-name";
      groupName.textContent = group.name;
      groupEl.appendChild(groupName);
      for (var mi = 0; mi < group.meters.length; mi++) {
        var view = meterView(group.meters[mi], nowMs);
        var meterEl = document.createElement("div");
        meterEl.className = "hm-meter";
        if (view.progress !== null && view.used - view.progress >= 0.1) { meterEl.classList.add("meter-warn"); }
        var head = document.createElement("div");
        head.className = "hm-meter-head";
        var nameEl = document.createElement("span");
        nameEl.className = "meter-name";
        nameEl.textContent = group.meters[mi].name;
        var usedEl = document.createElement("span");
        usedEl.className = "hm-used";
        usedEl.textContent = view.usedPct + "%";
        head.appendChild(nameEl);
        head.appendChild(usedEl);
        meterEl.appendChild(head);
        var bar = document.createElement("div");
        bar.className = "meter-bar";
        var fill = document.createElement("div");
        fill.className = "meter-bar-fill";
        fill.style.width = view.usedPct + "%";
        bar.appendChild(fill);
        if (view.progressPct !== null) {
          var marker = document.createElement("div");
          marker.className = "meter-bar-prog";
          marker.style.left = view.progressPct + "%";
          bar.appendChild(marker);
        }
        meterEl.appendChild(bar);
        if (view.footer) {
          var foot = document.createElement("div");
          foot.className = "meter-footer";
          foot.textContent = view.footer;
          meterEl.appendChild(foot);
        }
        groupEl.appendChild(meterEl);
      }
      headerMetersEl.appendChild(groupEl);
    }
    headerMetersEl.hidden = payload.groups.length === 0;
  }

  function warnHeaderMetersOnce(msg) {
    if (headerMetersWarned) { return; }
    headerMetersWarned = true;
    console.warn(msg);
  }

  function fetchHeaderMeters() {
    if (!headerMetersUrl) { return Promise.resolve(); }
    return fetch(headerMetersUrl, { cache: "no-store" }).then(function (r) {
      if (!r.ok) {
        hideHeaderMeters();
        warnHeaderMetersOnce("header meters fetch failed");
        return;
      }
      return r.json().then(function (data) {
        var payload = validateHeaderMetersPayload(data);
        if (!payload) {
          hideHeaderMeters();
          warnHeaderMetersOnce("header meters payload invalid");
          return;
        }
        headerMetersPayload = payload;
        renderHeaderMeters(payload, Date.now());
      });
    }).catch(function () {
      hideHeaderMeters();
      warnHeaderMetersOnce("header meters fetch failed");
    });
  }

  function startHeaderMetersTimers() {
    if (headerMetersFetchTimer !== null) { return; }
    headerMetersFetchTimer = setInterval(fetchHeaderMeters, HEADER_METERS_FETCH_MS);
    headerMetersTickTimer = setInterval(function () {
      if (headerMetersPayload) { renderHeaderMeters(headerMetersPayload, Date.now()); }
    }, HEADER_METERS_TICK_MS);
  }

  function scheduleHeaderMetersFromConfig() {
    if (!headerMetersUrl) {
      hideHeaderMeters();
      return;
    }
    startHeaderMetersTimers();
    fetchHeaderMeters();
  }

  function applyConfig(c) {
    config.avatars = c.avatars || {};
    config.display_names = c.display_names || {};
    config.channels = c.channels || [];
    config.default_channel = c.default_channel || config.default_channel || "general";
    config.max_upload_bytes = c.max_upload_bytes || config.max_upload_bytes;
    config.push_enabled = !!c.push_enabled;
    config.header_meters_url = c.header_meters_url || null;
    headerMetersUrl = config.header_meters_url;
    var name = currentChannelName();
    document.title = name;
    document.getElementById("channel-name").textContent = name;
    mainComposer.input.placeholder = "Message #" + name;
    renderChannelList();
    scheduleHeaderMetersFromConfig();
  }

  function urlBase64ToUint8Array(base64String) {
    var padding = "=".repeat((4 - (base64String.length % 4)) % 4);
    var base64 = (base64String + padding).replace(/-/g, "+").replace(/_/g, "/");
    var raw = atob(base64);
    var out = new Uint8Array(raw.length);
    for (var i = 0; i < raw.length; i++) { out[i] = raw.charCodeAt(i); }
    return out;
  }

  function initServiceWorker() {
    if (!("serviceWorker" in navigator)) { return; }
    navigator.serviceWorker.register("/sw.js", { scope: "/" }).catch(function () {});
    navigator.serviceWorker.addEventListener("message", function (event) {
      var data = event.data;
      if (!data || data.type !== "open-thread" || !data.url) { return; }
      var parsed;
      try { parsed = new URL(data.url, location.origin); } catch (e) { return; }
      if (parsed.origin !== location.origin) { return; }
      var match = parsed.pathname.match(/^\/c\/([^/]+)\/t\/(.+)$/);
      if (!match) { return; }
      var urlSlug = match[1];
      var id = match[2];
      if (!id) { return; }
      if (urlSlug !== channelSlug()) {
        location.assign(parsed.pathname);
        return;
      }
      openThread(id, { push: true });
    });
  }

  function initPushUi() {
    var btn = document.getElementById("push-btn");
    var label = document.getElementById("push-label");
    var hint = document.getElementById("push-ios-hint");
    if (!config.push_enabled) {
      btn.hidden = true;
      hint.style.display = "none";
      return;
    }
    var iosNoStandalone = /iPhone|iPad|iPod/.test(navigator.userAgent || "")
      && !window.navigator.standalone
      && (!window.PushManager || !("Notification" in window));
    if (iosNoStandalone) {
      btn.hidden = true;
      hint.textContent = PUSH_IOS_HINT;
      hint.style.display = "inline";
      return;
    }
    if (!("serviceWorker" in navigator) || !("PushManager" in window) || !("Notification" in window)) {
      btn.hidden = true;
      return;
    }
    btn.hidden = false;
    hint.style.display = "none";
    var pushReady = navigator.serviceWorker.ready;
    var subscribed = false;
    var busy = false;

    function setLabel() {
      label.textContent = subscribed ? PUSH_DISABLE : PUSH_ENABLE;
      btn.title = subscribed ? PUSH_DISABLE : PUSH_ENABLE;
    }

    function refreshSubscription() {
      return pushReady.then(function (reg) {
        return reg.pushManager.getSubscription().then(function (sub) {
          subscribed = !!sub;
          setLabel();
        });
      }).catch(function () {
        subscribed = false;
        setLabel();
      });
    }

    function subscribeFlow() {
      if (busy) { return; }
      busy = true;
      return Notification.requestPermission().then(function (perm) {
        if (perm !== "granted") {
          notice(mainComposer, PUSH_DENIED);
          busy = false;
          return;
        }
        return fetch("/push/vapid-public-key").then(function (r) {
          if (!r.ok) { throw new Error("vapid"); }
          return r.json();
        }).then(function (data) {
          return pushReady.then(function (reg) {
            return reg.pushManager.subscribe({
              userVisibleOnly: true,
              applicationServerKey: urlBase64ToUint8Array(data.public_key)
            });
          });
        }).then(function (sub) {
          var json = sub.toJSON();
          return fetch("/push/subscriptions", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(json)
          }).then(function (r) {
            if (!r.ok) { throw new Error("upsert"); }
            subscribed = true;
            setLabel();
          });
        });
      }).catch(function () {
        notice(mainComposer, PUSH_FAIL);
      }).then(function () {
        busy = false;
      });
    }

    function unsubscribeFlow() {
      if (busy) { return; }
      busy = true;
      return pushReady.then(function (reg) {
        return reg.pushManager.getSubscription();
      }).then(function (sub) {
        if (!sub) {
          subscribed = false;
          setLabel();
          busy = false;
          return;
        }
        var endpoint = sub.endpoint;
        return fetch("/push/subscriptions", {
          method: "DELETE",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ endpoint: endpoint })
        }).then(function (r) {
          if (!r.ok) { throw new Error("delete"); }
          return sub.unsubscribe().then(function () {
            subscribed = false;
            setLabel();
          });
        });
      }).catch(function () {
        notice(mainComposer, PUSH_FAIL);
      }).then(function () {
        busy = false;
      });
    }

    btn.addEventListener("click", function () {
      if (subscribed) { unsubscribeFlow(); } else { subscribeFlow(); }
    });
    refreshSubscription();
  }

  initServiceWorker();

  window.addEventListener("popstate", function () {
    restoreFromPath();
    syncChannelsView();
  });

  fetch("/config").then(function (r) { return r.json(); }).catch(function () { return {}; }).then(function (c) {
    applyConfig(c);
    initPushUi();
    startActivityPoll();
    return fetch(apiPrefix() + "/messages?limit=" + PAGE).then(function (r) { return r.json(); });
  }).then(function (rows) {
    logOrder = addRoots(rows);
    backlog.more = rows.length >= PAGE;
    rebuildLog();
    scrollBottom(log);
    if (backlog.more && log.scrollHeight <= log.clientHeight) { loadOlder(); }
    var lastRow = rows.length ? rows[rows.length - 1] : null;
    if (lastRow && lastRow.ts) { markChannelRead(lastRow.ts); }
    restoreFromPath();
    syncChannelsView();
    if (!touch) { mainComposer.input.focus(); }
    var source = new EventSource(apiPrefix() + "/stream");
    ["message", "update", "status", "bookmark", "reaction"].forEach(function (kind) {
      source.addEventListener(kind, function (e) {
        var row = JSON.parse(e.data);
        if (kind === "bookmark" || kind === "reaction") {
          var base = rowsById[row.message_id];
          if (base) {
            if (row.bookmarked !== undefined) { base.bookmarked = row.bookmarked; }
            if (row.reactions !== undefined) { base.reactions = row.reactions; }
            if (row.reply_count !== undefined) { base.reply_count = row.reply_count; }
            if (row.last_reply_ts !== undefined) { base.last_reply_ts = row.last_reply_ts; }
            if (row.participants !== undefined) { base.participants = row.participants; }
            upsertRow(base);
          }
          return;
        }
        if (row.thread_ts) {
          if (panelMode === "thread" && row.thread_ts === threadTs) {
            upsertRow(row);
          }
          refreshParent(row.thread_ts);
          return;
        }
        upsertRow(row);
        if (kind === "message" && row.author !== "user") {
          fetchHeaderMeters();
        }
      });
    });
  });
})();
</script>
</body>
</html>
"""
