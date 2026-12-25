// Output dashboard: you compose it. It opens with one EMPTY slot per kind of plot (animations,
// optimization 2D/3D, radial, samples, plus any kinds an installed plugin adds); nothing is shown until
// you choose it. Fill a slot from its own dropdown, by dragging a plot from the list on the left,
// or by selecting the slot and clicking a plot. Move slots by their header, resize by the corner
// (1-4 columns wide, 1-2 rows tall), remove with x, add any-plot tiles. Animations play in the tile
// with play / pause / step / speed and loop, once or reflect.
// What it shows is a RUN FOLDER: after a Studio run, that run's working directory; or any old run
// picked from the recent list or the folder browser. Only plot kinds found in that folder get a
// slot and a group in the list (the scan decides, see backend/runscan.py). Each folder
// keeps its own layout in this browser.
(function () {
  const KEY = 'dashboard.layout.v3:'
  const COLS = 4, MAXH = 2
  const HUES = ['amber', 'teal', 'indigo', 'magenta', 'violet', 'slate']   // the scan names one per category
  let CATS = []                                   // [{key, name, hue}] of the open folder, from the scan
  const ANY = { key: 'any', name: 'Any plot', hue: 'var(--c-slate)' }
  const catOf = k => CATS.find(c => c.key === k) ?? ANY
  const inCat = (c, f) => c.key === 'any' || f.cat === c.key
  let RUN = null                                  // the open folder (absolute path)
  // where the API lives: standalone preview (/api/...) or inside RAVEN Studio (/api/results/...)
  const API = new URLSearchParams(location.search).get('api') || '/api'
  // embedded=1: inside RAVEN Studio's Results view, whose run bar is the only run control (this page's
  // top bar is hidden by CSS) and whose theme this page follows (?theme=, then 'studio:theme' messages)
  const EMBEDDED = new URLSearchParams(location.search).get('embedded') === '1'
  const url = p => p ? `${API}/file?root=${encodeURIComponent(RUN)}&path=${encodeURIComponent(p)}` : ''
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches
  const $ = id => document.getElementById(id)
  const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]))
  let FIG = [], byId = new Map(), slots = [], history = [], selected = null, seq = 0
  const players = new Map()   // slot id -> animation player

  const defaults = () => CATS.map(c => ({ id: `s-${c.key}`, cat: c.key, plot: null, w: 1, h: 1, view: 'still' }))
  const load = () => { try { return JSON.parse(localStorage.getItem(KEY + RUN)) } catch { return null } }
  const save = () => { try { localStorage.setItem(KEY + RUN, JSON.stringify(slots)) } catch {} }
  function commit(next, msg, undoable = true) {
    if (undoable) { history.push(JSON.stringify(slots)); if (history.length > 60) history.shift() }
    slots = next; save(); render(); if (msg) toast(msg, undoable)
  }
  function undo() { const p = history.pop(); if (p) { slots = JSON.parse(p); save(); render(); toast('Undone', false) } }
  let tt
  function toast(msg, withUndo) {
    const el = $('toast'); el.innerHTML = esc(msg) + (withUndo ? '<button id="t-undo">Undo</button>' : '')
    el.classList.add('on'); $('live').textContent = msg
    if (withUndo) $('t-undo').onclick = undo
    clearTimeout(tt); tt = setTimeout(() => el.classList.remove('on'), 3000)
  }

  // ---- filling ---------------------------------------------------------------------------------
  function fill(slotId, plotId) {
    const s = slots.find(x => x.id === slotId), f = byId.get(plotId)
    if (!s || !f) return
    const view = f.kind === 'animation' ? 'anim' : f.kind === 'interactive' ? 'html' : 'still'
    commit(slots.map(x => x.id === slotId ? { ...x, plot: plotId, view, w: x.w, h: x.h } : x), `${catOf(s.cat).name}: ${f.label}`)
    select(slotId)
  }
  const emptySlot = id => commit(slots.map(x => x.id === id ? { ...x, plot: null } : x), 'Slot emptied')
  const removeSlot = id => { if (selected === id) select(null); commit(slots.filter(x => x.id !== id), 'Tile removed') }
  function addTile() {
    const id = `s-any-${Date.now().toString(36)}${seq++}`
    commit([...slots, { id, cat: 'any', plot: null, w: 1, h: 1, view: 'still' }], 'Tile added')
    select(id)
    requestAnimationFrame(() => document.querySelector(`.slot[data-id="${id}"]`)?.scrollIntoView({ block: 'nearest', behavior: reduce ? 'auto' : 'smooth' }))
  }

  // ---- plot list --------------------------------------------------------------------------------
  const folded = new Set()
  function renderList() {
    const q = $('filter').value.trim().toLowerCase()
    const used = new Set(slots.map(s => s.plot).filter(Boolean))
    const match = f => !q || `${f.label} ${f.plot} ${f.subType} ${f.quantity ?? ''} ${f.cycle ?? ''} ${f.view ?? ''}`.toLowerCase().includes(q)
    let html = ''
    for (const g of CATS) {
      const items = FIG.filter(f => f.cat === g.key && match(f))
      if (!items.length) continue
      const isFolded = folded.has(g.name) && !q
      html += `<div class="pgroup${isFolded ? ' folded' : ''}" data-g="${esc(g.name)}">
        <button class="gh" aria-expanded="${!isFolded}"><svg class="chev" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" aria-hidden="true"><path d="m6 9 6 6 6-6"/></svg>
          <span class="dot" style="background:${g.hue}"></span>${esc(g.name)}<span class="n">${items.length}</span></button>
        <div class="items">${items.map(f => `<button class="pitem${used.has(f.id) ? ' used' : ''}" data-plot="${esc(f.id)}" title="${esc(f.doc)}">
          ${f.thumb ? `<img src="${esc(f.thumb)}" alt="" loading="lazy" draggable="false">` : '<img alt="" style="visibility:hidden">'}<span class="tx"><span class="l">${esc(f.label)}</span><span class="s">${esc(f.plot)}</span></span>
          ${used.has(f.id) ? '<span class="tag">shown</span>' : f.kind === 'animation' ? '<span class="tag">anim</span>' : f.html ? '<span class="tag">3D</span>' : ''}</button>`).join('')}</div></div>`
    }
    $('plist').innerHTML = html || (FIG.length ? `<div class="none">No plot matches "${esc(q)}".</div>` : `<div class="none">${RUN ? 'This folder has no figures (.png, .gif, .html).' : 'Open a run to list its plots.'}</div>`)
    $('pfoot').textContent = `${used.size} of ${FIG.length} plots on the dashboard`
    for (const g of $('plist').querySelectorAll('.pgroup')) g.querySelector('.gh').onclick = () => { folded.has(g.dataset.g) ? folded.delete(g.dataset.g) : folded.add(g.dataset.g); renderList() }
    for (const b of $('plist').querySelectorAll('.pitem')) wireListItem(b)
  }
  function wireListItem(b) {
    const id = b.dataset.plot
    b.addEventListener('click', () => {
      if (b.dataset.dragged) { delete b.dataset.dragged; return }
      const target = selected ?? slots.find(s => !s.plot && inCat(catOf(s.cat), byId.get(id)))?.id ?? slots.find(s => !s.plot)?.id
      if (target) fill(target, id)
      else toast('Select a slot first, or press + Add tile', false)
    })
    b.addEventListener('pointerdown', e => {
      if (e.button !== 0) return
      const start = { x: e.clientX, y: e.clientY }
      let chip = null, over = null
      const move = ev => {
        if (!chip && Math.hypot(ev.clientX - start.x, ev.clientY - start.y) < 6) return
        if (!chip) {
          const f = byId.get(id)
          chip = document.createElement('div'); chip.className = 'drag-chip'
          chip.innerHTML = `${f.thumb ? `<img src="${esc(f.thumb)}" alt="">` : ''}${esc(f.label)}`
          document.body.appendChild(chip); document.body.style.cursor = 'grabbing'; document.body.classList.add('dragging')
        }
        chip.style.left = ev.clientX + 'px'; chip.style.top = ev.clientY + 'px'
        const hit = document.elementsFromPoint(ev.clientX, ev.clientY)
        const el = hit.find(n => n.classList?.contains('slot') && !n.classList.contains('newtile'))
        if (el !== over) { over?.classList.remove('over'); over = el; over?.classList.add('over') }
        // not on a tile but on the dashboard: show where a new tile would go
        const onDeck = !el && hit.some(n => n.id === 'deck' || n.classList?.contains('addslot') || n.tagName === 'MAIN')
        placeNew(onDeck ? { x: ev.clientX, y: ev.clientY, plot: byId.get(id) } : null)
        chip.classList.toggle('new', onDeck)
        chip.dataset.hint = el ? 'Show in this tile' : onDeck ? 'New tile here' : ''
      }
      const up = () => {
        window.removeEventListener('pointermove', move); window.removeEventListener('pointerup', up)
        document.body.style.cursor = ''; document.body.classList.remove('dragging')
        if (!chip) placeNew(null)
        if (chip) {
          chip.remove(); b.dataset.dragged = '1'
          if (over) { over.classList.remove('over'); fill(over.dataset.id, id) }
          else if (ghostAt != null) { const at = ghostAt; placeNew(null); addTileWith(id, at) }
          setTimeout(() => delete b.dataset.dragged, 0)
        }
      }
      window.addEventListener('pointermove', move); window.addEventListener('pointerup', up)
    })
  }


  // ---- dropping a plot on the dashboard (not on a tile) makes a new tile where it was dropped -----
  let ghost = null, ghostAt = null
  function placeNew(p) {
    const deck = $('deck')
    if (!p) { ghost?.remove(); ghost = null; ghostAt = null; return }
    const w = p.plot?.html ? 2 : 1
    if (!ghost) { ghost = document.createElement('div'); ghost.className = 'slot newtile'; ghost.innerHTML = '<div class="empty"><div><b>New tile</b>Drop to add it here</div></div>' }
    ghost.style.gridColumn = `span ${w}`
    // insert before the first tile whose box starts after the pointer (reading order)
    const tiles = [...deck.querySelectorAll('.slot:not(.newtile)')]
    let at = tiles.findIndex(n => { const r = n.getBoundingClientRect(); return p.y < r.top || (p.y < r.bottom && p.x < r.left + r.width / 2) })
    if (at < 0) at = tiles.length
    const ref = tiles[at] ?? $('addslot')
    if (ghost.nextSibling !== ref || !ghost.isConnected) flip(() => deck.insertBefore(ghost, ref))
    ghostAt = at
  }
  function addTileWith(plotId, at) {
    const f = byId.get(plotId); if (!f) return
    const id = `s-any-${Date.now().toString(36)}${seq++}`
    const cat = CATS.some(c => c.key === f.cat) ? f.cat : 'any'
    const view = f.kind === 'animation' ? 'anim' : f.kind === 'interactive' ? 'html' : 'still'
    const next = slots.slice(); next.splice(at, 0, { id, cat, plot: plotId, w: f.html ? 2 : 1, h: 1, view })
    commit(next, `New tile: ${f.label}`)
    select(id)
  }
  // scale interactive frames laid out at a fixed size down (or up) to their tile
  const fitObserver = new ResizeObserver(entries => { for (const e of entries) scaleFit(e.target) })
  function scaleFit(box) {
    const fr = box.querySelector('iframe'); if (!fr) return
    const w = +box.dataset.w, h = +box.dataset.h
    const k = Math.min(box.clientWidth / w, box.clientHeight / h)
    fr.style.transform = `scale(${k})`
    fr.style.left = `${(box.clientWidth - w * k) / 2}px`; fr.style.top = `${(box.clientHeight - h * k) / 2}px`
  }
  function fitFrames(el) { for (const box of el.querySelectorAll('.fit')) { fitObserver.observe(box); scaleFit(box) } }

  // ---- deck -------------------------------------------------------------------------------------
  function render() {
    for (const p of players.values()) p.stop()
    players.clear()
    const deck = $('deck')
    deck.innerHTML = slots.map(slotHTML).join('') + `<button class="addslot" id="addslot" aria-label="Add a tile for any plot"><div><span>+</span>Add tile</div></button>`
    for (const el of deck.querySelectorAll('.slot')) wireSlot(el)
    $('addslot').onclick = addTile
    $('undo').disabled = !history.length
    renderList()
    renderDetails()
  }
  function options(s) {
    const c = catOf(s.cat)
    const pool = FIG.filter(f => inCat(c, f))
    return `<option value="">${s.plot ? 'Empty this slot' : 'Choose a plot…'}</option>` + pool.map(f =>
      `<option value="${esc(f.id)}"${f.id === s.plot ? ' selected' : ''}>${esc(f.label)}${f.note ? ' · ' + esc(f.note) : ''}</option>`).join('')
  }
  function slotHTML(s) {
    const c = catOf(s.cat), f = s.plot ? byId.get(s.plot) : null
    let body
    if (!f) {
      body = `<div class="empty"><div><b>Empty</b>Pick a plot above, or drag one here from the list.</div></div>`
    } else if (s.view === 'html' && f.html) {
      // Plotly lays out at the frame's real pixel size and keeps full-size fonts, so a small frame
      // gives a tiny plot under huge text. Lay it out at a fixed size and scale it as one picture.
      body = `<div class="fit" data-w="1100" data-h="780"><iframe src="${esc(f.html)}" title="${esc(f.label)} (interactive)" loading="lazy" width="1100" height="780"></iframe></div>`
    } else {
      body = f.stillUrl || f.frameSet
        ? `<img src="${esc(f.frameSet && s.view === 'anim' ? f.frameSet.frames[0] : f.stillUrl ?? f.frameSet.frames[0])}" alt="${esc(f.label)}" decoding="async" draggable="false">`
        : `<div class="empty"><div><b>Interactive only</b>This plot was written as HTML. Choose Interactive 3D below.</div></div>`
    }
    const views = f && (f.frameSet || f.html) ? `<div class="views" role="group" aria-label="Show as">
        ${f.frameSet ? `<button data-view="anim" aria-pressed="${s.view === 'anim'}">Animation</button>` : ''}
        ${f.stillUrl ? `<button data-view="still" aria-pressed="${s.view === 'still'}">Still</button>` : ''}
        ${f.html ? `<button data-view="html" aria-pressed="${s.view === 'html'}">Interactive 3D</button>` : ''}</div>` : ''
    const player = f?.frameSet && s.view === 'anim' ? `<div class="player">
        <button class="tb" data-p="rew" aria-label="Rewind" title="Rewind"><svg width="13" height="13" viewBox="0 0 24 24" fill="currentColor"><path d="M6 5h2v14H6zM20 5v14L9 12z"/></svg></button>
        <button class="tb" data-p="back" aria-label="Previous frame" title="Previous frame"><svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4"><path d="m15 18-6-6 6-6"/></svg></button>
        <button class="tb on" data-p="play" aria-label="Pause" title="Play / pause"><svg width="13" height="13" viewBox="0 0 24 24" fill="currentColor"><path d="M7 5h4v14H7zM13 5h4v14h-4z"/></svg></button>
        <button class="tb" data-p="fwd" aria-label="Next frame" title="Next frame"><svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4"><path d="m9 18 6-6-6-6"/></svg></button>
        <input type="range" min="0" max="${f.frameSet.frames.length - 1}" value="0" aria-label="Frame">
        <span class="fr">1/${f.frameSet.frames.length}</span><span class="gap"></span>
        <select data-p="mode" aria-label="Playback"><option value="loop">Loop</option><option value="once">Once</option><option value="reflect">Reflect</option></select>
        <button class="tb" data-p="speed" aria-label="Speed 1×" title="Speed" style="width:auto;padding:0 6px;font:11.5px var(--code)">1×</button></div>` : ''
    // view switch (animation / still / interactive) always available; the player sits under it when animating
    const foot = player || views ? `<div class="sfoot"><div style="width:100%">${views}${player}</div></div>` : ''
    return `<div class="slot${f ? ' filled' : ''}${selected === s.id ? ' selected' : ''}" role="listitem" tabindex="0" data-id="${esc(s.id)}"
        style="--hue:${c.hue};grid-column:span ${s.w};grid-row:span ${s.h}" aria-label="${esc(c.name)} slot, ${f ? esc(f.label) : 'empty'}, ${s.w} by ${s.h}">
      <div class="shead"><span class="name"><span class="dot"></span>${esc(c.name)}</span>
        <span class="acts">${f?.html ? `<a class="tb" data-a="html" href="${esc(f.html)}" target="_blank" rel="noreferrer" title="Open the interactive HTML in a new tab" aria-label="Open ${esc(f.label)} as interactive HTML in a new tab"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M14 4h6v6M20 4l-9 9M18 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h5"/></svg></a>` : ''}
        <button class="tb${s.w >= 2 ? ' on' : ''}" data-a="wide" title="${s.w >= 2 ? 'One tile wide' : 'Two tiles wide'}" aria-label="${s.w >= 2 ? 'Make one tile wide' : 'Make two tiles wide'}" aria-pressed="${s.w >= 2}"><svg width="15" height="14" viewBox="0 0 26 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="2" y="5" width="9" height="14" rx="2"/><rect x="15" y="5" width="9" height="14" rx="2" ${s.w >= 2 ? 'fill="currentColor" fill-opacity=".25"' : ''}/></svg></button>
        ${f ? `<button class="tb" data-a="open" title="Open large" aria-label="Open ${esc(f.label)}"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M15 3h6v6M9 21H3v-6M21 3l-7 7M3 21l7-7"/></svg></button>` : ''}
        <button class="tb x" data-a="remove" title="Remove tile" aria-label="Remove this tile"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M18 6 6 18M6 6l12 12"/></svg></button></span>
        <select aria-label="Plot for ${esc(c.name)}">${options(s)}</select></div>
      <div class="sbody">${body}</div>${foot}
      <span class="size">${s.w} × ${s.h}</span><div class="grow" aria-hidden="true"></div></div>`
  }
  function wireSlot(el) {
    const id = el.dataset.id, s = slots.find(x => x.id === id)
    const sel = el.querySelector('.shead select')
    sel.onchange = () => sel.value ? fill(id, sel.value) : emptySlot(id)
    sel.onpointerdown = e => e.stopPropagation()
    el.querySelector('[data-a="remove"]').onclick = e => { e.stopPropagation(); removeSlot(id) }
    el.querySelector('[data-a="open"]')?.addEventListener('click', e => { e.stopPropagation(); openViewer(s) })
    el.querySelector('[data-a="html"]')?.addEventListener('click', e => e.stopPropagation())
    el.querySelector('[data-a="html"]')?.addEventListener('pointerdown', e => e.stopPropagation())
    el.querySelector('[data-a="wide"]').onclick = e => { e.stopPropagation(); const w = s.w >= 2 ? 1 : 2; commit(slots.map(x => x.id === id ? { ...x, w } : x), w === 2 ? 'Two tiles wide' : 'One tile wide') }
    fitFrames(el)
    el.addEventListener('click', e => { if (!e.target.closest('select, button, input')) select(id) })
    el.querySelector('.sbody').addEventListener('dblclick', () => s.plot && openViewer(s))
    el.querySelector('.shead').addEventListener('pointerdown', e => { if (!e.target.closest('select, button')) startMove(e, el) })
    el.querySelector('.grow').addEventListener('pointerdown', e => startResize(e, el))
    el.onkeydown = e => keys(e, id)
    for (const b of el.querySelectorAll('.views button')) b.onclick = e => { e.stopPropagation(); commit(slots.map(x => x.id === id ? { ...x, view: b.dataset.view } : x), null, false) }
    const pl = el.querySelector('.player')
    if (pl) players.set(id, player(el, byId.get(s.plot)))
  }
  function select(id) {
    selected = id
    for (const el of document.querySelectorAll('.slot')) el.classList.toggle('selected', el.dataset.id === id)
    renderDetails()
  }

  // ---- animation player (frames pre-extracted, so play/pause/step/scrub are instant) -------------
  function player(el, f) {
    const img = el.querySelector('.sbody img'), range = el.querySelector('.player input[type=range]')
    const fr = el.querySelector('.player .fr'), playBtn = el.querySelector('[data-p="play"]')
    const frames = f.frameSet.frames, dur = f.frameSet.durations
    for (const src of frames) { const i = new Image(); i.src = src }   // warm the cache: smooth first loop
    let i = 0, dir = 1, timer = null, speed = 1, mode = 'loop'
    const show = n => { i = n; img.src = frames[i]; range.value = i; fr.textContent = `${i + 1}/${frames.length}` }
    const setPlaying = on => {
      playBtn.classList.toggle('on', on); playBtn.setAttribute('aria-label', on ? 'Pause' : 'Play')
      playBtn.innerHTML = on ? '<svg width="13" height="13" viewBox="0 0 24 24" fill="currentColor"><path d="M7 5h4v14H7zM13 5h4v14h-4z"/></svg>'
                             : '<svg width="13" height="13" viewBox="0 0 24 24" fill="currentColor"><path d="M7 4v16l13-8z"/></svg>'
    }
    const tick = () => {
      let n = i + dir
      if (n >= frames.length || n < 0) {
        if (mode === 'once') { stop(); return }
        if (mode === 'reflect') { dir = -dir; n = i + dir } else n = 0
      }
      show(n)
      timer = setTimeout(tick, dur[i] / speed)
    }
    const play = () => { if (timer) return; if (mode === 'once' && i === frames.length - 1) show(0); setPlaying(true); timer = setTimeout(tick, dur[i] / speed) }
    const stop = () => { clearTimeout(timer); timer = null; setPlaying(false) }
    playBtn.onclick = e => { e.stopPropagation(); timer ? stop() : play() }
    el.querySelector('[data-p="rew"]').onclick = e => { e.stopPropagation(); dir = 1; show(0) }
    el.querySelector('[data-p="back"]').onclick = e => { e.stopPropagation(); stop(); show((i - 1 + frames.length) % frames.length) }
    el.querySelector('[data-p="fwd"]').onclick = e => { e.stopPropagation(); stop(); show((i + 1) % frames.length) }
    range.oninput = () => { stop(); show(+range.value) }
    range.onpointerdown = e => e.stopPropagation()
    el.querySelector('[data-p="mode"]').onchange = e => { mode = e.target.value; dir = 1 }
    const speeds = [0.5, 1, 2, 4], sp = el.querySelector('[data-p="speed"]')
    sp.onclick = e => { e.stopPropagation(); speed = speeds[(speeds.indexOf(speed) + 1) % speeds.length]; sp.textContent = `${speed}×`; sp.setAttribute('aria-label', `Speed ${speed}×`) }
    for (const s of el.querySelectorAll('.player select')) s.onpointerdown = e => e.stopPropagation()
    show(0)
    if (reduce) setPlaying(false); else play()
    return { stop }
  }

  // ---- move by the header (others reflow live), resize by the corner -----------------------------
  function flip(mutate) {
    const els = [...document.querySelectorAll('#deck .slot, #deck .addslot')]
    const before = new Map(els.map(e => [e, e.getBoundingClientRect()]))
    mutate()
    if (reduce) return
    for (const e of els) {
      if (e.classList.contains('lifted')) continue
      const a = before.get(e), b = e.getBoundingClientRect()
      if (a.left !== b.left || a.top !== b.top) e.animate([{ transform: `translate(${a.left - b.left}px, ${a.top - b.top}px)` }, { transform: 'none' }], { duration: 220, easing: 'cubic-bezier(.2,.8,.2,1)' })
    }
  }
  function startMove(e, el) {
    if (e.button !== 0) return
    e.preventDefault(); document.body.classList.add('dragging')
    const deck = $('deck'), rect = el.getBoundingClientRect(), off = { x: e.clientX - rect.left, y: e.clientY - rect.top }
    let ghost = null, moved = false
    const move = ev => {
      if (!moved) {
        if (Math.hypot(ev.clientX - e.clientX, ev.clientY - e.clientY) < 5) return
        moved = true
        ghost = el.cloneNode(false); ghost.className = 'slot ghost'; ghost.removeAttribute('tabindex'); ghost.style.cssText = el.style.cssText
        el.after(ghost); el.classList.add('lifted')
        Object.assign(el.style, { position: 'fixed', left: rect.left + 'px', top: rect.top + 'px', width: rect.width + 'px', height: rect.height + 'px', margin: 0 })
      }
      el.style.left = ev.clientX - off.x + 'px'; el.style.top = ev.clientY - off.y + 'px'
      el.style.transform = 'rotate(-0.8deg) scale(1.015)'
      const under = document.elementsFromPoint(ev.clientX, ev.clientY).find(n => n.classList?.contains('slot') && n !== el && n !== ghost)
      if (under) {
        const r = under.getBoundingClientRect(), ref = ev.clientX > r.left + r.width / 2 ? under.nextSibling : under
        if (ref !== ghost && ref !== ghost.nextSibling) flip(() => deck.insertBefore(ghost, ref))
      }
    }
    const up = () => {
      window.removeEventListener('pointermove', move); window.removeEventListener('pointerup', up)
      document.body.classList.remove('dragging')
      if (!moved) { select(el.dataset.id); return }
      const order = [...deck.children].filter(n => n.classList.contains('slot') && n !== el).map(n => n === ghost ? el.dataset.id : n.dataset.id)
      const map = new Map(slots.map(s => [s.id, s]))
      if (order.join() !== slots.map(s => s.id).join()) commit(order.map(i => map.get(i)), 'Tile moved')
      else render()
    }
    window.addEventListener('pointermove', move); window.addEventListener('pointerup', up)
  }
  function startResize(e, el) {
    e.preventDefault(); e.stopPropagation(); document.body.classList.add('dragging')
    const deck = $('deck'), cs = getComputedStyle(deck), gap = parseFloat(cs.columnGap) || 14
    const cols = cs.gridTemplateColumns.split(' ').length
    const colW = (deck.clientWidth - gap * (cols - 1)) / cols, rowH = parseFloat(cs.gridAutoRows) || 330
    const start = el.getBoundingClientRect(), s = slots.find(x => x.id === el.dataset.id)
    let w = s.w, h = s.h
    el.classList.add('resizing')
    const move = ev => {
      const nw = Math.max(1, Math.min(cols, COLS, Math.round((ev.clientX - start.left + gap) / (colW + gap))))
      const nh = Math.max(1, Math.min(MAXH, Math.round((ev.clientY - start.top + gap) / (rowH + gap))))
      if (nw !== w || nh !== h) { w = nw; h = nh; flip(() => { el.style.gridColumn = `span ${w}`; el.style.gridRow = `span ${h}` }); el.querySelector('.size').textContent = `${w} × ${h}` }
    }
    const up = () => {
      window.removeEventListener('pointermove', move); window.removeEventListener('pointerup', up)
      el.classList.remove('resizing'); document.body.classList.remove('dragging')
      if (w !== s.w || h !== s.h) commit(slots.map(x => x.id === s.id ? { ...x, w, h } : x), `Tile is ${w} wide × ${h} tall`)
      else render()
    }
    window.addEventListener('pointermove', move); window.addEventListener('pointerup', up)
  }
  function keys(e, id) {
    if (e.target !== e.currentTarget) return
    const i = slots.findIndex(s => s.id === id)
    if (e.key === 'Delete' || e.key === 'Backspace') { e.preventDefault(); removeSlot(id); return }
    if (e.key === 'Enter') { e.preventDefault(); select(id); e.currentTarget.querySelector('.shead select').focus(); return }
    if (!e.key.startsWith('Arrow')) return
    e.preventDefault()
    if (e.shiftKey) {
      const d = { ArrowRight: [1, 0], ArrowLeft: [-1, 0], ArrowDown: [0, 1], ArrowUp: [0, -1] }[e.key]
      commit(slots.map(s => s.id === id ? { ...s, w: Math.max(1, Math.min(COLS, s.w + d[0])), h: Math.max(1, Math.min(MAXH, s.h + d[1])) } : s), 'Tile resized')
    } else {
      const j = e.key === 'ArrowRight' || e.key === 'ArrowDown' ? i + 1 : i - 1
      if (j < 0 || j >= slots.length) return
      const next = slots.slice(); [next[i], next[j]] = [next[j], next[i]]
      commit(next, `Moved to position ${j + 1}`)
    }
    requestAnimationFrame(() => document.querySelector(`.slot[data-id="${CSS.escape(id)}"]`)?.focus())
  }

  // ---- details of the selected slot --------------------------------------------------------------
  function renderDetails() {
    const s = slots.find(x => x.id === selected), f = s?.plot ? byId.get(s.plot) : null, d = $('details')
    if (!f) { d.innerHTML = s ? `<div class="hintline">Choose a plot for the selected slot to see its details.</div>` : `<div class="hintline">Select a tile to see the plot's details here.</div>`; return }
    const kick = [f.family, (f.subType || 'no deck found').replace(/^[^.]+\./, ''), f.cycle, f.view].filter(Boolean).join(' · ')
    const settings = Object.entries(f.settings)
    d.innerHTML = `<div class="dh"><div><div class="k">${esc(kick)}</div><h3>${esc(f.label)}</h3><p>${esc(f.doc)}</p></div>
        <button class="icon-btn" id="d-close" aria-label="Close details"><svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M18 6 6 18M6 6l12 12"/></svg></button></div>
      <div class="db"><h4>Plot</h4><dl class="kv"><dt>name</dt><dd>${esc(f.plot)}</dd><dt>subType</dt><dd>${esc(f.subType || '-')}</dd><dt>deck</dt><dd>${esc(f.deck || 'none found next to the figures')}</dd></dl>
        ${settings.length ? `<h4>Settings</h4><dl class="kv">${settings.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v.length > 70 ? v.slice(0, 70) + '…' : v)}</dd>`).join('')}</dl>` : ''}
        <h4>Files</h4><div class="files">${f.files.map(p => `<a href="${esc(url(p))}" target="_blank" rel="noreferrer">${esc(p)}</a>`).join('')}</div></div>`
    $('d-close').onclick = () => select(null)
  }
  function openViewer(s) {
    const f = byId.get(s.plot); if (!f) return
    $('vbar').innerHTML = `<h3>${esc(f.label)}</h3><small>${esc(f.plot)}</small><span class="sp"></span>${f.html ? `<a class="btn" href="${esc(f.html)}" target="_blank" rel="noreferrer">Open HTML in new tab</a>` : ''}
      <button class="icon-btn" id="v-close" aria-label="Close"><svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M18 6 6 18M6 6l12 12"/></svg></button>`
    $('vstage').innerHTML = s.view === 'html' && f.html ? `<iframe src="${esc(f.html)}" title="${esc(f.label)}"></iframe>`
      : `<img src="${esc(s.view === 'anim' && f.kind === 'animation' ? f.primaryUrl : f.stillUrl ?? f.primaryUrl)}" alt="${esc(f.label)}">`
    $('v-close').onclick = () => $('viewer').close()
    $('viewer').showModal()
  }
  $('viewer').addEventListener('close', () => { $('vstage').innerHTML = '' })
  $('viewer').addEventListener('click', e => { if (e.target === $('viewer')) $('viewer').close() })

  // ---- toolbar, theme, boot -----------------------------------------------------------------------
  $('undo').onclick = undo
  $('clear').onclick = () => commit(slots.map(s => ({ ...s, plot: null })), 'All slots emptied')
  $('reset').onclick = () => { select(null); commit(defaults(), 'Layout reset') }
  $('add').onclick = addTile
  $('filter').oninput = renderList
  document.addEventListener('keydown', e => {
    if ((e.metaKey || e.ctrlKey) && e.key === 'z' && !e.target.closest('input, select')) { e.preventDefault(); undo() }
    if (e.key === '/' && !e.target.closest('input, select')) { e.preventDefault(); $('filter').focus() }
    if (e.key === 'Escape' && !$('viewer').open) select(null)
  })
  const setTheme = th => { document.documentElement.dataset.theme = th; try { localStorage.setItem('dashboard.theme', th) } catch {} }
  if (EMBEDDED) {
    // Studio's theme, not this page's stored choice (which stays for the page opened on its own)
    const follow = th => { if (th === 'light' || th === 'dark') document.documentElement.dataset.theme = th }
    follow(new URLSearchParams(location.search).get('theme') || (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'))
    window.addEventListener('message', e => { if (e.source === window.parent && e.data?.type === 'studio:theme') follow(e.data.theme) })
  } else {
    setTheme((() => { try { return localStorage.getItem('dashboard.theme') } catch { return null } })() || (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'))
  }
  $('theme').onclick = () => setTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark')

  // ---- runs: open a folder, recent runs, folder browser -------------------------------------------
  function adapt(f) {
    return { ...f,
      thumb: url(f.thumb), stillUrl: f.still ? url(f.still) : null, primaryUrl: url(f.primary), html: f.html ? url(f.html) : null,
      frameSet: f.frames ? { frames: f.frames.map(url), durations: f.durations } : null }
  }
  async function openRun(path, { quiet } = {}) {
    $('rp-name').textContent = 'Opening…'; $('rp-path').textContent = path
    $('deck').innerHTML = `<div class="welcome"><div><b>Reading the run folder</b>Finding its figures and making previews. The first time can take a few seconds.</div></div>`
    let r
    try { r = await (await fetch(`${API}/scan?path=${encodeURIComponent(path)}`)).json() } catch (e) { r = { error: String(e) } }
    if (r.detail && !r.error) r.error = r.detail   // a FastAPI error answer (a file, not a folder)
    if (r.error) { toast(`Could not open ${path}: ${r.error}`, false); renderWelcome(); return }
    // a working directory RAVEN has not written yet: nothing to show, quietly
    if (r.exists === false) { renderWelcome(); $('rp-name').textContent = 'Not written yet'; $('rp-path').textContent = r.folder; return }
    RUN = r.folder
    CATS = r.categories.map(c => ({ key: c.key, name: c.name, hue: `var(--c-${HUES.includes(c.hue) ? c.hue : 'slate'})` }))
    FIG = r.figures.map(adapt); byId = new Map(FIG.map(f => [f.id, f]))
    const saved = load()
    slots = Array.isArray(saved) && saved.length
      ? saved.filter(s => s.cat === 'any' || CATS.some(c => c.key === s.cat)).map(s => ({ ...s, plot: s.plot && byId.has(s.plot) ? s.plot : null }))
      : defaults()
    history = []; selected = null
    const name = RUN.split('/').slice(-2).join('/')
    $('rp-name').textContent = RUN.split('/').pop(); $('rp-path').textContent = RUN
    $('pill-count').hidden = false
    $('pill-count').textContent = `${FIG.length} plot${FIG.length === 1 ? '' : 's'} · ${CATS.length} kind${CATS.length === 1 ? '' : 's'}`
    try { localStorage.setItem('dashboard.lastRun', RUN) } catch {}
    window.history.replaceState(null, '', `?run=${encodeURIComponent(RUN)}${API !== '/api' ? `&api=${encodeURIComponent(API)}` : ''}${EMBEDDED ? `&embedded=1&theme=${document.documentElement.dataset.theme}` : ''}`)
    render()
    try { window.parent?.postMessage({ type: 'dashboard:run', run: RUN, plots: FIG.length, kinds: CATS.length }, '*') } catch {}
    if (!quiet) toast(`${name}: ${FIG.length} plots, ${CATS.map(c => c.name).join(', ') || 'none'}`, false)
  }
  function renderWelcome() {
    RUN = null; FIG = []; CATS = []; slots = []
    $('rp-name').textContent = 'No run open'; $('rp-path').textContent = ''; $('pill-count').hidden = true
    $('deck').innerHTML = `<div class="welcome"><div><b>Open a run to build its dashboard</b>After a run in RAVEN Studio its folder opens here by itself. To look at an older run, pick it from the recent runs or browse to its folder.
      <div class="row"><button class="btn" id="w-recent">Recent runs</button><button class="btn primary" id="w-browse">Browse…</button></div></div></div>`
    $('w-recent').onclick = () => $('runpick').click(); $('w-browse').onclick = openBrowser
    renderList(); renderDetails()
  }

  // recent runs menu
  let menu = null
  $('runpick').onclick = async () => {
    if (menu) { menu.remove(); menu = null; $('runpick').setAttribute('aria-expanded', 'false'); return }
    const r = await (await fetch(`${API}/runs`)).json()
    const b = $('runpick').getBoundingClientRect()
    menu = document.createElement('div'); menu.className = 'menu'; menu.setAttribute('role', 'listbox')
    menu.style.left = b.left + 'px'; menu.style.top = b.bottom + 6 + 'px'
    const when = t => { const d = (Date.now() / 1000 - t) / 60; return d < 60 ? `${Math.round(d)} min ago` : d < 1440 ? `${Math.round(d / 60)} h ago` : `${Math.round(d / 1440)} d ago` }
    menu.innerHTML = `<h4>Recent runs</h4>` + (r.runs.length ? r.runs.map(x => `<button role="option" data-path="${esc(x.path)}" aria-selected="${x.path === RUN}">
        <span class="tx"><span class="mn">${esc(x.name)}</span><span class="mp">${esc(x.path)}</span></span><span class="mc">${x.figures} file${x.figures === 1 ? '' : 's'} · ${when(x.modified)}</span></button>`).join('')
      : `<div class="empty-note">No runs with figures yet. Use Browse to open any folder.</div>`) +
      `<h4>Elsewhere</h4><button data-browse="1"><span class="tx"><span class="mn">Browse to a folder…</span></span></button>`
    document.body.appendChild(menu); $('runpick').setAttribute('aria-expanded', 'true')
    menu.onclick = e => {
      const btn = e.target.closest('button'); if (!btn) return
      menu.remove(); menu = null; $('runpick').setAttribute('aria-expanded', 'false')
      btn.dataset.browse ? openBrowser() : openRun(btn.dataset.path)
    }
  }
  document.addEventListener('pointerdown', e => { if (menu && !e.target.closest('.menu, #runpick')) { menu.remove(); menu = null; $('runpick').setAttribute('aria-expanded', 'false') } })

  // folder browser
  let brPath = ''
  async function browseTo(path) {
    const r = await (await fetch(`${API}/dirs?path=${encodeURIComponent(path)}`)).json()
    if (r.error) { toast(r.error, false); return }
    brPath = r.path; $('br-input').value = r.path
    $('br-up').disabled = !r.parent; $('br-up').onclick = () => r.parent && browseTo(r.parent)
    $('br-list').innerHTML = r.dirs.length ? r.dirs.map(d => `<button data-path="${esc(d.path)}"><svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/></svg>${esc(d.name)}${d.figures ? `<span class="fc">${d.figures} figure${d.figures === 1 ? '' : 's'}</span>` : ''}</button>`).join('')
      : `<div class="empty-note" style="padding:14px;color:var(--ink-2)">No folders inside.</div>`
    for (const b of $('br-list').querySelectorAll('button')) { b.onclick = () => browseTo(b.dataset.path); b.ondblclick = () => { $('browser').close(); openRun(b.dataset.path) } }
    $('br-here').textContent = r.figures ? `${r.figures} figure${r.figures === 1 ? '' : 's'} in this folder` : 'No figures directly in this folder'
    $('br-open').disabled = !r.figures
  }
  function openBrowser() { $('browser').showModal(); browseTo(RUN ? RUN.split('/').slice(0, -1).join('/') : '') }
  $('browse').onclick = openBrowser
  $('br-go').onclick = () => browseTo($('br-input').value.trim())
  $('br-input').onkeydown = e => { if (e.key === 'Enter') browseTo($('br-input').value.trim()) }
  $('br-cancel').onclick = () => $('browser').close()
  $('br-open').onclick = () => { $('browser').close(); openRun(brPath) }

  // boot: a run passed by Studio (?run= or the server's start run), else the last one opened
  ;(async () => {
    const asked = new URLSearchParams(location.search).get('run')
    let start = asked
    if (!start && API === '/api') { try { start = (await (await fetch('/api/start')).json()).run } catch {} }
    if (!start) { try { start = localStorage.getItem('dashboard.lastRun') } catch {} }
    if (start) openRun(start, { quiet: true }); else renderWelcome()
  })()
})()
