'use strict'
const clientId = crypto.randomUUID(),
  memory = [],
  idleClip = el('idleClip'),
  composer = el('chatInput')
let currentTurn = 0,
  inChat = false,
  composing = false
function revealIdle() {
  if (!inChat || live?.draw.length || idleClip.seeking) return
  idleClip.classList.add('visible')
  if (!live && !document.hidden) idleClip.play().catch(() => {})
}
idleClip.addEventListener('seeked', revealIdle)
function standby(s) {
  if (!inChat || live) return
  const src = '/idle' + el('actor').value + '.mp4'
  if (idleClip.getAttribute('src') !== src) {
    idleClip.src = src
    idleClip.muted = true
    if (pic.complete && pic.naturalWidth) ctx2d.drawImage(pic, 0, 0)
  } else if (
    s?.chat &&
    s.draw.length &&
    Number.isFinite(idleClip.duration) &&
    idleClip.duration > 0
  ) {
    // Return at the last displayed body pose even when an utterance was cut off.
    const frame = s.chat.phase + s.draw[s.draw.length - 1][0]
    idleClip.currentTime = ((frame + 0.25) / 25) % idleClip.duration
  }
  revealIdle()
  state('IDLE · 待机')
  el('elapsed').textContent = 'IDLE'
}
function setChatTab(on) {
  if (live) return
  inChat = on
  el('chatTab').setAttribute('aria-selected', String(on))
  el('chatPane').hidden = !on
  if (!on) {
    idleClip.classList.remove('visible')
    idleClip.pause()
    state('等待输入')
    el('elapsed').textContent = '待机'
    if (pic.complete && pic.naturalWidth) ctx2d.drawImage(pic, 0, 0)
    return
  }
  for (const id of ['tTab', 'aTab'])
    el(id).setAttribute('aria-selected', 'false')
  for (const id of ['words', 'sound', 'audtime']) el(id).hidden = true
  el('lead').hidden = false
  el('statname').textContent = '发出至开口 ms'
  el('statnow').textContent = '音频缓冲 ms'
  el('timehelp').textContent = '只记住本页最近五轮已播完的对话，刷新后清空。'
  for (const id of ['first', 'fps', 'ms', 'skip', 'work', 'ttsFirst'])
    el(id).textContent = '—'
  standby()
  syncComposer()
}
function syncComposer() {
  const busy = live?.mode === 'chat'
  el('sendChat').disabled = !composer.value.trim()
  el('sendChat').textContent = busy ? '打断并发送 ↑' : '发送 ↑'
  el('chatHint').textContent = busy
    ? '发送新消息会停止当前回复'
    : 'Shift + Enter 换行'
}
function scrollChat() {
  const t = el('chatThread')
  t.scrollTop = t.scrollHeight
}
function bubble(role, content) {
  const t = document.createElement('div')
  t.className = 'bubble ' + role
  t.textContent = content
  el('chatThread').append(t)
  return t
}
function submitChat() {
  const text = composer.value.trim()
  if (!text || !inChat || composing || (live && live.mode !== 'chat')) return
  if (live) finish('已打断')
  const turn = ++currentTurn
  el('emptyChat').hidden = true
  bubble('ask', text)
  const reply = bubble('reply busy', '正在组织回复…')
  idleClip.pause()
  const phase = Math.floor(idleClip.currentTime * 25)
  const req = {
    turn,
    phase,
    client: clientId,
    text,
    history: memory.map((row) => row.slice()),
    reply,
    answer: '',
  }
  composer.value = ''
  el('chatProgress').textContent = '请求中'
  scrollChat()
  speakText(req)
  syncComposer()
  composer.focus({ preventScroll: true })
}
function acceptChatMessage(s, m, ms) {
  if (s !== live || s.chat.turn !== currentTurn) return true
  const a = s.chat
  if (m.state === 'accepted') {
    s.trace.accepted = ms
    return true
  }
  if (m.state === 'delta') {
    if (!a.answer) {
      a.reply.classList.remove('busy')
      a.reply.textContent = ''
      s.trace.firstToken = ms
      el('chatProgress').textContent = '生成中'
    }
    a.answer += m.text
    a.reply.textContent = a.answer
    scrollChat()
    return true
  }
  if (m.state === 'text_end') {
    s.trace.textDone = ms
    s.trace.totalSegments = m.segments
    el('chatProgress').textContent = '回复共 ' + m.segments + ' 段'
    return true
  }
  if (m.state === 'segment') {
    if (m.index === 1) s.trace.firstSegment = ms
    s.trace.segments = m.index
    if (!s.trace.textDone)
      el('chatProgress').textContent = '已切分 ' + m.index + ' 段'
    return true
  }
  return false
}
function showSpeaker(s) {
  if (live !== s) return
  idleClip.classList.remove('visible')
  idleClip.pause()
}
function endChat(s, message) {
  const a = s.chat
  if (a.turn !== currentTurn) return
  if (s.complete && a.answer) {
    memory.push([a.text.slice(0, 320), a.answer.slice(0, 420)])
    if (memory.length > 5) memory.shift()
    el('chatProgress').textContent = s.trace.segments + ' 段 · 已播完'
  } else {
    if (!a.answer) a.reply.textContent = ''
    a.reply.className = 'bubble reply cut'
    const note = document.createElement('small')
    note.textContent = message || '已停止'
    a.reply.append(note)
    el('chatProgress').textContent = '已停止'
  }
  scrollChat()
  syncComposer()
  standby(s)
}
el('chatTab').onclick = () => setChatTab(true)
el('actor').addEventListener('change', standby)
el('clearChat').onclick = () => {
  if (live?.mode === 'chat') finish('已停止')
  memory.length = 0
  el('chatThread')
    .querySelectorAll('.bubble')
    .forEach((b) => b.remove())
  el('emptyChat').hidden = false
  el('chatProgress').textContent = ''
  composer.value = ''
  syncComposer()
  standby()
}
el('composer').onsubmit = (e) => {
  e.preventDefault()
  submitChat()
}
composer.oninput = syncComposer
composer.oncompositionstart = () => {
  composing = true
}
composer.oncompositionend = () => {
  composing = false
  syncComposer()
}
composer.onkeydown = (e) => {
  if (
    e.key === 'Enter' &&
    !e.shiftKey &&
    !e.isComposing &&
    e.keyCode !== 229 &&
    !composing
  ) {
    e.preventDefault()
    submitChat()
  }
}
el('chatVoice').onchange = () => {
  const es = el('chatVoice').value === 'es'
  const examples = es
    ? ['¿Por qué el cielo es azul?', 'Cuéntame un cuento corto.']
    : ['为什么天空是蓝色的？', '讲一个海边的小故事']
  el('examples')
    .querySelectorAll('button')
    .forEach((b, i) => (b.textContent = examples[i]))
}
el('examples')
  .querySelectorAll('button')
  .forEach(
    (b) =>
      (b.onclick = () => {
        composer.value = b.textContent
        submitChat()
      }),
  )
document.addEventListener('visibilitychange', () => {
  if (document.hidden) idleClip.pause()
  else standby()
})
if (document.body.dataset.default === 'chat') setChatTab(true)
else tab(document.body.dataset.default === 'text')
