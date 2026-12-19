const examples = {
  zh: '你好，欢迎来到数字人试播室。输入文字，我就能直接说出来。你可以先听听我的声音，再试着换一段台词，看看说话时的口型和停顿。',
  es: 'Hola, bienvenidos al estudio. Escribe el texto que quieras y escucha el resultado en tiempo real. Puedes cambiar la velocidad y volver a intentarlo.',
}
function updateInput() {
  const text = el('script').value.trim()
  el('chars').textContent = el('script').value.length + ' / 2000'
  el('talkBtn').disabled = !!live || !/[\p{L}\p{N}]/u.test(text)
}
function tab(isText) {
  if (live) return
  if (typeof setChatTab === 'function') setChatTab(false)
  el('words').hidden = !isText
  el('sound').hidden = isText
  el('tTab').setAttribute('aria-selected', isText)
  el('aTab').setAttribute('aria-selected', !isText)
  el('statname').textContent = isText ? '点击至开口 ms' : '首帧 ms'
  el('statnow').textContent = isText ? '音频缓冲 ms' : '当前延迟 ms'
  el('lead').hidden = !isText
  el('audtime').hidden = isText
  el('timehelp').textContent = isText
    ? '首帧包括准备时间。播放由音频时钟驱动，画面和声音共用同一个序号。'
    : '从音频输入到画布绘制计时，含 120 ms 缓冲，不含设备硬件延迟。'
  for (const id of ['first', 'fps', 'ms', 'skip', 'work'])
    el(id).textContent = '—'
  updateInput()
}
el('tTab').onclick = () => tab(true)
el('aTab').onclick = () => tab(false)
el('script').oninput = updateInput
el('speed').oninput = () =>
  (el('factor').textContent = (+el('speed').value).toFixed(2) + '×')
el('sample').onclick = () => {
  el('script').value = examples[el('voice').value]
  updateInput()
}
const labials = {
  zh: '妈妈把白面包放进背包，宝宝捧着苹果，马上跑到门口。',
  es: 'Hola, buenos días. Mi mamá prepara pan para mi bebé. Vamos a probar otra vez.',
}
el('labial').onclick = () => {
  el('script').value = labials[el('voice').value]
  updateInput()
}
el('voice').onchange = () => {
  if (Object.values(labials).includes(el('script').value)) el('labial').click()
  if (
    Object.values(examples).includes(el('script').value) ||
    !el('script').value.trim()
  )
    el('sample').click()
}
el('script').onkeydown = (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === 'Enter' && !e.isComposing) {
    e.preventDefault()
    el('talkBtn').click()
  }
}
el('sample').click()
tab(true)
async function speakText(chat = null) {
  if (live) return
  const text = chat ? chat.text : el('script').value.trim()
  if (!text) return
  const t0 = performance.now(),
    elapsed = () => Math.round(performance.now() - t0)
  const cfg = {
    cadence: el('cadence').checked,
    actor: +el('actor').value,
    delay: +el('lag').value,
    voice: el('voice').value,
    speed: +el('speed').value,
    text,
    export: el('make').checked,
  }
  if (chat)
    Object.assign(cfg, {
      client: chat.client,
      phase: chat.phase,
      turn: chat.turn,
      history: chat.history,
      export: false,
      voice: el('chatVoice').value,
      speed: +el('chatSpeed').value,
    })
  const s = (live = {
    mode: chat ? 'chat' : 'talk',
    chat,
    frames: new Map(),
    work: [],
    draw: [],
    ready: [],
    recv: 0,
    delay: 40 * cfg.delay,
    dropped: 0,
    trace: {
      lag: cfg.delay,
      voice: cfg.voice,
      actor: cfg.actor,
      gaps: 0,
      chars: text.length,
    },
  })
  const trace = s.trace
  if (chat) {
    trace.turn = chat.turn
    trace.phase = chat.phase
    trace.segments = 0
  }
  disable(true)
  for (const id of [
    'first',
    'fps',
    'ms',
    'skip',
    'work',
    'elapsed',
    'ttsFirst',
  ])
    el(id).textContent = '—'
  el('exports').hidden = true
  el('notes').textContent = '正在准备语音和人物，首次加载需要一些时间。'
  state(chat ? '生成回复中' : '准备中')
  let count = 0,
    played = 0,
    last = -1,
    saved = false,
    ended = false,
    num = -1
  let pcm = new Map(),
    queued = []
  function exitIfComplete() {
    if (s !== live || !saved || !ended) return
    if (s.ws.readyState === 1) s.ws.send('played')
    trace.done = elapsed()
    el('notes').textContent =
      (num / 25).toFixed(2) +
      ' 秒 · ' +
      num +
      ' 帧' +
      (trace.gaps ? ' · 播放缓冲 ' + trace.gaps + ' 次' : '') +
      (cfg.export ? ' · 已保存到 generated 文件夹' : ' · 本次仅试播')
    s.complete = true
    finish(cfg.export ? '生成完成' : '播放完成')
  }
  // Worklet timestamps use the rendering clock. Schedule the canvas to the
  // audible playhead instead, without changing the media timestamps in the MP4.
  let lastClock = 0
  function playbackClock() {
    const c = s.ctx,
      now = c.currentTime,
      ts = c.getOutputTimestamp?.()
    const age = ts ? (performance.now() - ts.performanceTime) / 1000 : Infinity
    let play = now - Math.min(0.5, Math.max(0, c.outputLatency || 0))
    if (
      ts &&
      ts.performanceTime > 0 &&
      ts.contextTime > 0 &&
      age >= -0.02 &&
      age < 0.15
    ) {
      const t = ts.contextTime + age
      if (now - t < 0.5 && t <= now + 0.02) play = Math.min(t, now)
    }
    lastClock = Math.max(lastClock, play)
    return lastClock
  }
  function draw() {
    if (live !== s) return
    const t = playbackClock()
    while (queued.length && queued[0].t <= t + 0.002) {
      const ev = queued.shift(),
        i = ev.seq
      const f = s.frames.get(i)
      if (!f) continue
      if (queued.length && queued[0].t <= t) {
        s.dropped++
        f.close()
        s.frames.delete(i)
        continue
      }
      if (chat && !s.draw.length) showSpeaker(s)
      ctx2d.drawImage(f, 0, 0)
      f.close()
      s.frames.delete(i)
      const dt = elapsed()
      if (!s.draw.length) {
        el('first').textContent = dt
        trace.firstDraw = dt
        trace.outputDelayMs = Math.round(1000 * (s.ctx.currentTime - t))
      }
      last = i
      s.draw.push([i, dt, Math.round((t - ev.t) * 1000)])
      let j = Math.max(0, s.draw.length - 51)
      if (s.draw.length > 1)
        el('fps').textContent = (
          ((s.draw.length - 1 - j) * 1000) /
          Math.max(dt - s.draw[j][1], 1)
        ).toFixed(1)
      el('ms').textContent = Math.max(0, count - played) * 40
      el('elapsed').textContent = ((i + 1) / 25).toFixed(1) + ' s'
      el('skip').textContent = s.dropped
      el('bar').style.width = ev.level + '%'
    }
    s.raf = requestAnimationFrame(draw)
  }
  try {
    const c = (s.ctx = new AudioContext({
      sampleRate: 22050,
      latencyHint: 'interactive',
    }))
    await c.resume()
    if (live !== s) return
    await c.audioWorklet.addModule('/voice.js')
    if (live !== s) return
    const node = (s.node = new AudioWorkletNode(c, 'speech-player', {
      numberOfInputs: 0,
      numberOfOutputs: 1,
      outputChannelCount: [1],
    }))
    const gain = (s.gain = c.createGain())
    node.connect(gain).connect(c.destination)
    const ws = (s.ws = new WebSocket(
      'ws://' +
        location.hostname +
        ':' +
        (+location.port + 1) +
        (chat ? '/chat' : '/talk'),
    ))
    ws.binaryType = 'arraybuffer'
    ws.onopen = () => {
      if (live === s) ws.send(JSON.stringify(cfg))
      else ws.close()
    }
    ws.onclose = (e) => {
      if (live === s) finish(e.reason || '连接中断，请重新启动试播服务')
    }
    const levels = new Map()
    node.port.onmessage = (e) => {
      if (live !== s) return
      const m = e.data
      if (m.done) {
        trace.audioFrames = m.frames
        if (!saved && !chat) state('正在封装文件')
        const until = performance.now() + 850
        const drain = () => {
          if (s !== live) return
          if (
            (queued.length || playbackClock() < m.endTime) &&
            performance.now() < until
          ) {
            s.timer = setTimeout(drain, 12)
            return
          }
          ended = true
          exitIfComplete()
        }
        s.timer = setTimeout(drain, 65)
        return
      }
      if (m.gap) {
        trace.gaps++
        state('正在缓冲')
        return
      }
      if (m.seq === 0) {
        trace.firstPlay = elapsed()
        el('notes').textContent = cfg.export
          ? '边合成边播放，完整播放后可下载 MP4 和 WAV。'
          : '仅试播，不保存文件。'
      }
      if (m.seq === 0 || trace.gaps)
        state(chat ? '正在说话' : '文字口播中', true)
      queued.push({ seq: m.seq, t: m.t, level: levels.get(m.seq) })
      levels.delete(m.seq)
      played = m.seq + 1
      if (ws.readyState === 1) {
        const ack = new ArrayBuffer(4)
        new DataView(ack).setUint32(0, m.seq, true)
        ws.send(ack)
      }
    }
    function release() {
      while (pcm.has(count) && s.frames.has(count)) {
        const audio = pcm.get(count)
        pcm.delete(count)
        node.port.postMessage({ seq: count, audio }, [audio.buffer])
        count++
      }
      if (count === num) {
        node.port.postMessage({ end: true })
        trace.queued = elapsed()
      }
    }
    ws.onmessage = async (e) => {
      if (s !== live) return
      try {
        if (typeof e.data === 'string') {
          const msg = JSON.parse(e.data)
          if (chat) {
            if (msg.turn !== chat.turn) return
            if (acceptChatMessage(s, msg, elapsed())) return
          }
          if (msg.state === 'loading' && !chat) state('加载人物和语音')
          if (msg.state === 'error') {
            el('notes').textContent = msg.message
            finish(msg.message)
            return
          }
          if (msg.state === 'ready') {
            s.load = elapsed()
            trace.modelReady = s.load
            el('gpu').textContent = msg.gpu.replace('NVIDIA GeForce ', '')
            if (!chat) state('合成语音')
          }
          if (msg.state === 'speech') {
            trace.firstPCM = msg.first
            el('ttsFirst').textContent = msg.first
            state('准备首帧')
          }
          if (msg.state === 'end') {
            num = msg.frames
            trace.lastFrame = elapsed()
            trace.frames = num
            trace.speechDone = msg.total
            release()
          }
          if (msg.state === 'saved') {
            saved = true
            if (msg.mp4 && msg.wav) {
              el('mp4').href = msg.mp4
              el('wav').href = msg.wav
              el('exports').hidden = false
              trace.file = msg.mp4.split('/').pop()
            }
            exitIfComplete()
          }
          return
        }
        if (!s.recv) trace.firstPacket = elapsed()
        const data = new DataView(e.data),
          i = data.getUint32(0, true),
          work = data.getFloat32(4, true)
        const a = new Int16Array(e.data, 8, 882),
          samples = new Float32Array(882)
        let sum = 0
        for (let j = 0; j < a.length; j++) {
          samples[j] = a[j] / 32768
          sum += samples[j] * samples[j]
        }
        levels.set(i, Math.min(100, Math.sqrt(sum / 882) * 640))
        pcm.set(i, samples)
        s.recv++
        s.work.push(work)
        el('work').textContent = work.toFixed(1)
        const img = await createImageBitmap(
          new Blob([new Uint8Array(e.data, 1772)], { type: 'image/jpeg' }),
        )
        if (s !== live) {
          img.close()
          return
        }
        s.frames.set(i, img)
        s.ready.push([i, elapsed()])
        release()
      } catch (e) {
        if (live === s) finish('画面解码失败 · ' + e.message)
      }
    }
    draw()
  } catch (e) {
    if (live === s) finish('无法启动文字口播 · ' + e.message)
  }
}
