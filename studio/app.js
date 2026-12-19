'use strict'
const el = (id) => document.getElementById(id)
const ctx2d = el('screen').getContext('2d', { alpha: false }),
  pic = new Image()
let live = null,
  recordUrl
pic.onload = () => {
  if (!live) ctx2d.drawImage(pic, 0, 0)
}
function previewActor() {
  if (live) return
  pic.src = '/cover' + el('actor').value + '.jpg'
  el('elapsed').textContent = '待机'
  el('exports').hidden = true
  el('download').hidden = true
  el('notes').textContent = '点击「生成并播放」试听当前人物。'
  for (const id of ['first', 'fps', 'ms', 'skip', 'work', 'ttsFirst'])
    el(id).textContent = '—'
}
el('actor').addEventListener('change', previewActor)
pic.src = '/cover' + el('actor').value + '.jpg'
function state(s, on = false) {
  el('status').textContent = s
  el('light').classList.toggle('on', on)
}
function disable(v) {
  for (const b of document.querySelectorAll('[data-lock]')) b.disabled = v
  el('fileBtn').disabled = v || !el('file').files.length
  el('stop').disabled = !v
}
function finish(msg) {
  const s = live
  if (!s) return
  if (s.mode === 'talk' || s.mode === 'chat') {
    if (msg === '已停止' || msg.includes('后台'))
      el('notes').textContent = '本次试播已停止。再次点击生成可从头播放。'
    if (s.node) {
      s.node.port.onmessage = null
      s.node.disconnect()
      s.node.port.close()
    }
    if (s.gain) {
      s.gain.gain.value = 0
      s.gain.disconnect()
    }
    if (s.mode === 'chat' && s.ws?.readyState === 1 && !s.complete)
      s.ws.send('cancel')
    if (s.trace) s.trace.message = msg
  }
  live = null
  if (s.rec && s.rec.state !== 'inactive') s.rec.stop()
  clearTimeout(s.timer)
  cancelAnimationFrame(s.raf)
  if (s.stream) s.stream.getTracks().forEach((t) => t.stop())
  if (s.ws) s.ws.close()
  if (s.ctx) s.ctx.close().catch(() => {})
  for (const frame of s.frames.values()) frame.close()
  window.lastStats = {
    trace: s.trace,
    mode: s.mode,
    delay: s.delay,
    draw: s.draw,
    recvd: s.recv,
    drawn: s.draw.length,
    skipped: s.dropped,
    ready: s.ready,
    work: s.work,
    load: s.load,
  }
  disable(false)
  updateInput()
  state(msg)
  el('bar').style.width = 0
  if (s.mode === 'chat') endChat(s, msg)
}
function render(s) {
  if (s !== live) return
  const t = s.ctx.currentTime
  if (s.epoch !== null) {
    const due = (t - s.epoch) * 1000 - s.delay
    const limit = Math.floor(due / 40 + 0.001)
    let latest = -1
    for (const [k, frame] of s.frames) {
      if (k <= limit && k > latest) latest = k
    }
    if (latest > s.last) {
      let frame = s.frames.get(latest)
      ctx2d.drawImage(frame, 0, 0)
      if (s.capture) s.capture.requestFrame()
      for (const [k, f] of s.frames) {
        if (k <= latest) {
          f.close()
          s.frames.delete(k)
        }
      }
      s.dropped += latest - s.last - 1
      s.last = latest
      const delay = (t - s.epoch) * 1000 - latest * 40
      s.draw.push([
        latest,
        Math.round((t - s.epoch) * 1e4) / 10,
        Math.round(delay * 10) / 10,
      ])
      if (s.draw.length === 1) el('first').textContent = Math.round(delay)
      let prev = s.draw[Math.max(0, s.draw.length - 51)]
      el('fps').textContent =
        s.draw.length > 1
          ? (
              ((s.draw.length - 1 - Math.max(0, s.draw.length - 51)) * 1000) /
              Math.max(1, (t - s.epoch) * 1000 - prev[1])
            ).toFixed(1)
          : '—'
      el('skip').textContent = s.dropped
      el('elapsed').textContent = (latest / 25).toFixed(1) + ' s'
      el('ms').textContent = Math.round(delay)
    }
    if (s.packets / 2 - 1 - s.last > Math.ceil(s.delay / 40) + 20) {
      finish('画面处理落后，请关闭其他占用显卡的程序后重试')
      return
    }
  }
  s.raf = requestAnimationFrame(() => render(s))
}
function audio(s, data) {
  if (s !== live) return
  if (s.epoch === null) {
    s.epoch = data.t
    state('实时驱动中', true)
  }
  if (s.ws.readyState !== 1 || s.packets >= s.cap) return
  s.ws.send(data.pcm)
  if (s.packets++ % 3 === 0) {
    let arr = new Int16Array(data.pcm),
      sum = 0
    for (let v of arr) sum += v * v
    let amp = Math.sqrt(sum / arr.length) / 32768
    let val = Math.max(0, Math.min(1, 1 + Math.log10(amp + 0.00001) / 3.4))
    el('bar').style.width = 100 * val + '%'
  }
}
async function start(mode) {
  if (live) return
  if (mode === 'talk') return speakText()
  const lag = +el('lag').value,
    actor = +el('actor').value
  const s = (live = {
    mode,
    delay: lag * 40 + 120,
    draw: [],
    ready: [],
    work: [],
    frames: new Map(),
    last: -1,
    packets: 0,
    dropped: 0,
    epoch: null,
    recv: 0,
  })
  disable(true)
  for (let k of ['first', 'fps', 'ms', 'skip', 'work', 'elapsed'])
    el(k).textContent = '—'
  state('准备音频')
  try {
    const c = (s.ctx = new AudioContext({
      sampleRate: 48000,
      latencyHint: 'interactive',
    }))
    await c.resume()
    await c.audioWorklet.addModule('/mic.js')
    let source, buf
    if (mode === 'mic') {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          channelCount: 1,
        },
        video: false,
      })
      if (live !== s) {
        stream.getTracks().forEach((t) => t.stop())
        return
      }
      s.stream = stream
      source = c.createMediaStreamSource(stream)
      stream.getTracks()[0].onended = () => {
        if (live === s) finish('麦克风已断开')
      }
    } else {
      let file = el('file').files[0]
      if (mode === 'file' && !file) throw Error('请先选择本地音频')
      const bytes =
        mode === 'file'
          ? await file.arrayBuffer()
          : await (
              await fetch(mode === 'cn' ? '/cn.wav' : '/demo.wav')
            ).arrayBuffer()
      buf = await c.decodeAudioData(bytes)
      source = c.createBufferSource()
      source.buffer = buf
    }
    if (s !== live) return
    const t0 = performance.now()
    state('准备模型，首次启动请稍候')
    const sock = (s.ws = new WebSocket(
      'ws://' + location.hostname + ':' + (+location.port + 1),
    ))
    sock.binaryType = 'arraybuffer'
    sock.onopen = () => sock.send(JSON.stringify({ actor, delay: lag }))
    sock.onclose = (e) => {
      if (s === live) finish(e.reason || '本机服务断开，请重新启动')
    }
    sock.onmessage = async (e) => {
      if (s !== live) return
      try {
        if (typeof e.data !== 'string') {
          const head = new DataView(e.data)
          const k = head.getUint32(0, true),
            work = head.getFloat32(4, true)
          s.recv++
          s.work.push(work)
          const bitmap = await createImageBitmap(
            new Blob([new Uint8Array(e.data, 8)], { type: 'image/jpeg' }),
          )
          if (s !== live || k <= s.last) {
            bitmap.close()
            return
          }
          s.frames.set(k, bitmap)
          s.ready.push([k, (c.currentTime - s.epoch) * 1000 - k * 40])
          el('work').textContent = work.toFixed(1)
          return
        }
        let msg = JSON.parse(e.data)
        if (msg.state !== 'ready') return
        s.load = performance.now() - t0
        el('gpu').textContent = msg.gpu.replace('NVIDIA GeForce ', '')
        const node = new AudioWorkletNode(c, 'packets', {
          channelCount: 1,
          channelCountMode: 'explicit',
          outputChannelCount: [1],
        })
        s.node = node
        node.port.onmessage = (e) => audio(s, e.data)
        s.cap = buf ? 2 * (Math.ceil(buf.duration * 25) + lag - 1) : Infinity
        let delay = c.createDelay(1)
        delay.delayTime.value = s.delay / 1000
        const gain = c.createGain()
        gain.gain.value = mode === 'mic' ? 0 : 1
        node.connect(delay)
        delay.connect(gain)
        gain.connect(c.destination)
        if (el('save').checked) {
          const dest = c.createMediaStreamDestination()
          delay.connect(dest)
          const video = el('screen').captureStream(0)
          s.capture = video.getVideoTracks()[0]
          video.addTrack(dest.stream.getAudioTracks()[0])
          const data = []
          s.rec = new MediaRecorder(video, {
            mimeType: 'video/webm;codecs=vp8,opus',
            videoBitsPerSecond: 5500000,
          })
          s.rec.ondataavailable = (e) => {
            if (e.data.size) data.push(e.data)
          }
          s.rec.onstop = () => {
            if (recordUrl) URL.revokeObjectURL(recordUrl)
            recordUrl = URL.createObjectURL(
              new Blob(data, { type: 'video/webm' }),
            )
            el('download').href = recordUrl
            el('download').hidden = false
            video.getTracks().forEach((t) => t.stop())
          }
          s.rec.start(1000)
          ctx2d.drawImage(pic, 0, 0)
          s.capture.requestFrame()
        }
        source.connect(node)
        if (buf) {
          source.start()
          source.onended = () => {
            if (live === s)
              s.timer = setTimeout(() => {
                if (live === s) finish('播放完成')
              }, s.delay + 140)
          }
        }
        render(s)
      } catch (err) {
        if (s === live) finish('无法处理音频或画面 · ' + err.message)
      }
    }
  } catch (err) {
    if (s === live)
      finish(
        err.name === 'NotAllowedError'
          ? '麦克风权限未开启，可直接试听示例'
          : err.message,
      )
  }
}
el('stop').onclick = () => finish('已停止')
for (let b of document.querySelectorAll('[data-mode]'))
  b.onclick = () => start(b.dataset.mode)
el('lag').onchange = () =>
  (el('target').textContent = String(+el('lag').value * 40 + 120))
el('file').onchange = () => {
  el('fileBtn').disabled = !el('file').files.length
}
window.addEventListener('pagehide', () => finish('已退出'))
document.addEventListener('visibilitychange', () => {
  if (document.hidden && live) finish('已暂停，切回后可重新启动')
})

el('off').onclick = async () => {
  if (live) return
  const r = await fetch('/off', { method: 'POST' })
  if (r.ok) {
    disable(true)
    el('stop').disabled = true
    state('服务已退出，可关闭页面')
  }
}

function selectProfile() {
  const id = new URLSearchParams(location.search).get('actor')
  if ([...el('actor').options].some((o) => o.value === id)) {
    el('actor').value = id
    previewActor()
  }
}
function updatePace() {
  const rate = Number(el('actor').selectedOptions[0].dataset.speed)
  el('cadenceLabel').hidden = rate === 1
  el('pace').textContent = rate.toFixed(2) + '×'
}
selectProfile()
el('actor').addEventListener('change', updatePace)
updatePace()
