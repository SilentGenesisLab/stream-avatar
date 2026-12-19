'use strict'
const el = (id) => document.getElementById(id)
let src, timer
const file = el('file'),
  clip = el('preview')
function busy(on) {
  for (const el of document.querySelectorAll('input,select,button'))
    el.disabled = on
  document.querySelector('#start').textContent = on ? '训练中…' : '开始训练'
}
function preview(url) {
  if (src) URL.revokeObjectURL(src)
  src = url
  el('empty').hidden = !!url
  clip.hidden = !url
  if (url) clip.src = url
}
function failed(e) {
  busy(false)
  el('issue').textContent = e.message
  el('info').hidden = true
}
file.onchange = () => {
  el('issue').textContent = ''
  el('open').hidden = true
  el('info').hidden = true
  const f = file.files[0]
  preview(f ? URL.createObjectURL(f) : null)
}
function update(v) {
  if (v.error) {
    failed(Error(v.error))
    return
  }
  busy(!!v.running)
  if (!v.stage) return
  el('info').hidden = false
  el('stage').textContent = v.stage
  el('percent').textContent = (v.percent || 0) + '%'
  el('progress').value = v.percent || 0
  el('detail').textContent = v.total ? v.current + ' / ' + v.total : ''
  if (v.running) timer = setTimeout(poll, 900)
  if (v.profile) {
    const p = v.profile
    el('detail').textContent =
      p.name +
      ' · 素材 ' +
      p.seconds +
      ' 秒 · 训练 ' +
      p.training_seconds +
      ' 秒 · 参考语速 ' +
      p.speed +
      '×'
    el('open').href = '/?actor=' + p.id
    el('open').hidden = false
    preview('/idle' + p.id + '.mp4')
    clip.loop = true
    clip.play().catch(() => {})
  }
}
async function poll() {
  try {
    update(await (await fetch('/api/training')).json())
  } catch (e) {
    failed(e)
  }
}
el('train').onsubmit = async (e) => {
  e.preventDefault()
  clearTimeout(timer)
  clip.pause()
  el('issue').textContent = ''
  el('open').hidden = true
  const f = file.files[0]
  if (!f || f.size > 512 * 1024 * 1024)
    return failed(Error('请选择不超过 512 MB 的视频。'))
  const query = new URLSearchParams({
    name: el('name').value,
    preset: el('preset').value,
  })
  busy(true)
  el('stage').textContent = '正在接收视频'
  el('percent').textContent = ''
  el('progress').value = 0
  el('info').hidden = false
  el('detail').textContent = ''
  try {
    const r = await fetch('/api/train?' + query, {
      method: 'POST',
      headers: { 'X-Avatar-Consent': 'yes' },
      body: f,
    })
    update(await r.json())
  } catch (e) {
    failed(e)
  }
}
poll()
