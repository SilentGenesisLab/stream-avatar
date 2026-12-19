// Each received audio packet belongs to a fully decoded video frame.
// Stop the media clock on starvation. Resume with a short shared prebuffer.
class SpeechPlayer extends AudioWorkletProcessor {
  constructor() {
    super()
    this.q = []
    this.offset = 0
    this.running = false
    this.end = false
    this.count = 0
    this.port.onmessage = (e) => {
      if (e.data.end) this.end = true
      else this.q.push(e.data)
    }
  }
  process(inputs, outputs) {
    let out = outputs[0][0],
      i = 0
    if (!this.running && this.q.length && (this.q.length >= 4 || this.end))
      this.running = true
    while (i < out.length && this.running && this.q.length) {
      let p = this.q[0]
      if (!this.offset)
        this.port.postMessage({ seq: p.seq, t: currentTime + i / sampleRate })
      let n = Math.min(out.length - i, p.audio.length - this.offset)
      out.set(p.audio.subarray(this.offset, this.offset + n), i)
      i += n
      this.offset += n
      if (this.offset === p.audio.length) {
        this.q.shift()
        this.offset = 0
        this.count++
      }
    }
    if (!this.q.length) {
      if (this.end) {
        this.port.postMessage({
          done: true,
          frames: this.count,
          endTime: currentTime + i / sampleRate,
        })
        return false
      }
      if (this.running && i < out.length) {
        this.port.postMessage({ gap: true })
        this.running = false
      }
    }
    return true
  }
}
registerProcessor('speech-player', SpeechPlayer)
