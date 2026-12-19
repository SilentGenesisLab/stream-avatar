// Capture mono at the context sample rate. Send signed PCM at 16 kHz every 20 ms.
class Packets extends AudioWorkletProcessor {
  constructor() {
    super()
    this.buf = new Int16Array(320)
    this.j = 0
    this.start = 0
    this.skip = 0
    this.sum = 0
  }
  process(inputs, outputs) {
    const y = outputs[0][0],
      x = inputs[0][0] || y
    y.set(x)
    const q = sampleRate / 16000
    for (let i = 0; i < x.length; i++) {
      if (!this.skip && !this.j) this.start = currentTime + i / sampleRate
      this.sum += x[i]
      if (++this.skip < q) continue
      this.buf[this.j++] = Math.max(
        -32768,
        Math.min(32767, Math.round((this.sum / q) * 32768)),
      )
      this.sum = 0
      this.skip = 0
      if (this.j === 320) {
        this.port.postMessage({ pcm: this.buf.buffer, t: this.start }, [
          this.buf.buffer,
        ])
        this.buf = new Int16Array(320)
        this.j = 0
      }
    }
    return true
  }
}
registerProcessor('packets', Packets)
