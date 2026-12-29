// Hands the microphone's samples to the page, with the exact place of each block on the clock that also plays the click.
class Tap extends AudioWorkletProcessor {
  constructor() {
    super();
    this.block = new Float32Array(2048);
    this.at = 0;
    this.frame = 0;
  }
  process([input]) {
    const n = input[0]?.length ?? 128;
    if (this.at === 0) this.frame = currentFrame;
    for (let i = 0; i < n; i++) {
      let v = 0;
      for (const channel of input) v += channel[i];
      this.block[this.at + i] = input.length ? v / input.length : 0;
    }
    this.at += n;
    if (this.at === this.block.length) {
      this.port.postMessage({ frame: this.frame, data: this.block.slice() });
      this.at = 0;
    }
    return true;
  }
}
registerProcessor("tap", Tap);
