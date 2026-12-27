// Minimal, zero-dependency pure-JS LZMA1 (.osr) decompressor (MIT)
// Supports standard LZMA alone format: 5-byte props + 8-byte little-endian uncompressed size + stream.
(function (global) {
  "use strict";

  const kNumPosBitsMax = 4;
  const kNumStates = 12;
  const kNumLenToPosStates = 4;
  const kNumAlignBits = 4;
  const kStartPosModelIndex = 4;
  const kEndPosModelIndex = 14;
  const kNumFullDistances = 1 << (kEndPosModelIndex >> 1);
  const kMatchMinLen = 2;

  class RangeDecoder {
    constructor(buf, offset) {
      this.buf = buf;
      this.pos = offset;
      this.range = 0xffffffff;
      this.code = 0;
      for (let i = 0; i < 5; i++) {
        this.code = ((this.code << 8) | (this.buf[this.pos++] || 0)) >>> 0;
      }
    }
    normalize() {
      if (this.range < 0x01000000) {
        this.range = (this.range << 8) >>> 0;
        this.code = ((this.code << 8) | (this.buf[this.pos++] || 0)) >>> 0;
      }
    }
    decodeDirectBits(numBits) {
      let res = 0;
      for (let i = numBits; i > 0; i--) {
        this.range >>>= 1;
        this.code = (this.code - this.range) >>> 0;
        const t = (0 - (this.code >>> 31)) >>> 0;
        this.code = (this.code + (this.range & t)) >>> 0;
        if (this.code === this.range) {
          // keep unsigned
        }
        res = (res << 1) | ((t ^ 1) & 1);
        this.normalize();
      }
      return res >>> 0;
    }
    decodeBit(probs, index) {
      const prob = probs[index];
      const bound = (this.range >>> 11) * prob;
      if (this.code < bound) {
        this.range = bound >>> 0;
        probs[index] = prob + ((2048 - prob) >>> 5);
        this.normalize();
        return 0;
      } else {
        this.range = (this.range - bound) >>> 0;
        this.code = (this.code - bound) >>> 0;
        probs[index] = prob - (prob >>> 5);
        this.normalize();
        return 1;
      }
    }
  }

  function initProbs(n) {
    const a = new Uint16Array(n);
    a.fill(1024);
    return a;
  }

  function decodeBitTree(rd, probs, offset, numBits) {
    let m = 1;
    for (let i = 0; i < numBits; i++) {
      m = (m << 1) | rd.decodeBit(probs, offset + m);
    }
    return m - (1 << numBits);
  }

  function decodeBitTreeReverse(rd, probs, offset, numBits) {
    let m = 1;
    let sym = 0;
    for (let i = 0; i < numBits; i++) {
      const bit = rd.decodeBit(probs, offset + m);
      m = (m << 1) | bit;
      sym |= bit << i;
    }
    return sym;
  }

  class LenDecoder {
    constructor() {
      this.choice = initProbs(2);
      this.low = Array.from({ length: 1 << kNumPosBitsMax }, () => initProbs(1 << 3));
      this.mid = Array.from({ length: 1 << kNumPosBitsMax }, () => initProbs(1 << 3));
      this.high = initProbs(1 << 8);
    }
    decode(rd, posState) {
      if (rd.decodeBit(this.choice, 0) === 0) {
        return decodeBitTree(rd, this.low[posState], 0, 3);
      }
      if (rd.decodeBit(this.choice, 1) === 0) {
        return 8 + decodeBitTree(rd, this.mid[posState], 0, 3);
      }
      return 16 + decodeBitTree(rd, this.high, 0, 8);
    }
  }

  function decompressLZMA(bytes) {
    if (bytes.length < 13) throw new Error("LZMA stream too short");
    let d = bytes[0];
    if (d >= 9 * 5 * 5) throw new Error("Invalid LZMA properties");
    const lc = d % 9;
    d = Math.floor(d / 9);
    const lp = d % 5;
    const pb = Math.floor(d / 5);

    let dictSize =
      (bytes[1] | (bytes[2] << 8) | (bytes[3] << 16) | (bytes[4] << 24)) >>> 0;
    if (dictSize < 4096) dictSize = 4096;

    // 64-bit little-endian uncompressed size (check low 32 bits; -1 means unknown)
    const loSize =
      (bytes[5] | (bytes[6] << 8) | (bytes[7] << 16) | (bytes[8] << 24)) >>> 0;
    const hiSize =
      (bytes[9] | (bytes[10] << 8) | (bytes[11] << 16) | (bytes[12] << 24)) >>> 0;
    const knownSize = !(loSize === 0xffffffff && hiSize === 0xffffffff);
    const outSize = knownSize ? loSize + hiSize * 4294967296 : -1;

    const rd = new RangeDecoder(bytes, 13);
    const out = knownSize ? new Uint8Array(outSize) : [];
    let outPos = 0;

    const posStateMask = (1 << pb) - 1;
    const litPosMask = (1 << lp) - 1;
    const litProbs = initProbs(0x300 << (lc + lp));

    const isMatch = initProbs(kNumStates << kNumPosBitsMax);
    const isRep = initProbs(kNumStates);
    const isRepG0 = initProbs(kNumStates);
    const isRepG1 = initProbs(kNumStates);
    const isRepG2 = initProbs(kNumStates);
    const isRep0Long = initProbs(kNumStates << kNumPosBitsMax);

    const posSlotDec = Array.from({ length: kNumLenToPosStates }, () => initProbs(1 << 6));
    const specPosProbs = initProbs(kNumFullDistances - kEndPosModelIndex + 1);
    const alignProbs = initProbs(1 << kNumAlignBits);

    const lenDec = new LenDecoder();
    const repLenDec = new LenDecoder();

    let state = 0;
    let rep0 = 0, rep1 = 0, rep2 = 0, rep3 = 0;

    const putByte = (b) => {
      if (knownSize) out[outPos++] = b;
      else {
        out.push(b);
        outPos++;
      }
    };
    const getByte = (dist) => {
      const idx = outPos - dist - 1;
      return idx >= 0 ? out[idx] : 0;
    };

    while (knownSize ? outPos < outSize : rd.pos <= bytes.length + 5) {
      const posState = outPos & posStateMask;
      if (rd.decodeBit(isMatch, (state << kNumPosBitsMax) + posState) === 0) {
        const prevByte = outPos > 0 ? getByte(0) : 0;
        const litState = ((outPos & litPosMask) << lc) + (prevByte >>> (8 - lc));
        const probOff = litState * 0x300;
        let sym = 1;
        if (state >= 7) {
          let matchByte = getByte(rep0);
          do {
            const matchBit = (matchByte >>> 7) & 1;
            matchByte = (matchByte << 1) & 0xff;
            const bit = rd.decodeBit(litProbs, probOff + ((1 + matchBit) << 8) + sym);
            sym = (sym << 1) | bit;
            if (matchBit !== bit) break;
          } while (sym < 0x100);
        }
        while (sym < 0x100) {
          sym = (sym << 1) | rd.decodeBit(litProbs, probOff + sym);
        }
        putByte(sym & 0xff);
        state = state < 4 ? 0 : state < 10 ? state - 3 : state - 6;
      } else {
        let len;
        if (rd.decodeBit(isRep, state) === 1) {
          if (rd.decodeBit(isRepG0, state) === 0) {
            if (rd.decodeBit(isRep0Long, (state << kNumPosBitsMax) + posState) === 0) {
              state = state < 7 ? 9 : 11;
              putByte(getByte(rep0));
              continue;
            }
          } else {
            let dist;
            if (rd.decodeBit(isRepG1, state) === 0) {
              dist = rep1;
            } else {
              if (rd.decodeBit(isRepG2, state) === 0) {
                dist = rep2;
              } else {
                dist = rep3;
                rep3 = rep2;
              }
              rep2 = rep1;
            }
            rep1 = rep0;
            rep0 = dist;
          }
          len = repLenDec.decode(rd, posState) + kMatchMinLen;
          state = state < 7 ? 8 : 11;
        } else {
          rep3 = rep2;
          rep2 = rep1;
          rep1 = rep0;
          len = lenDec.decode(rd, posState) + kMatchMinLen;
          state = state < 7 ? 7 : 10;
          const lenToPosState = len - kMatchMinLen < kNumLenToPosStates ? len - kMatchMinLen : kNumLenToPosStates - 1;
          const posSlot = decodeBitTree(rd, posSlotDec[lenToPosState], 0, 6);
          if (posSlot >= kStartPosModelIndex) {
            const numDirectBits = (posSlot >>> 1) - 1;
            rep0 = (2 | (posSlot & 1)) << numDirectBits;
            if (posSlot < kEndPosModelIndex) {
              rep0 += decodeBitTreeReverse(rd, specPosProbs, rep0 - posSlot, numDirectBits);
            } else {
              rep0 += rd.decodeDirectBits(numDirectBits - kNumAlignBits) << kNumAlignBits;
              rep0 += decodeBitTreeReverse(rd, alignProbs, 0, kNumAlignBits);
            }
          } else {
            rep0 = posSlot;
          }
          if (rep0 === 0xffffffff) break; // end-of-stream marker
        }
        for (let i = 0; i < len && (!knownSize || outPos < outSize); i++) {
          putByte(getByte(rep0));
        }
      }
    }
    return knownSize ? out : new Uint8Array(out);
  }

  global.decompressLZMA = decompressLZMA;
  if (typeof module !== "undefined" && module.exports) {
    module.exports = { decompressLZMA };
  }
})(typeof window !== "undefined" ? window : globalThis);
