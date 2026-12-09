import Accelerate
import Foundation

// Whether a recorded meeting's mic heard the call (SPEC "Meeting notes", speaker echo). A call
// played through the speakers reaches the microphone and is then transcribed twice; the meeting's
// system track is a clean copy of the call on the same host clock. `CallEchoDetector` looks for a
// delay at which the mic follows that reference. A meeting where it finds one has the repeats
// taken out of its text (CallRepeatFilter); the audio is never changed, because muting the echo
// made the speech model invent "You" lines from what was left (measured 2026-11-30).

/// The detector itself, on 16 kHz mono audio.
enum CallEchoDetector {
    static let rate = 16_000
    static let window = 512
    static let hop = 160
    /// The mic may lag the reference by up to this (output latency plus the room) ...
    static let maxDelayFrames = 50
    /// ... or lead it by this much (ScreenCaptureKit stamps its buffers a little late).
    static let maxLeadFrames = 10
    /// The reference covers mic time from `-lookbackSamples` to `mic.count + leadSamples`.
    static var lookbackSamples: Int { maxDelayFrames * hop }
    static var leadSamples: Int { maxLeadFrames * hop }
    /// Bins 7..<128 of 512 at 16 kHz: about 220 Hz to 4 kHz, where speech is.
    static let lowBin = 7
    static let highBin = 128
    /// At least this many frames (1 s) of reference sound before anything is decided.
    static let minReferenceFrames = 100
    /// At the best delay the reference must explain at least this share of the mic's energy in
    /// the frames where it plays, and this many times the median over all delays (a delay that
    /// stands out, not a broad bias).
    static let minExplained: Float = 0.2
    static let delayContrast: Float = 4
    /// Lag search uses at most this many frames (evenly spread), to bound the cost of long spans.
    static let maxSearchFrames = 1_500
    /// Reference frames quieter than this (band energy, about -70 dBFS) are not sound.
    static let silentBandEnergy: Float = 0.01

    static func frameCount(_ samples: Int) -> Int {
        samples < window ? 0 : (samples - window) / hop + 1
    }

    /// The delay, in frames, at which `mic` follows `reference` (which starts `lookbackSamples`
    /// before it); nil when none stands out.
    static func delayFrames(mic: [Float], reference: [Float]) -> Int? {
        let micFrames = frameCount(mic.count)
        let refFrames = frameCount(reference.count)
        guard micFrames > 0, refFrames > 0 else { return nil }
        let r = Spectra(reference)
        let floor = max((r.power.max() ?? 0) * 1e-4, silentBandEnergy)
        let sounding = r.power.map { $0 > floor }
        guard sounding.contains(true) else { return nil }
        // Every frame counts the same (its spectrum scaled to unit energy), so a loud user over
        // a quiet echo does not hide the frames where the call plays alone.
        let m = Spectra(mic).normalized()
        let n = r.normalized()
        let bins = r.bins
        let step = max(1, micFrames / maxSearchFrames)
        var best: (delay: Int, explained: Float) = (0, -1)
        var all: [Float] = []
        var sxyRe = [Float](repeating: 0, count: bins)
        var sxyIm = [Float](repeating: 0, count: bins)
        var sxx = [Float](repeating: 0, count: bins)
        var syy = [Float](repeating: 0, count: bins)
        for delay in -maxLeadFrames...maxDelayFrames {
            for k in 0..<bins {
                sxyRe[k] = 0
                sxyIm[k] = 0
                sxx[k] = 0
                syy[k] = 0
            }
            var frames = 0
            for t in stride(from: 0, to: micFrames, by: step) {
                let u = t + maxDelayFrames - delay
                guard u >= 0, u < refFrames, sounding[u] else { continue }
                frames += 1
                let mo = t * bins
                let ro = u * bins
                for k in 0..<bins {
                    let a = m.re[mo + k]
                    let b = m.im[mo + k]
                    let c = n.re[ro + k]
                    let d = n.im[ro + k]
                    // mic times the conjugate of the reference
                    sxyRe[k] += a * c + b * d
                    sxyIm[k] += b * c - a * d
                    sxx[k] += c * c + d * d
                    syy[k] += a * a + b * b
                }
            }
            guard frames * step >= minReferenceFrames else { continue }
            var explainedEnergy: Float = 0
            var micEnergy: Float = 0
            for k in 0..<bins {
                micEnergy += syy[k]
                if sxx[k] > 0 {
                    let cross: Float = sxyRe[k] * sxyRe[k] + sxyIm[k] * sxyIm[k]
                    explainedEnergy += cross / sxx[k]
                }
            }
            let explained = micEnergy > 0 ? explainedEnergy / micEnergy : 0
            all.append(explained)
            if explained > best.explained { best = (delay, explained) }
        }
        guard !all.isEmpty else { return nil }
        let median = all.sorted()[all.count / 2]
        guard best.explained >= minExplained, best.explained >= delayContrast * median else { return nil }
        return best.delay
    }

    /// Mono audio at `rate` as 16 kHz: a 3-sample average from 48 kHz, else linear.
    static func to16k(_ input: [Float], rate: Double) -> [Float] {
        guard !input.isEmpty, rate > 0 else { return [] }
        if abs(rate - 48_000) < 0.5 {
            let n = input.count / 3
            return (0..<n).map { (input[3 * $0] + input[3 * $0 + 1] + input[3 * $0 + 2]) / 3 }
        }
        if abs(rate - Double(Self.rate)) < 0.5 { return input }
        let count = max(1, Int((Double(input.count) * Double(Self.rate) / rate).rounded()))
        let step = rate / Double(Self.rate)
        let last = input.count - 1
        return (0..<count).map { i in
            let position = Double(i) * step
            let i0 = min(last, Int(position))
            let i1 = min(i0 + 1, last)
            let fraction = Float(position - Double(i0))
            return input[i0] * (1 - fraction) + input[i1] * fraction
        }
    }

    /// Hann-windowed spectra of the speech band, one row of `bins` per frame, with each frame's
    /// band energy.
    struct Spectra {
        let bins = CallEchoDetector.highBin - CallEchoDetector.lowBin
        var re: [Float]
        var im: [Float]
        var power: [Float]

        init(_ samples: [Float]) {
            let frames = CallEchoDetector.frameCount(samples.count)
            let n = CallEchoDetector.window
            re = [Float](repeating: 0, count: frames * bins)
            im = [Float](repeating: 0, count: frames * bins)
            power = [Float](repeating: 0, count: frames)
            guard frames > 0,
                let setup = vDSP_DFT_zrop_CreateSetup(nil, vDSP_Length(n), .FORWARD)
            else { return }
            defer { vDSP_DFT_DestroySetup(setup) }
            let half = n / 2
            let bins = self.bins
            let hann = vDSP.window(ofType: Float.self, usingSequence: .hanningDenormalized, count: n, isHalfWindow: false)
            // even samples (and window values) first, odd ones after: the split input zrop takes
            var hannEven = [Float](repeating: 0, count: half)
            var hannOdd = [Float](repeating: 0, count: half)
            for j in 0..<half {
                hannEven[j] = hann[2 * j]
                hannOdd[j] = hann[2 * j + 1]
            }
            var even = [Float](repeating: 0, count: half)
            var odd = [Float](repeating: 0, count: half)
            var outRe = [Float](repeating: 0, count: half)
            var outIm = [Float](repeating: 0, count: half)
            var reAll = [Float](repeating: 0, count: frames * bins)
            var imAll = [Float](repeating: 0, count: frames * bins)
            var power = [Float](repeating: 0, count: frames)
            defer {
                re = reAll
                im = imAll
                self.power = power
            }
            samples.withUnsafeBufferPointer { x in
                reAll.withUnsafeMutableBufferPointer { reOut in
                    imAll.withUnsafeMutableBufferPointer { imOut in
                        for t in 0..<frames {
                            let start = x.baseAddress! + t * CallEchoDetector.hop
                            vDSP_vmul(start, 2, hannEven, 1, &even, 1, vDSP_Length(half))
                            vDSP_vmul(start + 1, 2, hannOdd, 1, &odd, 1, vDSP_Length(half))
                            vDSP_DFT_Execute(setup, even, odd, &outRe, &outIm)
                            let row = t * bins
                            var energy: Float = 0
                            for k in 0..<bins {
                                let a = outRe[CallEchoDetector.lowBin + k]
                                let b = outIm[CallEchoDetector.lowBin + k]
                                reOut[row + k] = a
                                imOut[row + k] = b
                                energy += a * a + b * b
                            }
                            power[t] = energy
                        }
                    }
                }
            }
        }

        /// Each frame scaled to unit band energy (silent frames stay zero).
        func normalized() -> (re: [Float], im: [Float]) {
            var nre = re
            var nim = im
            for t in 0..<power.count where power[t] > 0 {
                let scale = 1 / power[t].squareRoot()
                for k in (t * bins)..<((t + 1) * bins) {
                    nre[k] *= scale
                    nim[k] *= scale
                }
            }
            return (nre, nim)
        }
    }
}

/// Whether a meeting's mic span holds the call (system track at the same moments). False for
/// system spans, unknown offsets, a re-anchored clock, or chunks that cannot be read.
enum MeetingEcho {
    /// Cheap: could `heard` find anything for this span (a mic span, known offsets, no clock
    /// re-anchor, and both tracks' chunk files there)?
    static func canHear(span: MeetingSpan, metadata: MeetingMetadata, directory: URL) -> Bool {
        guard span.track == .mic, span.endSample > span.startSample,
            metadata.micStartOffsetSamples != nil, metadata.systemStartOffsetSamples != nil,
            (metadata.micDiscontinuities ?? []).isEmpty,
            (metadata.systemDiscontinuities ?? []).isEmpty,
            let micChunk = span.chunks.first, let systemChunk = metadata.systemChunks.first
        else { return false }
        let files = FileManager.default
        return files.fileExists(atPath: directory.appendingPathComponent("mic/\(micChunk.file)").path)
            && files.fileExists(atPath: directory.appendingPathComponent("system/\(systemChunk.file)").path)
    }

    static func heard(span: MeetingSpan, metadata: MeetingMetadata, directory: URL) -> Bool {
        guard canHear(span: span, metadata: metadata, directory: directory),
            let micOffset = metadata.micStartOffsetSamples,
            let systemOffset = metadata.systemStartOffsetSamples
        else { return false }
        let rate = Double(max(1, metadata.sampleRate))
        let detector = Double(CallEchoDetector.rate)
        let lookback = Int64((Double(CallEchoDetector.lookbackSamples) * rate / detector).rounded())
        let lead = Int64((Double(CallEchoDetector.leadSamples) * rate / detector).rounded())
        // The system track's sample at the span's first mic sample, on the shared timeline.
        let systemStart = span.startSample + micOffset - systemOffset
        guard
            let mic = MeetingChunkReader.read(
                chunks: span.chunks, folder: directory.appendingPathComponent("mic"),
                from: span.startSample, to: span.endSample),
            let system = MeetingChunkReader.read(
                chunks: metadata.systemChunks, folder: directory.appendingPathComponent("system"),
                from: systemStart - lookback, to: systemStart + (span.endSample - span.startSample) + lead),
            system.covered
        else { return false }
        return CallEchoDetector.delayFrames(
            mic: CallEchoDetector.to16k(mic.samples, rate: rate),
            reference: CallEchoDetector.to16k(system.samples, rate: rate)) != nil
    }
}

/// Reads one meeting track's samples [from, to) out of its 16-bit mono chunk WAVs; what no chunk
/// covers is silence. `covered` is false when no chunk overlaps at all.
enum MeetingChunkReader {
    static func read(chunks: [MeetingChunk], folder: URL, from: Int64, to: Int64)
        -> (samples: [Float], covered: Bool)?
    {
        guard to > from else { return nil }
        var out = [Float](repeating: 0, count: Int(to - from))
        var covered = false
        for chunk in chunks where chunk.sampleCount > 0 {
            let lower = max(from, chunk.startSample)
            let upper = min(to, chunk.startSample + chunk.sampleCount)
            guard upper > lower else { continue }
            guard let handle = try? FileHandle(forReadingFrom: folder.appendingPathComponent(chunk.file))
            else { return nil }
            defer { try? handle.close() }
            guard let header = try? handle.read(upToCount: 4_096), let dataStart = dataOffset(header)
            else { return nil }
            let first = lower - chunk.startSample
            do {
                try handle.seek(toOffset: UInt64(dataStart) + UInt64(first) * 2)
                guard let bytes = try handle.read(upToCount: Int(upper - lower) * 2) else { continue }
                bytes.withUnsafeBytes { raw in
                    let values = raw.bindMemory(to: Int16.self)
                    let base = Int(lower - from)
                    for i in 0..<values.count {
                        out[base + i] = Float(Int16(littleEndian: values[i])) / 32_768
                    }
                }
                covered = true
            } catch {
                return nil
            }
        }
        return (out, covered)
    }

    /// Byte offset of the samples in a 16-bit mono PCM WAV header; nil for anything else.
    static func dataOffset(_ header: Data) -> Int? {
        let bytes = [UInt8](header)
        guard bytes.count >= 12, bytes[0..<4] == [0x52, 0x49, 0x46, 0x46] else { return nil }
        func u32(_ at: Int) -> Int {
            Int(bytes[at]) | Int(bytes[at + 1]) << 8 | Int(bytes[at + 2]) << 16 | Int(bytes[at + 3]) << 24
        }
        func u16(_ at: Int) -> Int { Int(bytes[at]) | Int(bytes[at + 1]) << 8 }
        var at = 12
        var pcm16Mono = false
        while at + 8 <= bytes.count {
            let id = String(bytes: bytes[at..<(at + 4)], encoding: .ascii)
            let size = u32(at + 4)
            if id == "fmt ", at + 8 + 16 <= bytes.count {
                pcm16Mono = u16(at + 8) == 1 && u16(at + 10) == 1 && u16(at + 22) == 16
            }
            if id == "data" { return pcm16Mono ? at + 8 : nil }
            at += 8 + size + (size & 1)
        }
        return nil
    }
}
