package vision

import (
	"context"
	"log"
	"strings"
	"sync"
	"time"

	"github.com/pion/rtp"
	"github.com/pion/rtp/codecs"
	"github.com/pion/webrtc/v4"
)

const (
	defaultSnapshotFPS   = 1.0
	defaultIdleTimeout   = 30 * time.Second
	defaultFFmpegBin     = "ffmpeg"
	packetQueueSize      = 256
	keyframeRetryEvery   = 3 * time.Second
	decoderRestartDelay  = 30 * time.Second
	maxSPSPPSCachedBytes = 4096
)

type Snapshot struct {
	JPEG      []byte
	UpdatedAt time.Time
}

type SnapshotConfig struct {
	FPS             float64
	FFmpegBin       string
	IdleTimeout     time.Duration
	RequestKeyframe func(cameraID string)
}

// SnapshotTap decodes a low-rate JPEG stream per H.264 camera from the relay's
// RTP packets. It implements relay.PacketTap and never blocks the caller.
type SnapshotTap struct {
	cfg SnapshotConfig

	ctx    context.Context
	cancel context.CancelFunc
	wg     sync.WaitGroup

	mu        sync.Mutex
	closed    bool
	workers   map[string]*cameraWorker
	snapshots map[string]Snapshot
}

func NewSnapshotTap(cfg SnapshotConfig) *SnapshotTap {
	if cfg.FPS <= 0 {
		cfg.FPS = defaultSnapshotFPS
	}
	if cfg.FFmpegBin == "" {
		cfg.FFmpegBin = defaultFFmpegBin
	}
	if cfg.IdleTimeout <= 0 {
		cfg.IdleTimeout = defaultIdleTimeout
	}
	ctx, cancel := context.WithCancel(context.Background())
	return &SnapshotTap{
		cfg:       cfg,
		ctx:       ctx,
		cancel:    cancel,
		workers:   make(map[string]*cameraWorker),
		snapshots: make(map[string]Snapshot),
	}
}

func (t *SnapshotTap) OnVideoRTP(cameraID string, codec webrtc.RTPCodecCapability, pkt *rtp.Packet) {
	if pkt == nil || !strings.EqualFold(codec.MimeType, webrtc.MimeTypeH264) {
		return
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.closed {
		return
	}
	w := t.workers[cameraID]
	if w == nil {
		w = newCameraWorker(t, cameraID)
		t.workers[cameraID] = w
		t.wg.Add(1)
		go w.run()
	}
	select {
	case w.packets <- pkt:
	default:
	}
}

func (t *SnapshotTap) Latest(cameraID string) (Snapshot, bool) {
	t.mu.Lock()
	defer t.mu.Unlock()
	s, ok := t.snapshots[cameraID]
	if !ok {
		return Snapshot{}, false
	}
	s.JPEG = append([]byte(nil), s.JPEG...)
	return s, true
}

func (t *SnapshotTap) Close() error {
	t.mu.Lock()
	if t.closed {
		t.mu.Unlock()
		return nil
	}
	t.closed = true
	t.mu.Unlock()

	t.cancel()
	t.wg.Wait()

	t.mu.Lock()
	clear(t.workers)
	clear(t.snapshots)
	t.mu.Unlock()
	return nil
}

func (t *SnapshotTap) storeFrame(cameraID string, jpeg []byte) {
	frame := Snapshot{JPEG: append([]byte(nil), jpeg...), UpdatedAt: time.Now()}
	t.mu.Lock()
	if !t.closed {
		t.snapshots[cameraID] = frame
	}
	t.mu.Unlock()
}

// retire drops an idle worker and its stale snapshot; it fails when packets
// raced in, so OnVideoRTP never feeds a worker that already left.
func (t *SnapshotTap) retire(w *cameraWorker) bool {
	t.mu.Lock()
	defer t.mu.Unlock()
	if len(w.packets) > 0 {
		return false
	}
	if t.workers[w.id] == w {
		delete(t.workers, w.id)
		delete(t.snapshots, w.id)
	}
	return true
}

type cameraWorker struct {
	tap     *SnapshotTap
	id      string
	packets chan *rtp.Packet

	dep     codecs.H264Packet
	lastSeq uint16
	haveSeq bool

	sps, pps   []byte
	waitIDR    bool
	dropFU     bool
	lastIDRTS  uint32
	out        []byte
	dec        *decoder
	lastReq    time.Time
	retryAfter time.Time
}

func newCameraWorker(t *SnapshotTap, id string) *cameraWorker {
	return &cameraWorker{
		tap:     t,
		id:      id,
		packets: make(chan *rtp.Packet, packetQueueSize),
		waitIDR: true,
	}
}

func (w *cameraWorker) run() {
	defer w.tap.wg.Done()
	defer w.stopDecoder()

	idle := time.NewTimer(w.tap.cfg.IdleTimeout)
	defer idle.Stop()
	for {
		select {
		case <-w.tap.ctx.Done():
			return
		case pkt := <-w.packets:
			w.handle(pkt)
			idle.Reset(w.tap.cfg.IdleTimeout)
		case <-w.decoderDone():
			w.dec = nil
			w.waitIDR = true
		case <-idle.C:
			w.stopDecoder()
			if w.tap.retire(w) {
				return
			}
			idle.Reset(w.tap.cfg.IdleTimeout)
		}
	}
}

func (w *cameraWorker) decoderDone() <-chan struct{} {
	if w.dec == nil {
		return nil
	}
	return w.dec.done
}

func (w *cameraWorker) stopDecoder() {
	if w.dec != nil {
		w.dec.stop()
		w.dec = nil
	}
	w.waitIDR = true
}

func (w *cameraWorker) handle(pkt *rtp.Packet) {
	if w.haveSeq && pkt.SequenceNumber != w.lastSeq+1 {
		w.recoverFromLoss()
	}
	w.lastSeq, w.haveSeq = pkt.SequenceNumber, true

	if w.dropFU {
		if isFragmentContinuation(pkt.Payload) {
			return
		}
		w.dropFU = false
	}
	annexB, err := w.dep.Unmarshal(pkt.Payload)
	if err != nil {
		w.recoverFromLoss()
		return
	}
	w.out = w.out[:0]
	for _, nalu := range ExtractAnnexBNALUs(annexB) {
		w.feed(nalu, pkt.Timestamp)
	}
	w.flush()
	if w.waitIDR {
		w.requestKeyframe()
	}
}

func (w *cameraWorker) resetDepacketizer() {
	w.dep = codecs.H264Packet{}
	w.dropFU = true
	w.waitIDR = true
}

// recoverFromLoss keeps a running decoder fed after a lost packet: only the
// depacketizer restarts and a keyframe is requested, so the next valid frames
// still decode instead of leaving the camera blind until the next IDR.
func (w *cameraWorker) recoverFromLoss() {
	if w.dec == nil {
		w.resetDepacketizer()
		return
	}
	w.dep = codecs.H264Packet{}
	w.dropFU = true
	w.requestKeyframe()
}

func isFragmentContinuation(payload []byte) bool {
	return len(payload) >= 2 && payload[0]&nalTypeMask == nalTypeFUA && payload[1]&fuStartBit == 0
}

// feed queues NAL units for the decoder. Parameter sets are cached and
// re-emitted only in front of an IDR access unit, so ffmpeg always starts and
// resyncs on SPS+PPS+IDR even when the camera sent them long ago.
func (w *cameraWorker) feed(nalu []byte, ts uint32) {
	switch naluType(nalu) {
	case nalTypeSPS:
		w.sps = cacheParam(nalu)
	case nalTypePPS:
		w.pps = cacheParam(nalu)
	case nalTypeIDR:
		w.feedIDR(nalu, ts)
	default:
		if !w.waitIDR && w.dec != nil {
			w.out = appendAnnexB(w.out, nalu)
		}
	}
}

func (w *cameraWorker) feedIDR(nalu []byte, ts uint32) {
	if w.sps == nil || w.pps == nil || !w.ensureDecoder() {
		return
	}
	if w.waitIDR || ts != w.lastIDRTS {
		w.out = appendAnnexB(w.out, w.sps)
		w.out = appendAnnexB(w.out, w.pps)
	}
	w.out = appendAnnexB(w.out, nalu)
	w.waitIDR, w.lastIDRTS = false, ts
}

func cacheParam(nalu []byte) []byte {
	if len(nalu) > maxSPSPPSCachedBytes {
		return nil
	}
	return append([]byte(nil), nalu...)
}

func (w *cameraWorker) ensureDecoder() bool {
	if w.dec != nil {
		return true
	}
	if time.Now().Before(w.retryAfter) {
		return false
	}
	dec, err := startDecoder(w.tap.ctx, w.tap.cfg.FFmpegBin, w.tap.cfg.FPS, func(jpeg []byte) {
		w.tap.storeFrame(w.id, jpeg)
	})
	if err != nil {
		log.Printf("snapshot %q: %v", w.id, err)
		w.retryAfter = time.Now().Add(decoderRestartDelay)
		return false
	}
	w.dec = dec
	return true
}

func (w *cameraWorker) flush() {
	if len(w.out) == 0 || w.dec == nil {
		return
	}
	if err := w.dec.write(w.out); err != nil {
		w.stopDecoder()
	}
}

func (w *cameraWorker) requestKeyframe() {
	if w.tap.cfg.RequestKeyframe == nil || time.Since(w.lastReq) < keyframeRetryEvery {
		return
	}
	w.lastReq = time.Now()
	w.tap.cfg.RequestKeyframe(w.id)
}
