package vision

import (
	"bytes"
	"context"
	"fmt"
	"image"
	"image/jpeg"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/pion/rtp"
	"github.com/pion/rtp/codecs"
	"github.com/pion/webrtc/v4"
)

var h264Codec = webrtc.RTPCodecCapability{MimeType: webrtc.MimeTypeH264}

type packetFeeder struct {
	tap   *SnapshotTap
	cam   string
	codec webrtc.RTPCodecCapability
	seq   uint16
}

func (f *packetFeeder) send(payload []byte, ts uint32) {
	f.seq++
	f.tap.OnVideoRTP(f.cam, f.codec, &rtp.Packet{
		Header:  rtp.Header{Version: 2, SequenceNumber: f.seq, Timestamp: ts},
		Payload: payload,
	})
}

func (f *packetFeeder) skipSequence() { f.seq++ }

func nal(header byte, body ...byte) []byte { return append([]byte{header}, body...) }

var (
	testSPS = nal(0x67, 0x42, 0x00, 0x1E)
	testPPS = nal(0x68, 0xCE, 0x3C, 0x80)
)

func requireMockFFmpeg(t *testing.T) (bin, dir string) {
	t.Helper()
	if runtime.GOOS == "windows" {
		t.Skip("needs /bin/sh")
	}
	dir = t.TempDir()
	var frame bytes.Buffer
	if err := jpeg.Encode(&frame, image.NewGray(image.Rect(0, 0, 8, 8)), nil); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "frame.jpg"), frame.Bytes(), 0o600); err != nil {
		t.Fatal(err)
	}
	script := fmt.Sprintf("#!/bin/sh\ncat %q\ncat > %q\n", filepath.Join(dir, "frame.jpg"), filepath.Join(dir, "stdin.bin"))
	bin = filepath.Join(dir, "ffmpeg-mock")
	if err := os.WriteFile(bin, []byte(script), 0o700); err != nil { //nolint:gosec // test helper must be executable
		t.Fatal(err)
	}
	return bin, dir
}

func waitFor(t *testing.T, what string, ok func() bool) {
	t.Helper()
	deadline := time.Now().Add(10 * time.Second)
	for !ok() {
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for %s", what)
		}
		time.Sleep(10 * time.Millisecond)
	}
}

func decoderInput(dir string) [][]byte {
	raw, err := os.ReadFile(filepath.Join(dir, "stdin.bin")) //nolint:gosec // path built from t.TempDir
	if err != nil {
		return nil
	}
	return ExtractAnnexBNALUs(raw)
}

func TestSnapshotTapNALUAndDecode(t *testing.T) {
	t.Run("feeds the decoder SPS+PPS before every IDR and drops P-frames before the first IDR", func(t *testing.T) {
		bin, dir := requireMockFFmpeg(t)
		var keyframeRequests atomic.Int32
		tap := NewSnapshotTap(SnapshotConfig{
			FPS:             2,
			FFmpegBin:       bin,
			RequestKeyframe: func(string) { keyframeRequests.Add(1) },
		})
		defer func() { _ = tap.Close() }()

		pf := &packetFeeder{tap: tap, cam: "pieza", codec: h264Codec}
		p1, p2, p3, p4 := nal(0x41, 1), nal(0x41, 2), nal(0x41, 3), nal(0x41, 4)
		idr1, idr2, idr3 := nal(0x65, 0xA1), nal(0x65, 0xA2), nal(0x65, 0xA3)

		pf.send(p1, 1000)
		pf.send(testSPS, 2000)
		pf.send(testPPS, 2000)
		pf.send(p2, 2500)
		pf.send(idr1, 3000)
		pf.send(p3, 4000)
		pf.send(idr2, 5000)
		pf.send(p4, 6000)
		pf.send(idr3, 7000)

		want := [][]byte{testSPS, testPPS, idr1, p3, testSPS, testPPS, idr2, p4, testSPS, testPPS, idr3}
		waitFor(t, "decoder input", func() bool { return len(decoderInput(dir)) >= len(want) })
		got := decoderInput(dir)
		if len(got) != len(want) {
			t.Fatalf("decoder got %d NAL units, want %d", len(got), len(want))
		}
		for i := range want {
			if !bytes.Equal(got[i], want[i]) {
				t.Fatalf("NAL %d = %x, want %x", i, got[i], want[i])
			}
		}
		if keyframeRequests.Load() != 1 {
			t.Fatalf("keyframe requests = %d, want 1 (throttled)", keyframeRequests.Load())
		}

		snap, ok := tap.Latest("pieza")
		if !ok || snap.UpdatedAt.IsZero() {
			t.Fatalf("Latest = %+v, %v", snap, ok)
		}
		wantJPEG, _ := os.ReadFile(filepath.Join(dir, "frame.jpg")) //nolint:gosec // path built from t.TempDir
		if !bytes.Equal(snap.JPEG, wantJPEG) {
			t.Fatal("snapshot is not the JPEG the decoder printed")
		}
		snap.JPEG[0] = 0
		if again, _ := tap.Latest("pieza"); again.JPEG[0] == 0 {
			t.Fatal("Latest returned an aliased slice")
		}

		if err := tap.Close(); err != nil {
			t.Fatalf("Close: %v", err)
		}
		if _, ok := tap.Latest("pieza"); ok {
			t.Fatal("snapshot survived Close")
		}
	})

	t.Run("a sequence gap before the first IDR waits for the next keyframe", func(t *testing.T) {
		bin, dir := requireMockFFmpeg(t)
		var keyframeRequests atomic.Int32
		tap := NewSnapshotTap(SnapshotConfig{
			FPS:             2,
			FFmpegBin:       bin,
			RequestKeyframe: func(string) { keyframeRequests.Add(1) },
		})
		defer func() { _ = tap.Close() }()

		pf := &packetFeeder{tap: tap, cam: "pieza", codec: h264Codec}
		idr := nal(0x65, 0xA1)
		pf.send(testSPS, 1000)
		pf.send(testPPS, 1000)
		pf.skipSequence()
		pf.send(nal(0x41, 1), 2000)
		pf.send(idr, 3000)

		want := [][]byte{testSPS, testPPS, idr}
		waitFor(t, "decoder input", func() bool { return len(decoderInput(dir)) >= len(want) })
		got := decoderInput(dir)
		if len(got) != len(want) {
			t.Fatalf("decoder got %d NAL units, want %d", len(got), len(want))
		}
		for i := range want {
			if !bytes.Equal(got[i], want[i]) {
				t.Fatalf("NAL %d = %x, want %x", i, got[i], want[i])
			}
		}
		if keyframeRequests.Load() != 1 {
			t.Fatalf("keyframe requests = %d, want 1", keyframeRequests.Load())
		}
	})

	t.Run("a sequence gap with an active decoder drops orphan FU-A fragments and keeps later P-frames", func(t *testing.T) {
		bin, dir := requireMockFFmpeg(t)
		var keyframeRequests atomic.Int32
		tap := NewSnapshotTap(SnapshotConfig{
			FPS:             2,
			FFmpegBin:       bin,
			RequestKeyframe: func(string) { keyframeRequests.Add(1) },
		})
		defer func() { _ = tap.Close() }()

		pf := &packetFeeder{tap: tap, cam: "pieza", codec: h264Codec}
		idr1, idr2 := nal(0x65, 0xA1), nal(0x65, 0xA2)
		p3, p4 := nal(0x41, 3), nal(0x41, 4)
		fuStart := []byte{0x7C, 0x81, 9, 9}
		fuEnd := []byte{0x7C, 0x41, 9, 9}

		pf.send(testSPS, 1000)
		pf.send(testPPS, 1000)
		pf.send(idr1, 1000)
		pf.send(p3, 2000)
		pf.send(fuStart, 3000)
		pf.skipSequence()
		pf.send(fuEnd, 3000)
		pf.send(p4, 4000)
		pf.send(idr2, 5000)

		want := [][]byte{testSPS, testPPS, idr1, p3, p4, testSPS, testPPS, idr2}
		waitFor(t, "decoder input", func() bool { return len(decoderInput(dir)) >= len(want) })
		got := decoderInput(dir)
		if len(got) != len(want) {
			t.Fatalf("decoder got %d NAL units, want %d", len(got), len(want))
		}
		for i := range want {
			if !bytes.Equal(got[i], want[i]) {
				t.Fatalf("NAL %d = %x, want %x", i, got[i], want[i])
			}
		}
		if keyframeRequests.Load() != 1 {
			t.Fatalf("keyframe requests = %d, want 1", keyframeRequests.Load())
		}
	})

	t.Run("real ffmpeg decodes packetized H.264", func(t *testing.T) {
		bin, err := exec.LookPath("ffmpeg")
		if err != nil {
			t.Skip("ffmpeg not installed")
		}
		frames := encodeTestStream(t, bin)

		tap := NewSnapshotTap(SnapshotConfig{FPS: 5, FFmpegBin: bin})
		defer func() { _ = tap.Close() }()

		pf := &packetFeeder{tap: tap, cam: "living", codec: h264Codec}
		payloader := &codecs.H264Payloader{}
		for i, frame := range frames {
			ts := uint32(i) * 9000
			for _, payload := range payloader.Payload(1200, frame) {
				pf.send(payload, ts)
			}
			time.Sleep(100 * time.Millisecond)
		}

		waitFor(t, "snapshot", func() bool { _, ok := tap.Latest("living"); return ok })
		snap, _ := tap.Latest("living")
		img, err := jpeg.Decode(bytes.NewReader(snap.JPEG))
		if err != nil {
			t.Fatalf("snapshot does not decode: %v", err)
		}
		if b := img.Bounds(); b.Dx() != 320 || b.Dy() != 240 {
			t.Fatalf("snapshot size = %v, want 320x240", b)
		}
	})
}

// encodeTestStream returns one Annex-B access unit per frame, SPS/PPS leading each keyframe.
func encodeTestStream(t *testing.T, bin string) [][]byte {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, bin, "-hide_banner", "-loglevel", "error",
		"-f", "lavfi", "-i", "testsrc=size=320x240:rate=10", "-frames:v", "30",
		"-c:v", "libx264", "-preset", "ultrafast", "-bf", "0",
		"-x264-params", "keyint=5:min-keyint=5:scenecut=0:threads=1:aud=0",
		"-f", "h264", "pipe:1").Output() //nolint:gosec // test-only invocation of the local ffmpeg
	if err != nil || len(out) == 0 {
		t.Skipf("cannot encode H.264 test stream: %v", err)
	}

	var frames [][]byte
	var current []byte
	for _, n := range ExtractAnnexBNALUs(out) {
		typ := naluType(n)
		isSlice := typ == 1 || typ == nalTypeIDR
		startsAU := typ == nalTypeSPS || (isSlice && sliceEndsAU(current))
		if startsAU && len(current) > 0 {
			frames = append(frames, current)
			current = nil
		}
		current = appendAnnexB(current, n)
	}
	return append(frames, current)
}

func sliceEndsAU(au []byte) bool {
	for _, n := range ExtractAnnexBNALUs(au) {
		if t := naluType(n); t == 1 || t == nalTypeIDR {
			return true
		}
	}
	return false
}

func TestSnapshotTapIgnoresOtherCodecs(t *testing.T) {
	tap := NewSnapshotTap(SnapshotConfig{FFmpegBin: "does-not-exist"})
	defer func() { _ = tap.Close() }()
	pf := &packetFeeder{tap: tap, cam: "pieza", codec: webrtc.RTPCodecCapability{MimeType: webrtc.MimeTypeVP8}}
	pf.send([]byte{1, 2, 3}, 1)
	tap.OnVideoRTP("pieza", h264Codec, nil)

	tap.mu.Lock()
	defer tap.mu.Unlock()
	if len(tap.workers) != 0 {
		t.Fatalf("workers = %d, want 0", len(tap.workers))
	}
}

func TestSnapshotTapRetiresIdleCameras(t *testing.T) {
	bin, _ := requireMockFFmpeg(t)
	tap := NewSnapshotTap(SnapshotConfig{FFmpegBin: bin, IdleTimeout: time.Second})
	defer func() { _ = tap.Close() }()

	pf := &packetFeeder{tap: tap, cam: "pieza", codec: h264Codec}
	feedKeyframe := func(ts uint32) {
		pf.send(testSPS, ts)
		pf.send(testPPS, ts)
		pf.send(nal(0x65, 1), ts)
	}

	feedKeyframe(1000)
	waitFor(t, "first snapshot", func() bool { _, ok := tap.Latest("pieza"); return ok })
	waitFor(t, "idle retirement", func() bool { _, ok := tap.Latest("pieza"); return !ok })

	feedKeyframe(2000)
	waitFor(t, "snapshot after restart", func() bool { _, ok := tap.Latest("pieza"); return ok })
}

func TestSnapshotTapCloseWhileSending(t *testing.T) {
	tap := NewSnapshotTap(SnapshotConfig{FFmpegBin: "does-not-exist", IdleTimeout: time.Millisecond})
	var wg sync.WaitGroup
	for g := range 4 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			pf := &packetFeeder{tap: tap, cam: fmt.Sprintf("cam%d", g), codec: h264Codec}
			for i := range 2000 {
				pf.send(nal(0x41, byte(i)), uint32(i))
			}
		}()
	}
	time.Sleep(5 * time.Millisecond)
	if err := tap.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	wg.Wait()
	if err := tap.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}
}

func TestExtractAnnexBNALUs(t *testing.T) {
	stream := []byte{0, 0, 0, 1, 0x67, 1, 2, 0, 0, 1, 0x68, 3, 0, 0, 0, 1, 0x65, 4, 5}
	got := ExtractAnnexBNALUs(stream)
	want := [][]byte{{0x67, 1, 2}, {0x68, 3}, {0x65, 4, 5}}
	if len(got) != len(want) {
		t.Fatalf("got %x", got)
	}
	for i := range want {
		if !bytes.Equal(got[i], want[i]) {
			t.Fatalf("NAL %d = %x, want %x", i, got[i], want[i])
		}
	}
	if ExtractAnnexBNALUs([]byte{1, 2, 3}) != nil {
		t.Fatal("data without start codes must yield nothing")
	}
}
