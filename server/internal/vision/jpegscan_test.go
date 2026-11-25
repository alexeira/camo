package vision

import (
	"bufio"
	"bytes"
	"image"
	"image/color"
	"image/jpeg"
	"io"
	"math/rand"
	"testing"
)

type chunkReader struct {
	data []byte
	next func() int
}

func (r *chunkReader) Read(p []byte) (int, error) {
	if len(r.data) == 0 {
		return 0, io.EOF
	}
	n := min(r.next(), len(p), len(r.data))
	copy(p, r.data[:n])
	r.data = r.data[n:]
	return n, nil
}

func noisyJPEG(t *testing.T, rng *rand.Rand, w, h int) []byte {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := range h {
		for x := range w {
			img.Set(x, y, color.RGBA{uint8(rng.Intn(256)), uint8(rng.Intn(256)), uint8(rng.Intn(256)), 255})
		}
	}
	var buf bytes.Buffer
	if err := jpeg.Encode(&buf, img, &jpeg.Options{Quality: 90}); err != nil {
		t.Fatalf("jpeg.Encode: %v", err)
	}
	return buf.Bytes()
}

// SOI, APP1 carrying a fake FF D9, SOS with stuffed FF 00 and RST0, then fill bytes and EOI.
var syntheticJPEG = []byte{
	0xFF, 0xD8,
	0xFF, 0xE1, 0x00, 0x06, 0xFF, 0xD9, 0xAA, 0xBB,
	0xFF, 0xDA, 0x00, 0x04, 0x01, 0x02,
	0x11, 0x22, 0xFF, 0x00, 0x33, 0xFF, 0xD0, 0x44, 0x55,
	0xFF, 0xFF, 0xD9,
}

func scanAll(t *testing.T, r io.Reader) [][]byte {
	t.Helper()
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 0, 64), 1<<20)
	sc.Split(ScanJPEGFrames)
	var frames [][]byte
	for sc.Scan() {
		frames = append(frames, append([]byte(nil), sc.Bytes()...))
	}
	if err := sc.Err(); err != nil {
		t.Fatalf("scan: %v", err)
	}
	return frames
}

func TestScanJPEGFrames(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	frames := [][]byte{
		noisyJPEG(t, rng, 64, 48),
		syntheticJPEG,
		noisyJPEG(t, rng, 32, 32),
		noisyJPEG(t, rng, 100, 20),
	}
	if !bytes.Contains(frames[0], []byte{0xFF, 0x00}) {
		t.Fatal("test image has no stuffed FF 00; pick another seed")
	}

	stream := append([]byte{0x00, 0xFF, 0x12, 0xFF}, frames[0]...)
	for _, f := range frames[1:] {
		stream = append(stream, f...)
	}

	chunkSizes := map[string]func() int{
		"one byte": func() int { return 1 },
		"seven":    func() int { return 7 },
		"4096":     func() int { return 4096 },
		"random":   func() int { return 1 + rng.Intn(300) },
	}
	for name, next := range chunkSizes {
		t.Run(name, func(t *testing.T) {
			got := scanAll(t, &chunkReader{data: stream, next: next})
			if len(got) != len(frames) {
				t.Fatalf("got %d frames, want %d", len(got), len(frames))
			}
			for i := range frames {
				if !bytes.Equal(got[i], frames[i]) {
					t.Fatalf("frame %d differs (got %d bytes, want %d)", i, len(got[i]), len(frames[i]))
				}
			}
			for i, f := range got {
				if i == 1 {
					continue
				}
				if _, err := jpeg.Decode(bytes.NewReader(f)); err != nil {
					t.Fatalf("frame %d does not decode: %v", i, err)
				}
			}
		})
	}

	t.Run("truncated trailing frame is dropped", func(t *testing.T) {
		cut := append(append([]byte(nil), frames[0]...), frames[2][:len(frames[2])/2]...)
		got := scanAll(t, bytes.NewReader(cut))
		if len(got) != 1 || !bytes.Equal(got[0], frames[0]) {
			t.Fatalf("got %d frames", len(got))
		}
	})

	t.Run("corrupt frame resyncs on the next SOI", func(t *testing.T) {
		broken := append([]byte{0xFF, 0xD8, 0x00, 0x01, 0x02}, frames[2]...)
		got := scanAll(t, bytes.NewReader(broken))
		if len(got) != 1 || !bytes.Equal(got[0], frames[2]) {
			t.Fatalf("got %d frames", len(got))
		}
	})
}
