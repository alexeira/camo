package vision

import (
	"bufio"
	"context"
	"fmt"
	"io"
	"log"
	"os/exec"
	"strconv"
	"time"
)

const (
	maxJPEGBytes     = 4 << 20
	decoderStopGrace = time.Second
)

type decoder struct {
	cancel context.CancelFunc
	stdin  io.WriteCloser
	done   chan struct{}
}

func ffmpegArgs(fps float64) []string {
	return []string{
		"-hide_banner", "-loglevel", "error",
		"-fflags", "nobuffer", "-flags", "low_delay",
		"-probesize", "262144", "-analyzeduration", "1",
		"-use_wallclock_as_timestamps", "1",
		"-f", "h264", "-i", "pipe:0",
		"-vf", "fps=" + strconv.FormatFloat(fps, 'f', -1, 64),
		"-q:v", "5",
		"-f", "image2pipe", "-vcodec", "mjpeg", "pipe:1",
	}
}

func startDecoder(ctx context.Context, bin string, fps float64, onFrame func([]byte)) (*decoder, error) {
	dctx, cancel := context.WithCancel(ctx)
	// #nosec G204 -- operator-provided binary and fixed ffmpeg flags
	cmd := exec.CommandContext(dctx, bin, ffmpegArgs(fps)...)
	cmd.Stderr = log.Writer()
	stdin, err := cmd.StdinPipe()
	if err != nil {
		cancel()
		return nil, err
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		cancel()
		return nil, err
	}
	if err := cmd.Start(); err != nil {
		cancel()
		return nil, fmt.Errorf("start %s: %w", bin, err)
	}

	d := &decoder{cancel: cancel, stdin: stdin, done: make(chan struct{})}
	go func() {
		defer close(d.done)
		readFrames(stdout, onFrame)
		cancel()
		_ = cmd.Wait()
	}()
	return d, nil
}

func readFrames(r io.Reader, onFrame func([]byte)) {
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 64<<10), maxJPEGBytes)
	sc.Split(ScanJPEGFrames)
	for sc.Scan() {
		onFrame(sc.Bytes())
	}
}

func (d *decoder) write(p []byte) error {
	_, err := d.stdin.Write(p)
	return err
}

func (d *decoder) stop() {
	_ = d.stdin.Close()
	select {
	case <-d.done:
	case <-time.After(decoderStopGrace):
	}
	d.cancel()
	<-d.done
}
