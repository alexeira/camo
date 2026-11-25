package ingest

import (
	"context"
	"errors"
	"fmt"
	"log"
	"net"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"sync"
	"time"

	"camo/server/internal/relay"
	"github.com/pion/rtp"
	"github.com/pion/webrtc/v4"
)

type V4L2Config struct {
	CameraID         string
	Device           string
	VideoSize        string
	FPS              int
	BitrateKbps      int
	InputFormat      string
	FFmpegBin        string
	AudioDevice      string
	AudioFormat      string
	AudioBitrateKbps int
}

func ParseLocalCamSpec(spec string) (cameraID, device string, err error) {
	trimmed := strings.TrimSpace(spec)
	if trimmed == "" {
		return "", "", errors.New("local camera spec is empty")
	}
	if left, right, ok := strings.Cut(trimmed, ":"); ok {
		dev := strings.TrimSpace(right)
		if dev == "" {
			return "", "", fmt.Errorf("missing device path in %q", spec)
		}
		cam := strings.TrimSpace(left)
		if cam == "" {
			cam = "living"
		}
		return relay.NormalizeCameraID(cam), dev, nil
	}
	return "living", trimmed, nil
}

func H264Capability() webrtc.RTPCodecCapability {
	return webrtc.RTPCodecCapability{
		MimeType:    webrtc.MimeTypeH264,
		ClockRate:   90000,
		SDPFmtpLine: "level-asymmetry-allowed=1;packetization-mode=1;profile-level-id=42e01f",
	}
}

func OpusCapability() webrtc.RTPCodecCapability {
	return webrtc.RTPCodecCapability{
		MimeType:    webrtc.MimeTypeOpus,
		ClockRate:   48000,
		Channels:    2,
		SDPFmtpLine: "minptime=10;useinbandfec=1",
	}
}

func BuildFFmpegArgs(cfg V4L2Config, rtpPort int) []string {
	size := strings.TrimSpace(cfg.VideoSize)
	if size == "" {
		size = "1280x720"
	}
	fps := cfg.FPS
	if fps <= 0 {
		fps = 18
	}
	bitrate := cfg.BitrateKbps
	if bitrate <= 0 {
		bitrate = 1000
	}

	args := []string{
		"-hide_banner",
		"-loglevel", "warning",
		"-f", "v4l2",
	}
	if fmtName := strings.TrimSpace(cfg.InputFormat); fmtName != "" {
		args = append(args, "-input_format", fmtName)
	}
	gop := strconv.Itoa(fps * 2)
	bitrateStr := strconv.Itoa(bitrate) + "k"
	bufsizeStr := strconv.Itoa(bitrate*2) + "k"

	args = append(args,
		"-video_size", size,
		"-i", cfg.Device,
		"-an",
		"-r", strconv.Itoa(fps),
		"-c:v", "libx264",
		"-preset", "ultrafast",
		"-tune", "zerolatency",
		"-profile:v", "baseline",
		"-level", "3.1",
		"-pix_fmt", "yuv420p",
		"-b:v", bitrateStr,
		"-maxrate", bitrateStr,
		"-bufsize", bufsizeStr,
		"-g", gop,
		"-keyint_min", gop,
		"-sc_threshold", "0",
		"-payload_type", "96",
		"-f", "rtp",
		fmt.Sprintf("rtp://127.0.0.1:%d?pkt_size=1200", rtpPort),
	)
	return args
}

func BuildAudioFFmpegArgs(cfg V4L2Config, rtpPort int) []string {
	format := strings.TrimSpace(cfg.AudioFormat)
	if format == "" {
		format = "pulse"
	}
	bitrate := cfg.AudioBitrateKbps
	if bitrate <= 0 {
		bitrate = 48
	}
	return []string{
		"-hide_banner",
		"-loglevel", "warning",
		"-thread_queue_size", "1024",
		"-f", format,
		"-i", strings.TrimSpace(cfg.AudioDevice),
		"-vn",
		"-af", "aresample=async=1:first_pts=0",
		"-ar", "48000",
		"-ac", "2",
		"-c:a", "libopus",
		"-b:a", strconv.Itoa(bitrate) + "k",
		"-application", "lowdelay",
		"-frame_duration", "20",
		"-payload_type", "111",
		"-f", "rtp",
		fmt.Sprintf("rtp://127.0.0.1:%d?pkt_size=1200", rtpPort),
	}
}

func ServeUDPRTP(ctx context.Context, conn *net.UDPConn, src *relay.LocalSource) error {
	return serveUDPRTP(ctx, conn, src.WriteRTP)
}

func ServeUDPAudioRTP(ctx context.Context, conn *net.UDPConn, src *relay.LocalSource) error {
	return serveUDPRTP(ctx, conn, src.WriteAudioRTP)
}

func serveUDPRTP(ctx context.Context, conn *net.UDPConn, write func(*rtp.Packet) error) error {
	stop := context.AfterFunc(ctx, func() {
		_ = conn.Close()
	})
	defer stop()

	buf := make([]byte, 2048)
	for {
		n, _, err := conn.ReadFromUDP(buf)
		if err != nil {
			if ctx.Err() != nil {
				return nil
			}
			return err
		}
		var pkt rtp.Packet
		if err := pkt.Unmarshal(buf[:n]); err != nil {
			continue
		}
		if err := write(&pkt); err != nil {
			return err
		}
	}
}

func RunV4L2(ctx context.Context, hub *relay.Hub, cfg V4L2Config) error {
	if strings.TrimSpace(cfg.Device) == "" {
		return errors.New("V4L2 device is required")
	}
	ffmpegBin := strings.TrimSpace(cfg.FFmpegBin)
	if ffmpegBin == "" {
		ffmpegBin = "ffmpeg"
	}

	videoConn, rtpPort, err := listenLoopbackUDP()
	if err != nil {
		return fmt.Errorf("listen local RTP UDP: %w", err)
	}

	hasAudio := strings.TrimSpace(cfg.AudioDevice) != ""
	var audioConn *net.UDPConn
	var audioPort int
	var src *relay.LocalSource
	if hasAudio {
		audioConn, audioPort, err = listenLoopbackUDP()
		if err != nil {
			_ = videoConn.Close()
			return fmt.Errorf("listen local audio RTP UDP: %w", err)
		}
		src, err = hub.OpenLocalSourceWithAudio(cfg.CameraID, H264Capability(), OpusCapability())
		if err != nil {
			_ = audioConn.Close()
			_ = videoConn.Close()
			return fmt.Errorf("open local source with audio: %w", err)
		}
	} else {
		src, err = hub.OpenLocalSource(cfg.CameraID, H264Capability())
		if err != nil {
			_ = videoConn.Close()
			return fmt.Errorf("open local source: %w", err)
		}
	}

	serveCtx, cancelServe := context.WithCancel(ctx)
	var wg sync.WaitGroup
	defer func() {
		cancelServe()
		_ = videoConn.Close()
		if audioConn != nil {
			_ = audioConn.Close()
		}
		_ = src.Close()
		wg.Wait()
	}()

	wg.Add(1)
	go func() {
		defer wg.Done()
		if serveErr := ServeUDPRTP(serveCtx, videoConn, src); serveErr != nil && serveCtx.Err() == nil {
			log.Printf("local camera %s RTP reader error: %v", cfg.CameraID, serveErr)
		}
	}()

	if hasAudio {
		wg.Add(2)
		go func() {
			defer wg.Done()
			if serveErr := ServeUDPAudioRTP(serveCtx, audioConn, src); serveErr != nil && serveCtx.Err() == nil {
				log.Printf("local audio %s RTP reader error: %v", cfg.CameraID, serveErr)
			}
		}()
		audioArgs := BuildAudioFFmpegArgs(cfg, audioPort)
		log.Printf("starting local audio %s from %s (%s -> udp://127.0.0.1:%d)",
			relay.NormalizeCameraID(cfg.CameraID), cfg.AudioDevice, audioFormatOrDefault(cfg.AudioFormat), audioPort)
		go func() {
			defer wg.Done()
			runFFmpegLoop(serveCtx, ffmpegBin, fmt.Sprintf("local audio %s (%s)", cfg.CameraID, cfg.AudioDevice), audioArgs)
		}()
	}

	args := BuildFFmpegArgs(cfg, rtpPort)
	log.Printf("starting local camera %s from %s (%s @ %dfps -> udp://127.0.0.1:%d)",
		relay.NormalizeCameraID(cfg.CameraID), cfg.Device, cfg.VideoSize, cfg.FPS, rtpPort)

	runFFmpegLoop(serveCtx, ffmpegBin, fmt.Sprintf("local camera %s (%s)", cfg.CameraID, cfg.Device), args)
	return nil
}

func listenLoopbackUDP() (*net.UDPConn, int, error) {
	conn, err := net.ListenUDP("udp4", &net.UDPAddr{IP: net.IPv4(127, 0, 0, 1), Port: 0})
	if err != nil {
		return nil, 0, err
	}
	return conn, conn.LocalAddr().(*net.UDPAddr).Port, nil
}

func audioFormatOrDefault(raw string) string {
	if f := strings.TrimSpace(raw); f != "" {
		return f
	}
	return "pulse"
}

func runFFmpegLoop(ctx context.Context, ffmpegBin, label string, args []string) {
	for {
		if ctx.Err() != nil {
			return
		}
		// #nosec G204 -- local operator binary and validated ffmpeg flags
		cmd := exec.CommandContext(ctx, ffmpegBin, args...)
		cmd.Stderr = os.Stderr
		runErr := cmd.Run()
		if ctx.Err() != nil {
			return
		}
		log.Printf("%s exited (%v); retrying in 3s", label, runErr)
		select {
		case <-ctx.Done():
			return
		case <-time.After(3 * time.Second):
		}
	}
}
