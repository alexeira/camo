package ingest_test

import (
	"bytes"
	"context"
	"net"
	"slices"
	"sync"
	"testing"
	"time"

	"camo/server/internal/ingest"
	"camo/server/internal/relay"
	"github.com/pion/rtp"
	"github.com/pion/webrtc/v4"
)

type spyTap struct {
	mu      sync.Mutex
	camID   string
	payload []byte
}

func (s *spyTap) OnVideoRTP(cameraID string, _ webrtc.RTPCodecCapability, pkt *rtp.Packet) {
	s.mu.Lock()
	if s.payload == nil {
		s.camID = cameraID
		s.payload = append([]byte(nil), pkt.Payload...)
	}
	s.mu.Unlock()
}

type audioSpyTap struct {
	mu      sync.Mutex
	payload []byte
}

func (a *audioSpyTap) OnAudioRTP(_ string, _ webrtc.RTPCodecCapability, pkt *rtp.Packet) {
	a.mu.Lock()
	if a.payload == nil {
		a.payload = append([]byte(nil), pkt.Payload...)
	}
	a.mu.Unlock()
}

func (a *audioSpyTap) got() []byte {
	a.mu.Lock()
	defer a.mu.Unlock()
	return append([]byte(nil), a.payload...)
}

func (s *spyTap) got() (string, []byte) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.camID, append([]byte(nil), s.payload...)
}

func TestParseLocalCamSpec(t *testing.T) {
	cam, dev, err := ingest.ParseLocalCamSpec("living:/dev/video0")
	if err != nil || cam != "living" || dev != "/dev/video0" {
		t.Fatalf("got (%q, %q, %v)", cam, dev, err)
	}

	cam, dev, err = ingest.ParseLocalCamSpec("/dev/video2")
	if err != nil || cam != "living" || dev != "/dev/video2" {
		t.Fatalf("default cam got (%q, %q, %v)", cam, dev, err)
	}

	if _, _, err := ingest.ParseLocalCamSpec("living:"); err == nil {
		t.Fatal("expected error for missing device path")
	}
}

func TestBuildFFmpegArgs(t *testing.T) {
	args := ingest.BuildFFmpegArgs(ingest.V4L2Config{
		CameraID:    "living",
		Device:      "/dev/video0",
		VideoSize:   "1280x720",
		FPS:         18,
		BitrateKbps: 1000,
		InputFormat: "mjpeg",
	}, 51234)

	for _, want := range []string{
		"-f", "v4l2",
		"-input_format", "mjpeg",
		"-i", "/dev/video0",
		"-r", "18",
		"-c:v", "libx264",
		"rtp://127.0.0.1:51234?pkt_size=1200",
	} {
		if !slices.Contains(args, want) {
			t.Fatalf("missing arg %q in %v", want, args)
		}
	}
}

func TestBuildAudioFFmpegArgs(t *testing.T) {
	args := ingest.BuildAudioFFmpegArgs(ingest.V4L2Config{
		AudioDevice:      "default",
		AudioFormat:      "pulse",
		AudioBitrateKbps: 48,
	}, 51235)

	want := []string{
		"-hide_banner", "-loglevel", "warning",
		"-thread_queue_size", "1024",
		"-f", "pulse",
		"-i", "default",
		"-vn",
		"-af", "aresample=async=1:first_pts=0",
		"-ar", "48000",
		"-ac", "2",
		"-c:a", "libopus",
		"-b:a", "48k",
		"-application", "lowdelay",
		"-frame_duration", "20",
		"-payload_type", "111",
		"-f", "rtp",
		"rtp://127.0.0.1:51235?pkt_size=1200",
	}
	if !slices.Equal(args, want) {
		t.Fatalf("args = %v\nwant   %v", args, want)
	}

	defaults := ingest.BuildAudioFFmpegArgs(ingest.V4L2Config{AudioDevice: "default"}, 1)
	if !slices.Contains(defaults, "pulse") || !slices.Contains(defaults, "48k") {
		t.Fatalf("defaults not applied: %v", defaults)
	}
}

func TestServeUDPRTPToWebRTCViewer(t *testing.T) {
	hub, err := relay.NewHub(relay.Config{})
	if err != nil {
		t.Fatalf("NewHub: %v", err)
	}
	defer func() {
		_ = hub.Close()
	}()

	tap := &spyTap{}
	hub.RegisterTap("test", tap)

	src, err := hub.OpenLocalSource("living", ingest.H264Capability())
	if err != nil {
		t.Fatalf("OpenLocalSource: %v", err)
	}
	defer func() {
		_ = src.Close()
	}()

	conn, err := net.ListenUDP("udp4", &net.UDPAddr{IP: net.IPv4(127, 0, 0, 1), Port: 0})
	if err != nil {
		t.Fatalf("ListenUDP: %v", err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	go func() {
		_ = ingest.ServeUDPRTP(ctx, conn, src)
	}()

	viewerPC, err := webrtc.NewPeerConnection(webrtc.Configuration{})
	if err != nil {
		t.Fatalf("NewPeerConnection: %v", err)
	}
	defer func() {
		_ = viewerPC.Close()
	}()
	if _, err := viewerPC.AddTransceiverFromKind(
		webrtc.RTPCodecTypeVideo,
		webrtc.RTPTransceiverInit{Direction: webrtc.RTPTransceiverDirectionRecvonly},
	); err != nil {
		t.Fatalf("AddTransceiver: %v", err)
	}

	var mu sync.Mutex
	var recvPayload []byte
	viewerPC.OnTrack(func(remoteTrack *webrtc.TrackRemote, _ *webrtc.RTPReceiver) {
		pkt, _, readErr := remoteTrack.ReadRTP()
		if readErr != nil {
			return
		}
		mu.Lock()
		recvPayload = append([]byte(nil), pkt.Payload...)
		mu.Unlock()
	})

	offer, err := viewerPC.CreateOffer(nil)
	if err != nil {
		t.Fatalf("CreateOffer: %v", err)
	}
	gather := webrtc.GatheringCompletePromise(viewerPC)
	if err := viewerPC.SetLocalDescription(offer); err != nil {
		t.Fatalf("SetLocalDescription: %v", err)
	}
	<-gather

	answer, err := hub.HandleView(ctx, "living", *viewerPC.LocalDescription())
	if err != nil {
		t.Fatalf("HandleView: %v", err)
	}
	if err := viewerPC.SetRemoteDescription(answer); err != nil {
		t.Fatalf("SetRemoteDescription: %v", err)
	}

	sender, err := net.DialUDP("udp4", nil, conn.LocalAddr().(*net.UDPAddr))
	if err != nil {
		t.Fatalf("DialUDP: %v", err)
	}
	defer func() {
		_ = sender.Close()
	}()

	wantPayload := []byte{0x65, 0x88, 0x84, 0x21, 0xDE, 0xAD}
	var seq uint16 = 1
	var ts uint32 = 3000
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		raw, err := (&rtp.Packet{
			Header: rtp.Header{
				Version:        2,
				PayloadType:    96,
				SequenceNumber: seq,
				Timestamp:      ts,
				SSRC:           0xCAFEBABE,
			},
			Payload: wantPayload,
		}).Marshal()
		if err != nil {
			t.Fatalf("Marshal RTP: %v", err)
		}
		_, _ = sender.Write(raw)
		seq++
		ts += 3000

		mu.Lock()
		got := append([]byte(nil), recvPayload...)
		mu.Unlock()
		tapCam, tapGot := tap.got()
		if bytes.Equal(got, wantPayload) && tapCam == "living" && bytes.Equal(tapGot, wantPayload) {
			return
		}
		time.Sleep(25 * time.Millisecond)
	}

	t.Fatal("timed out waiting for viewer and PacketTap to receive UDP RTP payload")
}

func listenLoopback(t *testing.T) *net.UDPConn {
	t.Helper()
	conn, err := net.ListenUDP("udp4", &net.UDPAddr{IP: net.IPv4(127, 0, 0, 1), Port: 0})
	if err != nil {
		t.Fatalf("ListenUDP: %v", err)
	}
	return conn
}

func sendRTP(t *testing.T, to *net.UDPConn, seq uint16, ts uint32, pt uint8, ssrc uint32, payload []byte) {
	t.Helper()
	raw, err := (&rtp.Packet{
		Header: rtp.Header{
			Version:        2,
			PayloadType:    pt,
			SequenceNumber: seq,
			Timestamp:      ts,
			SSRC:           ssrc,
		},
		Payload: payload,
	}).Marshal()
	if err != nil {
		t.Fatalf("Marshal RTP: %v", err)
	}
	sender, err := net.DialUDP("udp4", nil, to.LocalAddr().(*net.UDPAddr))
	if err != nil {
		t.Fatalf("DialUDP: %v", err)
	}
	defer func() { _ = sender.Close() }()
	_, _ = sender.Write(raw)
}

func TestServeUDPAudioRTPToWebRTCViewer(t *testing.T) {
	hub, err := relay.NewHub(relay.Config{})
	if err != nil {
		t.Fatalf("NewHub: %v", err)
	}
	defer func() { _ = hub.Close() }()

	videoTap := &spyTap{}
	audioTap := &audioSpyTap{}
	hub.RegisterTap("test", videoTap)
	hub.RegisterAudioTap("test", audioTap)

	src, err := hub.OpenLocalSourceWithAudio("pieza", ingest.H264Capability(), ingest.OpusCapability())
	if err != nil {
		t.Fatalf("OpenLocalSourceWithAudio: %v", err)
	}
	defer func() { _ = src.Close() }()

	videoConn := listenLoopback(t)
	audioConn := listenLoopback(t)

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	go func() { _ = ingest.ServeUDPRTP(ctx, videoConn, src) }()
	go func() { _ = ingest.ServeUDPAudioRTP(ctx, audioConn, src) }()

	viewerPC, err := webrtc.NewPeerConnection(webrtc.Configuration{})
	if err != nil {
		t.Fatalf("NewPeerConnection: %v", err)
	}
	defer func() { _ = viewerPC.Close() }()
	for _, kind := range []webrtc.RTPCodecType{webrtc.RTPCodecTypeVideo, webrtc.RTPCodecTypeAudio} {
		if _, err := viewerPC.AddTransceiverFromKind(kind, webrtc.RTPTransceiverInit{Direction: webrtc.RTPTransceiverDirectionRecvonly}); err != nil {
			t.Fatalf("AddTransceiver: %v", err)
		}
	}

	var mu sync.Mutex
	var gotVideo, gotAudio []byte
	viewerPC.OnTrack(func(remoteTrack *webrtc.TrackRemote, _ *webrtc.RTPReceiver) {
		pkt, _, readErr := remoteTrack.ReadRTP()
		if readErr != nil {
			return
		}
		mu.Lock()
		if remoteTrack.Kind() == webrtc.RTPCodecTypeAudio {
			gotAudio = append([]byte(nil), pkt.Payload...)
		} else {
			gotVideo = append([]byte(nil), pkt.Payload...)
		}
		mu.Unlock()
	})

	offer, err := viewerPC.CreateOffer(nil)
	if err != nil {
		t.Fatalf("CreateOffer: %v", err)
	}
	gather := webrtc.GatheringCompletePromise(viewerPC)
	if err := viewerPC.SetLocalDescription(offer); err != nil {
		t.Fatalf("SetLocalDescription: %v", err)
	}
	<-gather

	answer, err := hub.HandleView(ctx, "pieza", *viewerPC.LocalDescription())
	if err != nil {
		t.Fatalf("HandleView: %v", err)
	}
	if err := viewerPC.SetRemoteDescription(answer); err != nil {
		t.Fatalf("SetRemoteDescription: %v", err)
	}

	videoPayload := []byte{0x65, 0x88, 0x84, 0x21, 0xDE, 0xAD}
	audioPayload := []byte{0xFC, 0xFF, 0xFE, 0x01}
	var seq uint16 = 1
	var ts uint32 = 960
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		sendRTP(t, videoConn, seq, ts*3, 96, 0xCAFEBABE, videoPayload)
		sendRTP(t, audioConn, seq, ts, 111, 0xFEEDF00D, audioPayload)
		seq++
		ts += 960

		mu.Lock()
		viewerOK := bytes.Equal(gotVideo, videoPayload) && bytes.Equal(gotAudio, audioPayload)
		mu.Unlock()
		_, tapVideo := videoTap.got()
		if viewerOK && bytes.Equal(tapVideo, videoPayload) && bytes.Equal(audioTap.got(), audioPayload) {
			return
		}
		time.Sleep(25 * time.Millisecond)
	}

	t.Fatal("timed out waiting for viewer and taps to receive UDP video and audio")
}
