package relay_test

import (
	"bytes"
	"context"
	"errors"
	"net"
	"sync"
	"testing"
	"time"

	"camo/server/internal/relay"
	"github.com/pion/rtp"
	"github.com/pion/webrtc/v4"
)

type spyTap struct {
	mu     sync.Mutex
	byCam  map[string][]*rtp.Packet
	codecs map[string]webrtc.RTPCodecCapability
}

func newSpyTap() *spyTap {
	return &spyTap{
		byCam:  make(map[string][]*rtp.Packet),
		codecs: make(map[string]webrtc.RTPCodecCapability),
	}
}

func (s *spyTap) OnVideoRTP(cameraID string, codec webrtc.RTPCodecCapability, pkt *rtp.Packet) {
	s.mu.Lock()
	s.codecs[cameraID] = codec
	s.byCam[cameraID] = append(s.byCam[cameraID], pkt)
	s.mu.Unlock()
}

func (s *spyTap) count(cameraID string) int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.byCam[cameraID])
}

func (s *spyTap) firstPayload(cameraID string) []byte {
	s.mu.Lock()
	defer s.mu.Unlock()
	pkts := s.byCam[cameraID]
	if len(pkts) == 0 {
		return nil
	}
	return append([]byte(nil), pkts[0].Payload...)
}

type audioSpyTap struct {
	mu      sync.Mutex
	payload []byte
	codec   webrtc.RTPCodecCapability
	camID   string
}

func (a *audioSpyTap) OnAudioRTP(cameraID string, codec webrtc.RTPCodecCapability, pkt *rtp.Packet) {
	a.mu.Lock()
	if a.payload == nil {
		a.camID = cameraID
		a.codec = codec
		a.payload = append([]byte(nil), pkt.Payload...)
	}
	a.mu.Unlock()
}

func (a *audioSpyTap) got() (string, webrtc.RTPCodecCapability, []byte) {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.camID, a.codec, append([]byte(nil), a.payload...)
}

func TestNormalizeCameraID(t *testing.T) {
	cases := map[string]string{
		"":               "default",
		"   ":            "default",
		"Living Comedor": "living-comedor",
		"Pieza_1!@#":     "pieza_1",
		"---Camara---":   "camara",
	}
	for in, want := range cases {
		if got := relay.NormalizeCameraID(in); got != want {
			t.Fatalf("NormalizeCameraID(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestHubOffline(t *testing.T) {
	hub, err := relay.NewHub(relay.Config{})
	if err != nil {
		t.Fatalf("NewHub: %v", err)
	}
	defer func() {
		_ = hub.Close()
	}()

	st := hub.Status()
	if st.Online || st.Viewers != 0 || len(st.Cameras) != 0 {
		t.Fatalf("unexpected initial status: %+v", st)
	}

	_, err = hub.HandleView(context.Background(), "pieza", webrtc.SessionDescription{
		Type: webrtc.SDPTypeOffer,
		SDP:  "v=0\r\n",
	})
	if !errors.Is(err, relay.ErrOffline) {
		t.Fatalf("expected ErrOffline, got %v", err)
	}
}

func TestHubUDPMux(t *testing.T) {
	probe, err := net.ListenUDP("udp4", &net.UDPAddr{IP: net.IPv4(127, 0, 0, 1), Port: 0})
	if err != nil {
		t.Fatalf("ListenUDP probe: %v", err)
	}
	port := probe.LocalAddr().(*net.UDPAddr).Port
	_ = probe.Close()

	hub, err := relay.NewHub(relay.Config{UDPPort: port})
	if err != nil {
		t.Fatalf("NewHub with UDPPort: %v", err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	payload := []byte{0x10, 0x00, 0x00, 0x01, 0x77}
	stopPub := startFakePublisher(t, ctx, hub, "living", 0x44444444, payload)
	defer stopPub()

	waitUntil(t, 5*time.Second, "living online over UDPMux", func() bool {
		return hub.Status().Online
	})
	recv := connectViewerAndWaitPayload(t, ctx, hub, "living")
	waitUntil(t, 5*time.Second, "viewer RTP over UDPMux", func() bool {
		return bytes.Equal(recv(), payload)
	})

	if err := hub.Close(); err != nil {
		t.Fatalf("Close hub: %v", err)
	}

	rebind, err := net.ListenUDP("udp4", &net.UDPAddr{Port: port})
	if err != nil {
		t.Fatalf("expected UDP port %d to be released after Close: %v", port, err)
	}
	_ = rebind.Close()
}

func TestHubMultiCameraForwardAndIsolation(t *testing.T) {
	hub, err := relay.NewHub(relay.Config{})
	if err != nil {
		t.Fatalf("NewHub: %v", err)
	}
	defer func() {
		_ = hub.Close()
	}()

	tap := newSpyTap()
	hub.RegisterTap("phase2-spy", tap)

	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()

	livingPayload := []byte{0x10, 0x00, 0x00, 0x01, 0xAA, 0x01}
	piezaPayload := []byte{0x10, 0x00, 0x00, 0x01, 0xBB, 0x02}

	stopLiving := startFakePublisher(t, ctx, hub, "living", 0x11111111, livingPayload)
	defer stopLiving()
	stopPieza := startFakePublisher(t, ctx, hub, "pieza", 0x22222222, piezaPayload)

	waitUntil(t, 5*time.Second, "both cameras online", func() bool {
		st := hub.Status()
		return st.Online && len(st.Cameras) == 2
	})

	livingViewerRecv := connectViewerAndWaitPayload(t, ctx, hub, "living")
	piezaViewerRecv := connectViewerAndWaitPayload(t, ctx, hub, "pieza")

	waitUntil(t, 5*time.Second, "living viewer RTP", func() bool { return len(livingViewerRecv()) > 0 })
	waitUntil(t, 5*time.Second, "pieza viewer RTP", func() bool { return len(piezaViewerRecv()) > 0 })
	waitUntil(t, 5*time.Second, "tap living & pieza", func() bool {
		return tap.count("living") > 0 && tap.count("pieza") > 0
	})

	if got := livingViewerRecv(); !bytes.Equal(got, livingPayload) {
		t.Fatalf("living payload mismatch: got %x want %x", got, livingPayload)
	}
	if got := piezaViewerRecv(); !bytes.Equal(got, piezaPayload) {
		t.Fatalf("pieza payload mismatch: got %x want %x", got, piezaPayload)
	}
	if got := tap.firstPayload("living"); !bytes.Equal(got, livingPayload) {
		t.Fatalf("tap living mismatch: got %x want %x", got, livingPayload)
	}
	if got := tap.firstPayload("pieza"); !bytes.Equal(got, piezaPayload) {
		t.Fatalf("tap pieza mismatch: got %x want %x", got, piezaPayload)
	}

	// Replacing pieza must not drop living or living's viewer.
	stopPieza()
	stopPieza2 := startFakePublisher(t, ctx, hub, "pieza", 0x33333333, []byte{0x10, 0x00, 0x00, 0x02, 0xCC})
	defer stopPieza2()

	waitUntil(t, 5*time.Second, "living preserved while pieza replaced", func() bool {
		st := hub.Status()
		if len(st.Cameras) != 2 {
			return false
		}
		for _, c := range st.Cameras {
			if c.ID == "living" {
				return c.Online && c.Viewers == 1
			}
		}
		return false
	})
}

func startFakePublisher(t *testing.T, ctx context.Context, hub *relay.Hub, camID string, ssrc uint32, payload []byte) func() {
	t.Helper()
	pubPC, err := webrtc.NewPeerConnection(webrtc.Configuration{})
	if err != nil {
		t.Fatalf("new pub pc (%s): %v", camID, err)
	}

	pubTrack, err := webrtc.NewTrackLocalStaticRTP(webrtc.RTPCodecCapability{MimeType: webrtc.MimeTypeVP8}, "video", "camo-"+camID)
	if err != nil {
		t.Fatalf("new pub track (%s): %v", camID, err)
	}
	if _, err := pubPC.AddTrack(pubTrack); err != nil {
		t.Fatalf("pub AddTrack (%s): %v", camID, err)
	}

	offer, err := pubPC.CreateOffer(nil)
	if err != nil {
		t.Fatalf("pub CreateOffer (%s): %v", camID, err)
	}
	gather := webrtc.GatheringCompletePromise(pubPC)
	if err := pubPC.SetLocalDescription(offer); err != nil {
		t.Fatalf("pub SetLocalDescription (%s): %v", camID, err)
	}
	<-gather

	answer, err := hub.HandlePublish(ctx, camID, *pubPC.LocalDescription())
	if err != nil {
		t.Fatalf("HandlePublish (%s): %v", camID, err)
	}
	if err := pubPC.SetRemoteDescription(answer); err != nil {
		t.Fatalf("pub SetRemoteDescription (%s): %v", camID, err)
	}

	stop := make(chan struct{})
	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		ticker := time.NewTicker(20 * time.Millisecond)
		defer ticker.Stop()
		var seq uint16 = 1
		var ts uint32 = 3000
		for {
			select {
			case <-stop:
				return
			case <-ticker.C:
				_ = pubTrack.WriteRTP(&rtp.Packet{
					Header: rtp.Header{
						Version:        2,
						PayloadType:    96,
						SequenceNumber: seq,
						Timestamp:      ts,
						SSRC:           ssrc,
					},
					Payload: append([]byte(nil), payload...),
				})
				seq++
				ts += 3000
			}
		}
	}()

	var once sync.Once
	return func() {
		once.Do(func() {
			close(stop)
			wg.Wait()
			_ = pubPC.Close()
		})
	}
}

func connectViewerAndWaitPayload(t *testing.T, ctx context.Context, hub *relay.Hub, camID string) func() []byte {
	t.Helper()
	pc, err := webrtc.NewPeerConnection(webrtc.Configuration{})
	if err != nil {
		t.Fatalf("new viewer pc (%s): %v", camID, err)
	}
	t.Cleanup(func() {
		_ = pc.Close()
	})

	if _, err := pc.AddTransceiverFromKind(
		webrtc.RTPCodecTypeVideo,
		webrtc.RTPTransceiverInit{Direction: webrtc.RTPTransceiverDirectionRecvonly},
	); err != nil {
		t.Fatalf("viewer AddTransceiver (%s): %v", camID, err)
	}

	var mu sync.Mutex
	var first []byte
	pc.OnTrack(func(remoteTrack *webrtc.TrackRemote, _ *webrtc.RTPReceiver) {
		pkt, _, readErr := remoteTrack.ReadRTP()
		if readErr != nil {
			return
		}
		mu.Lock()
		first = append([]byte(nil), pkt.Payload...)
		mu.Unlock()
	})

	offer, err := pc.CreateOffer(nil)
	if err != nil {
		t.Fatalf("viewer CreateOffer (%s): %v", camID, err)
	}
	gather := webrtc.GatheringCompletePromise(pc)
	if err := pc.SetLocalDescription(offer); err != nil {
		t.Fatalf("viewer SetLocalDescription (%s): %v", camID, err)
	}
	<-gather

	answer, err := hub.HandleView(ctx, camID, *pc.LocalDescription())
	if err != nil {
		t.Fatalf("HandleView (%s): %v", camID, err)
	}
	if err := pc.SetRemoteDescription(answer); err != nil {
		t.Fatalf("viewer SetRemoteDescription (%s): %v", camID, err)
	}

	return func() []byte {
		mu.Lock()
		defer mu.Unlock()
		return append([]byte(nil), first...)
	}
}

func waitUntil(t *testing.T, timeout time.Duration, desc string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		if cond() {
			return
		}
		time.Sleep(25 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for %s", desc)
}

var (
	videoThenAudio = []webrtc.RTPCodecType{webrtc.RTPCodecTypeVideo, webrtc.RTPCodecTypeAudio}
	audioThenVideo = []webrtc.RTPCodecType{webrtc.RTPCodecTypeAudio, webrtc.RTPCodecTypeVideo}
	videoOnly      = []webrtc.RTPCodecType{webrtc.RTPCodecTypeVideo}

	opusCodec = webrtc.RTPCodecCapability{MimeType: webrtc.MimeTypeOpus, ClockRate: 48000, Channels: 2}
	vp8Codec  = webrtc.RTPCodecCapability{MimeType: webrtc.MimeTypeVP8}

	testVideoPayload = []byte{0x10, 0x00, 0x00, 0x01, 0xA1}
	testAudioPayload = []byte{0xFC, 0xFF, 0xFE, 0x42}
)

func orderName(order []webrtc.RTPCodecType) string {
	name := ""
	for i, k := range order {
		if i > 0 {
			name += "+"
		}
		name += k.String()
	}
	return name
}

func trackFor(t *testing.T, kind webrtc.RTPCodecType, camID string) *webrtc.TrackLocalStaticRTP {
	t.Helper()
	codec, id := vp8Codec, "video"
	if kind == webrtc.RTPCodecTypeAudio {
		codec, id = opusCodec, "audio"
	}
	track, err := webrtc.NewTrackLocalStaticRTP(codec, id, "camo-"+camID)
	if err != nil {
		t.Fatalf("NewTrackLocalStaticRTP: %v", err)
	}
	return track
}

func newPacket(seq uint16, ts uint32, pt uint8, ssrc uint32, payload []byte) *rtp.Packet {
	return &rtp.Packet{
		Header: rtp.Header{
			Version:        2,
			PayloadType:    pt,
			SequenceNumber: seq,
			Timestamp:      ts,
			SSRC:           ssrc,
		},
		Payload: append([]byte(nil), payload...),
	}
}

func offerFrom(t *testing.T, pc *webrtc.PeerConnection) webrtc.SessionDescription {
	t.Helper()
	offer, err := pc.CreateOffer(nil)
	if err != nil {
		t.Fatalf("CreateOffer: %v", err)
	}
	gather := webrtc.GatheringCompletePromise(pc)
	if err := pc.SetLocalDescription(offer); err != nil {
		t.Fatalf("SetLocalDescription: %v", err)
	}
	<-gather
	return *pc.LocalDescription()
}

type signalFunc func(ctx context.Context, id string, offer webrtc.SessionDescription) (webrtc.SessionDescription, error)

func startAVPublisher(t *testing.T, ctx context.Context, hub *relay.Hub, camID string, order []webrtc.RTPCodecType) func() {
	t.Helper()
	return startPublisherVia(t, ctx, hub.HandlePublish, camID, order)
}

func startPublisherVia(t *testing.T, ctx context.Context, publish signalFunc, camID string, order []webrtc.RTPCodecType) func() {
	t.Helper()
	pc, err := webrtc.NewPeerConnection(webrtc.Configuration{})
	if err != nil {
		t.Fatalf("new pub pc: %v", err)
	}
	tracks := make(map[webrtc.RTPCodecType]*webrtc.TrackLocalStaticRTP)
	for _, kind := range order {
		track := trackFor(t, kind, camID)
		tracks[kind] = track
		if _, err := pc.AddTrack(track); err != nil {
			t.Fatalf("pub AddTrack: %v", err)
		}
	}

	answer, err := publish(ctx, camID, offerFrom(t, pc))
	if err != nil {
		t.Fatalf("publish: %v", err)
	}
	if err := pc.SetRemoteDescription(answer); err != nil {
		t.Fatalf("pub SetRemoteDescription: %v", err)
	}

	stop := make(chan struct{})
	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		ticker := time.NewTicker(20 * time.Millisecond)
		defer ticker.Stop()
		var seq uint16 = 1
		var ts uint32 = 3000
		for {
			select {
			case <-stop:
				return
			case <-ticker.C:
				if track := tracks[webrtc.RTPCodecTypeVideo]; track != nil {
					_ = track.WriteRTP(newPacket(seq, ts, 96, 0xAAAA0001, testVideoPayload))
				}
				if track := tracks[webrtc.RTPCodecTypeAudio]; track != nil {
					_ = track.WriteRTP(newPacket(seq, ts, 111, 0xAAAA0002, testAudioPayload))
				}
				seq++
				ts += 960
			}
		}
	}()

	var once sync.Once
	return func() {
		once.Do(func() {
			close(stop)
			wg.Wait()
			_ = pc.Close()
		})
	}
}

type viewerRecv struct {
	pc    *webrtc.PeerConnection
	mu    sync.Mutex
	video []byte
	audio []byte
}

func (v *viewerRecv) snapshot() (video, audio []byte) {
	v.mu.Lock()
	defer v.mu.Unlock()
	return append([]byte(nil), v.video...), append([]byte(nil), v.audio...)
}

func connectAVViewer(t *testing.T, ctx context.Context, hub *relay.Hub, camID string, order []webrtc.RTPCodecType) *viewerRecv {
	t.Helper()
	return connectViewerVia(t, ctx, hub.HandleView, camID, order)
}

func connectViewerVia(t *testing.T, ctx context.Context, view signalFunc, camID string, order []webrtc.RTPCodecType) *viewerRecv {
	t.Helper()
	pc, err := webrtc.NewPeerConnection(webrtc.Configuration{})
	if err != nil {
		t.Fatalf("new viewer pc: %v", err)
	}
	t.Cleanup(func() { _ = pc.Close() })

	for _, kind := range order {
		if _, err := pc.AddTransceiverFromKind(kind, webrtc.RTPTransceiverInit{Direction: webrtc.RTPTransceiverDirectionRecvonly}); err != nil {
			t.Fatalf("viewer AddTransceiver: %v", err)
		}
	}

	recv := &viewerRecv{pc: pc}
	pc.OnTrack(func(remoteTrack *webrtc.TrackRemote, _ *webrtc.RTPReceiver) {
		pkt, _, readErr := remoteTrack.ReadRTP()
		if readErr != nil {
			return
		}
		recv.mu.Lock()
		if remoteTrack.Kind() == webrtc.RTPCodecTypeAudio {
			recv.audio = append([]byte(nil), pkt.Payload...)
		} else {
			recv.video = append([]byte(nil), pkt.Payload...)
		}
		recv.mu.Unlock()
	})

	answer, err := view(ctx, camID, offerFrom(t, pc))
	if err != nil {
		t.Fatalf("view: %v", err)
	}
	if err := pc.SetRemoteDescription(answer); err != nil {
		t.Fatalf("viewer SetRemoteDescription: %v", err)
	}
	return recv
}

func cameraStatus(t *testing.T, hub *relay.Hub, camID string) relay.CameraStatus {
	t.Helper()
	for _, c := range hub.Status().Cameras {
		if c.ID == camID {
			return c
		}
	}
	return relay.CameraStatus{}
}

func newTestHub(t *testing.T) *relay.Hub {
	t.Helper()
	hub, err := relay.NewHub(relay.Config{})
	if err != nil {
		t.Fatalf("NewHub: %v", err)
	}
	t.Cleanup(func() { _ = hub.Close() })
	return hub
}

func TestHubRemoteAudioVideoAllOrders(t *testing.T) {
	for _, pubOrder := range [][]webrtc.RTPCodecType{videoThenAudio, audioThenVideo} {
		for _, viewOrder := range [][]webrtc.RTPCodecType{videoThenAudio, audioThenVideo} {
			t.Run("pub="+orderName(pubOrder)+"/view="+orderName(viewOrder), func(t *testing.T) {
				hub := newTestHub(t)
				audioTap := &audioSpyTap{}
				hub.RegisterAudioTap("spy", audioTap)

				ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
				defer cancel()

				stop := startAVPublisher(t, ctx, hub, "comedor", pubOrder)
				defer stop()

				waitUntil(t, 5*time.Second, "camera online with audio", func() bool {
					c := cameraStatus(t, hub, "comedor")
					return c.Online && c.HasAudio
				})
				recv := connectAVViewer(t, ctx, hub, "comedor", viewOrder)

				waitUntil(t, 5*time.Second, "viewer video and audio", func() bool {
					v, a := recv.snapshot()
					return bytes.Equal(v, testVideoPayload) && bytes.Equal(a, testAudioPayload)
				})
				waitUntil(t, 5*time.Second, "audio tap", func() bool {
					_, _, p := audioTap.got()
					return bytes.Equal(p, testAudioPayload)
				})

				camID, codec, _ := audioTap.got()
				if camID != "comedor" || codec.MimeType != webrtc.MimeTypeOpus {
					t.Fatalf("audio tap got cam=%q codec=%q", camID, codec.MimeType)
				}
				c := cameraStatus(t, hub, "comedor")
				if !c.HasAudio || c.AudioCodec != webrtc.MimeTypeOpus || c.AudioPackets == 0 || c.Packets == 0 {
					t.Fatalf("unexpected status: %+v", c)
				}
			})
		}
	}
}

func TestHubVideoOnlyPublisherAudioViewer(t *testing.T) {
	hub := newTestHub(t)
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()

	stop := startAVPublisher(t, ctx, hub, "comedor", videoOnly)
	defer stop()
	waitUntil(t, 5*time.Second, "camera online", func() bool { return cameraStatus(t, hub, "comedor").Online })

	recv := connectAVViewer(t, ctx, hub, "comedor", videoThenAudio)
	waitUntil(t, 5*time.Second, "viewer video", func() bool {
		v, _ := recv.snapshot()
		return bytes.Equal(v, testVideoPayload)
	})
	if c := cameraStatus(t, hub, "comedor"); c.HasAudio || c.AudioCodec != "" || c.AudioPackets != 0 {
		t.Fatalf("video-only camera reports audio: %+v", c)
	}
	if _, a := recv.snapshot(); len(a) != 0 {
		t.Fatalf("viewer received audio from video-only camera: %x", a)
	}
}

func TestHubAudioVideoPublisherVideoOnlyViewer(t *testing.T) {
	hub := newTestHub(t)
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()

	stop := startAVPublisher(t, ctx, hub, "comedor", videoThenAudio)
	defer stop()
	waitUntil(t, 5*time.Second, "camera online with audio", func() bool {
		c := cameraStatus(t, hub, "comedor")
		return c.Online && c.HasAudio
	})

	recv := connectAVViewer(t, ctx, hub, "comedor", videoOnly)
	waitUntil(t, 5*time.Second, "viewer video", func() bool {
		v, _ := recv.snapshot()
		return bytes.Equal(v, testVideoPayload)
	})
	if _, a := recv.snapshot(); len(a) != 0 {
		t.Fatalf("video-only viewer received audio: %x", a)
	}
}

func TestHubLocalSourceWithAudio(t *testing.T) {
	hub := newTestHub(t)
	audioTap := &audioSpyTap{}
	hub.RegisterAudioTap("spy", audioTap)

	src, err := hub.OpenLocalSourceWithAudio("pieza", webrtc.RTPCodecCapability{MimeType: webrtc.MimeTypeVP8}, opusCodec)
	if err != nil {
		t.Fatalf("OpenLocalSourceWithAudio: %v", err)
	}
	defer func() { _ = src.Close() }()

	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()

	recv := connectAVViewer(t, ctx, hub, "pieza", audioThenVideo)

	stop := make(chan struct{})
	done := make(chan struct{})
	go func() {
		defer close(done)
		ticker := time.NewTicker(20 * time.Millisecond)
		defer ticker.Stop()
		var seq uint16 = 1
		for {
			select {
			case <-stop:
				return
			case <-ticker.C:
				_ = src.WriteRTP(newPacket(seq, uint32(seq)*3000, 96, 1, testVideoPayload))
				_ = src.WriteAudioRTP(newPacket(seq, uint32(seq)*960, 111, 2, testAudioPayload))
				seq++
			}
		}
	}()
	defer func() {
		close(stop)
		<-done
	}()

	waitUntil(t, 5*time.Second, "viewer video and audio", func() bool {
		v, a := recv.snapshot()
		return bytes.Equal(v, testVideoPayload) && bytes.Equal(a, testAudioPayload)
	})
	waitUntil(t, 5*time.Second, "audio tap", func() bool {
		_, _, p := audioTap.got()
		return bytes.Equal(p, testAudioPayload)
	})

	c := cameraStatus(t, hub, "pieza")
	if !c.HasAudio || c.AudioCodec != "audio/opus" || c.AudioPackets == 0 {
		t.Fatalf("unexpected status: %+v", c)
	}
}

func TestHubUnregisterAudioTap(t *testing.T) {
	hub := newTestHub(t)
	audioTap := &audioSpyTap{}
	hub.RegisterAudioTap("spy", audioTap)
	hub.UnregisterAudioTap("spy")

	src, err := hub.OpenLocalSourceWithAudio("pieza", webrtc.RTPCodecCapability{MimeType: webrtc.MimeTypeVP8}, opusCodec)
	if err != nil {
		t.Fatalf("OpenLocalSourceWithAudio: %v", err)
	}
	defer func() { _ = src.Close() }()

	if err := src.WriteAudioRTP(newPacket(1, 960, 111, 2, testAudioPayload)); err != nil {
		t.Fatalf("WriteAudioRTP: %v", err)
	}
	if _, _, p := audioTap.got(); len(p) != 0 {
		t.Fatalf("unregistered tap received %x", p)
	}
}
