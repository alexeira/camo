package relay

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"io"
	"log"
	"net"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/pion/interceptor"
	"github.com/pion/rtcp"
	"github.com/pion/rtp"
	"github.com/pion/webrtc/v4"
)

// ErrOffline is returned when a viewer connects while the requested camera is offline.
var ErrOffline = errors.New("camera offline")

const (
	keyframeCooldown = 500 * time.Millisecond
	maxCameraIDLen   = 32
)

type Config struct {
	STUNURLs        []string
	UDPPort         int
	VideoCallTarget string
}

type CameraStatus struct {
	ID           string     `json:"id"`
	Online       bool       `json:"online"`
	Codec        string     `json:"codec,omitempty"`
	HasAudio     bool       `json:"hasAudio"`
	AudioCodec   string     `json:"audioCodec,omitempty"`
	Viewers      int        `json:"viewers"`
	StartedAt    *time.Time `json:"startedAt,omitempty"`
	Packets      uint64     `json:"packets"`
	AudioPackets uint64     `json:"audioPackets,omitempty"`
	Bytes        uint64     `json:"bytes"`
	CanCallVideo bool       `json:"canCallVideo,omitempty"`
}

type Status struct {
	Online  bool           `json:"online"`
	Viewers int            `json:"viewers"`
	Cameras []CameraStatus `json:"cameras"`
	Calls   []CallStatus   `json:"calls,omitempty"`
}

type publisherState struct {
	pc         *webrtc.PeerConnection
	localTrack *webrtc.TrackLocalStaticRTP
	codec      webrtc.RTPCodecCapability
	remoteSSRC webrtc.SSRC
	startedAt  time.Time
	packets    atomic.Uint64
	bytes      atomic.Uint64

	audioMu      sync.RWMutex
	audioTrack   *webrtc.TrackLocalStaticRTP
	audioCodec   webrtc.RTPCodecCapability
	audioPackets atomic.Uint64

	pli keyframeRequester
}

type keyframeRequester struct {
	mu   sync.Mutex
	last time.Time
}

func (k *keyframeRequester) request(pc *webrtc.PeerConnection, ssrc webrtc.SSRC) {
	k.mu.Lock()
	now := time.Now()
	if now.Sub(k.last) < keyframeCooldown {
		k.mu.Unlock()
		return
	}
	k.last = now
	k.mu.Unlock()

	_ = pc.WriteRTCP([]rtcp.Packet{
		&rtcp.PictureLossIndication{MediaSSRC: uint32(ssrc)},
	})
}

func (p *publisherState) attachAudio(track *webrtc.TrackLocalStaticRTP, codec webrtc.RTPCodecCapability) {
	p.audioMu.Lock()
	p.audioTrack = track
	p.audioCodec = codec
	p.audioMu.Unlock()
}

func (p *publisherState) audio() (*webrtc.TrackLocalStaticRTP, webrtc.RTPCodecCapability) {
	p.audioMu.RLock()
	defer p.audioMu.RUnlock()
	return p.audioTrack, p.audioCodec
}

type cameraRoom struct {
	id        string
	publisher *publisherState
	viewers   map[string]*webrtc.PeerConnection
}

type Hub struct {
	api        *webrtc.API
	iceServers []webrtc.ICEServer
	udpMux     io.Closer
	udpConn    *net.UDPConn

	mu              sync.RWMutex
	rooms           map[string]*cameraRoom
	taps            map[string]PacketTap
	audioTaps       map[string]AudioPacketTap
	calls           map[string]*callSession
	callListener    CallListener
	videoCallTarget string

	hasTaps      atomic.Bool
	hasAudioTaps atomic.Bool
	viewerSeq    atomic.Uint64
}

func NewHub(cfg Config) (*Hub, error) {
	m := &webrtc.MediaEngine{}
	if err := m.RegisterDefaultCodecs(); err != nil {
		return nil, fmt.Errorf("register codecs: %w", err)
	}
	i := &interceptor.Registry{}
	if err := webrtc.RegisterDefaultInterceptors(m, i); err != nil {
		return nil, fmt.Errorf("register interceptors: %w", err)
	}

	s := webrtc.SettingEngine{}
	// Loopback lets the host browser (/camera) publish even without Wi-Fi or LAN.
	s.SetIncludeLoopbackCandidate(true)

	var udpMux io.Closer
	var udpConn *net.UDPConn
	if cfg.UDPPort > 0 {
		conn, err := net.ListenUDP("udp4", &net.UDPAddr{Port: cfg.UDPPort})
		if err != nil {
			return nil, fmt.Errorf("listen WebRTC UDP port %d: %w", cfg.UDPPort, err)
		}
		mux := webrtc.NewICEUDPMux(nil, conn)
		s.SetICEUDPMux(mux)
		s.SetNetworkTypes([]webrtc.NetworkType{webrtc.NetworkTypeUDP4})
		udpMux = mux
		udpConn = conn
	}

	api := webrtc.NewAPI(
		webrtc.WithMediaEngine(m),
		webrtc.WithInterceptorRegistry(i),
		webrtc.WithSettingEngine(s),
	)

	var iceServers []webrtc.ICEServer
	if len(cfg.STUNURLs) > 0 {
		iceServers = []webrtc.ICEServer{{URLs: cfg.STUNURLs}}
	}

	h := &Hub{
		api:        api,
		iceServers: iceServers,
		udpMux:     udpMux,
		udpConn:    udpConn,
		rooms:      make(map[string]*cameraRoom),
		taps:       make(map[string]PacketTap),
		audioTaps:  make(map[string]AudioPacketTap),
		calls:      make(map[string]*callSession),
	}
	h.SetVideoCallTarget(cfg.VideoCallTarget)
	return h, nil
}

// NormalizeCameraID turns raw user labels into a safe lowercase camera identifier.
func NormalizeCameraID(raw string) string {
	s := strings.TrimSpace(strings.ToLower(raw))
	var b strings.Builder
	b.Grow(len(s))
	lastDash := false
	for _, r := range s {
		switch {
		case (r >= 'a' && r <= 'z') || (r >= '0' && r <= '9') || r == '_':
			b.WriteRune(r)
			lastDash = false
		case r == '-' || r == ' ' || r == '/' || r == '.':
			if b.Len() > 0 && !lastDash {
				b.WriteByte('-')
				lastDash = true
			}
		}
		if b.Len() >= maxCameraIDLen {
			break
		}
	}
	out := strings.Trim(b.String(), "-_")
	if out == "" {
		return "default"
	}
	return out
}

func (h *Hub) RegisterTap(id string, tap PacketTap) {
	if id == "" || tap == nil {
		return
	}
	h.mu.Lock()
	h.taps[id] = tap
	h.hasTaps.Store(true)
	h.mu.Unlock()
}

func (h *Hub) UnregisterTap(id string) {
	h.mu.Lock()
	delete(h.taps, id)
	h.hasTaps.Store(len(h.taps) > 0)
	h.mu.Unlock()
}

func (h *Hub) RegisterAudioTap(id string, tap AudioPacketTap) {
	if id == "" || tap == nil {
		return
	}
	h.mu.Lock()
	h.audioTaps[id] = tap
	h.hasAudioTaps.Store(true)
	h.mu.Unlock()
}

func (h *Hub) UnregisterAudioTap(id string) {
	h.mu.Lock()
	delete(h.audioTaps, id)
	h.hasAudioTaps.Store(len(h.audioTaps) > 0)
	h.mu.Unlock()
}

func (h *Hub) Status() Status {
	h.mu.RLock()
	cameras := make([]CameraStatus, 0, len(h.rooms))
	totalViewers := 0
	for id, room := range h.rooms {
		if room.publisher == nil {
			continue
		}
		started := room.publisher.startedAt
		viewers := len(room.viewers)
		totalViewers += viewers
		audioTrack, audioCodec := room.publisher.audio()
		cameras = append(cameras, CameraStatus{
			ID:           id,
			Online:       true,
			Codec:        room.publisher.codec.MimeType,
			HasAudio:     audioTrack != nil,
			AudioCodec:   audioCodec.MimeType,
			Viewers:      viewers,
			StartedAt:    &started,
			Packets:      room.publisher.packets.Load(),
			AudioPackets: room.publisher.audioPackets.Load(),
			Bytes:        room.publisher.bytes.Load(),
			CanCallVideo: id == h.videoCallTarget,
		})
	}
	h.mu.RUnlock()

	slices.SortFunc(cameras, func(a, b CameraStatus) int {
		return cmp.Compare(a.ID, b.ID)
	})

	return Status{
		Online:  len(cameras) > 0,
		Viewers: totalViewers,
		Cameras: cameras,
		Calls:   h.CallStatuses(),
	}
}

func (h *Hub) RequestKeyframe(cameraID string) {
	id := NormalizeCameraID(cameraID)
	h.mu.RLock()
	room := h.rooms[id]
	var pub *publisherState
	if room != nil {
		pub = room.publisher
	}
	h.mu.RUnlock()
	if pub == nil || pub.pc == nil {
		return
	}

	pub.pli.request(pub.pc, pub.remoteSSRC)
}

// LocalSource pushes RTP video packets directly into a camera room without a
// remote WebRTC PeerConnection (used for local V4L2/FFmpeg or future RTSP ingest).
type LocalSource struct {
	hub       *Hub
	camID     string
	pub       *publisherState
	closeOnce sync.Once
}

func (h *Hub) OpenLocalSource(cameraID string, codec webrtc.RTPCodecCapability) (*LocalSource, error) {
	return h.openLocalSource(cameraID, codec, nil)
}

func (h *Hub) OpenLocalSourceWithAudio(cameraID string, videoCodec, audioCodec webrtc.RTPCodecCapability) (*LocalSource, error) {
	return h.openLocalSource(cameraID, videoCodec, &audioCodec)
}

func (h *Hub) openLocalSource(cameraID string, codec webrtc.RTPCodecCapability, audioCodec *webrtc.RTPCodecCapability) (*LocalSource, error) {
	if strings.TrimSpace(codec.MimeType) == "" {
		return nil, errors.New("codec mime type is required")
	}
	camID := NormalizeCameraID(cameraID)
	localTrack, err := webrtc.NewTrackLocalStaticRTP(codec, "video", "camo-"+camID)
	if err != nil {
		return nil, err
	}
	pub := &publisherState{
		localTrack: localTrack,
		codec:      codec,
		startedAt:  time.Now().UTC(),
	}
	if audioCodec != nil {
		if strings.TrimSpace(audioCodec.MimeType) == "" {
			return nil, errors.New("audio codec mime type is required")
		}
		audioTrack, err := webrtc.NewTrackLocalStaticRTP(*audioCodec, "audio", "camo-"+camID)
		if err != nil {
			return nil, err
		}
		pub.attachAudio(audioTrack, *audioCodec)
	}
	h.setPublisher(camID, pub)
	return &LocalSource{hub: h, camID: camID, pub: pub}, nil
}

func (s *LocalSource) WriteRTP(pkt *rtp.Packet) error {
	if pkt == nil {
		return nil
	}
	s.pub.packets.Add(1)
	s.pub.bytes.Add(uint64(len(pkt.Payload)))
	if err := s.pub.localTrack.WriteRTP(pkt); err != nil && !errors.Is(err, io.ErrClosedPipe) {
		return err
	}
	if s.hub.hasTaps.Load() {
		s.hub.dispatchTap(s.camID, s.pub.codec, pkt)
	}
	return nil
}

func (s *LocalSource) WriteAudioRTP(pkt *rtp.Packet) error {
	if pkt == nil {
		return nil
	}
	return s.hub.forwardAudio(s.camID, s.pub, pkt)
}

func (s *LocalSource) Close() error {
	s.closeOnce.Do(func() {
		s.hub.clearPublisher(s.camID, s.pub)
	})
	return nil
}

func (h *Hub) HandlePublish(ctx context.Context, cameraID string, offer webrtc.SessionDescription) (webrtc.SessionDescription, error) {
	if err := checkOffer(offer); err != nil {
		return webrtc.SessionDescription{}, err
	}

	camID := NormalizeCameraID(cameraID)
	pc, err := h.api.NewPeerConnection(webrtc.Configuration{ICEServers: h.iceServers})
	if err != nil {
		return webrtc.SessionDescription{}, err
	}

	pub := &publisherState{pc: pc}

	pc.OnTrack(func(remoteTrack *webrtc.TrackRemote, _ *webrtc.RTPReceiver) {
		codec := remoteTrack.Codec().RTPCodecCapability
		switch remoteTrack.Kind() {
		case webrtc.RTPCodecTypeAudio:
			audioTrack, trackErr := webrtc.NewTrackLocalStaticRTP(codec, "audio", "camo-"+camID)
			if trackErr != nil {
				return
			}
			pub.attachAudio(audioTrack, codec)
			h.pumpAudio(camID, pub, remoteTrack)
		case webrtc.RTPCodecTypeVideo:
			localTrack, trackErr := webrtc.NewTrackLocalStaticRTP(codec, "video", "camo-"+camID)
			if trackErr != nil {
				return
			}
			pub.localTrack = localTrack
			pub.codec = codec
			pub.remoteSSRC = remoteTrack.SSRC()
			pub.startedAt = time.Now().UTC()
			h.pumpVideo(camID, pub, remoteTrack)
		}
	})

	pc.OnConnectionStateChange(func(state webrtc.PeerConnectionState) {
		if state == webrtc.PeerConnectionStateFailed || state == webrtc.PeerConnectionStateClosed {
			h.clearPublisherByPC(camID, pc)
		}
	})

	answer, err := completeAnswer(ctx, pc, offer)
	if err != nil {
		h.clearPublisherByPC(camID, pc)
		_ = pc.Close()
		return webrtc.SessionDescription{}, err
	}
	return answer, nil
}

func (h *Hub) pumpVideo(camID string, pub *publisherState, remoteTrack *webrtc.TrackRemote) {
	h.setPublisher(camID, pub)
	log.Printf("camera %q online (%s)", camID, pub.codec.MimeType)
	stopWatchdog := make(chan struct{})
	defer func() {
		close(stopWatchdog)
		h.clearPublisher(camID, pub)
		log.Printf("camera %q offline", camID)
	}()

	go watchStall(fmt.Sprintf("camera %q", camID), pub.packets.Load, pub.pc, stopWatchdog)

	for {
		pkt, _, readErr := remoteTrack.ReadRTP()
		if readErr != nil {
			return
		}
		pub.packets.Add(1)
		pub.bytes.Add(uint64(len(pkt.Payload)))
		// io.ErrClosedPipe happens whenever zero viewers are attached.
		if writeErr := pub.localTrack.WriteRTP(pkt); writeErr != nil && !errors.Is(writeErr, io.ErrClosedPipe) {
			return
		}
		if h.hasTaps.Load() {
			h.dispatchTap(camID, pub.codec, pkt)
		}
	}
}

func (h *Hub) pumpAudio(camID string, pub *publisherState, remoteTrack *webrtc.TrackRemote) {
	for {
		pkt, _, readErr := remoteTrack.ReadRTP()
		if readErr != nil {
			return
		}
		if h.forwardAudio(camID, pub, pkt) != nil {
			return
		}
	}
}

func (h *Hub) forwardAudio(camID string, pub *publisherState, pkt *rtp.Packet) error {
	track, codec := pub.audio()
	if track == nil {
		return errors.New("camera has no audio track")
	}
	pub.audioPackets.Add(1)
	if err := track.WriteRTP(pkt); err != nil && !errors.Is(err, io.ErrClosedPipe) {
		return err
	}
	if h.hasAudioTaps.Load() {
		h.dispatchAudioTap(camID, codec, pkt)
	}
	return nil
}

func watchStall(label string, packets func() uint64, pc *webrtc.PeerConnection, stop <-chan struct{}) {
	ticker := time.NewTicker(5 * time.Second)
	defer ticker.Stop()
	var lastPackets uint64
	stalledTicks := 0
	for {
		select {
		case <-stop:
			return
		case <-ticker.C:
			cur := packets()
			if cur != lastPackets {
				lastPackets = cur
				stalledTicks = 0
				continue
			}
			stalledTicks++
			if stalledTicks >= 3 {
				log.Printf("%s stalled for 15s; closing peer connection", label)
				_ = pc.Close()
				return
			}
		}
	}
}

func (h *Hub) HandleView(ctx context.Context, cameraID string, offer webrtc.SessionDescription) (webrtc.SessionDescription, error) {
	if err := checkOffer(offer); err != nil {
		return webrtc.SessionDescription{}, err
	}

	camID := NormalizeCameraID(cameraID)
	h.mu.RLock()
	room := h.rooms[camID]
	var pub *publisherState
	if room != nil {
		pub = room.publisher
	}
	h.mu.RUnlock()
	if pub == nil {
		return webrtc.SessionDescription{}, ErrOffline
	}

	pc, err := h.api.NewPeerConnection(webrtc.Configuration{ICEServers: h.iceServers})
	if err != nil {
		return webrtc.SessionDescription{}, err
	}

	sender, err := pc.AddTrack(pub.localTrack)
	if err != nil {
		_ = pc.Close()
		return webrtc.SessionDescription{}, err
	}
	if audioTrack, _ := pub.audio(); audioTrack != nil && offerHasMedia(offer, "audio") {
		audioSender, addErr := pc.AddTrack(audioTrack)
		if addErr != nil {
			_ = pc.Close()
			return webrtc.SessionDescription{}, addErr
		}
		go drainRTCP(audioSender)
	}

	viewerID := fmt.Sprintf("viewer-%d", h.viewerSeq.Add(1))
	h.mu.Lock()
	room = h.rooms[camID]
	if room == nil || room.publisher != pub {
		h.mu.Unlock()
		_ = pc.Close()
		return webrtc.SessionDescription{}, ErrOffline
	}
	room.viewers[viewerID] = pc
	h.mu.Unlock()

	go forwardKeyframeRequests(sender, func() { h.RequestKeyframe(camID) })

	pc.OnConnectionStateChange(func(state webrtc.PeerConnectionState) {
		switch state {
		case webrtc.PeerConnectionStateConnected:
			h.RequestKeyframe(camID)
		case webrtc.PeerConnectionStateFailed, webrtc.PeerConnectionStateClosed:
			h.removeViewer(camID, viewerID, pc)
		}
	})

	answer, err := completeAnswer(ctx, pc, offer)
	if err != nil {
		h.removeViewer(camID, viewerID, pc)
		return webrtc.SessionDescription{}, err
	}
	return answer, nil
}

func (h *Hub) Close() error {
	h.mu.Lock()
	var pcs []*webrtc.PeerConnection
	for id, room := range h.rooms {
		if room.publisher != nil && room.publisher.pc != nil {
			pcs = append(pcs, room.publisher.pc)
		}
		pcs = append(pcs, detachAllViewersLocked(room)...)
		delete(h.rooms, id)
	}
	calls := h.detachCallsLocked()
	h.mu.Unlock()

	closePeerConnections(pcs)
	h.finishCalls(calls)
	if h.udpMux != nil {
		_ = h.udpMux.Close()
	}
	if h.udpConn != nil {
		_ = h.udpConn.Close()
	}
	return nil
}

func (h *Hub) getOrCreateRoomLocked(camID string) *cameraRoom {
	room, ok := h.rooms[camID]
	if !ok {
		room = &cameraRoom{
			id:      camID,
			viewers: make(map[string]*webrtc.PeerConnection),
		}
		h.rooms[camID] = room
	}
	return room
}

func (h *Hub) setPublisher(camID string, pub *publisherState) {
	h.mu.Lock()
	room := h.getOrCreateRoomLocked(camID)
	prev := room.publisher
	room.publisher = pub
	// Drop stale viewers of this room so their browser reconnects to the new stream timestamps.
	oldViewers := detachAllViewersLocked(room)
	h.mu.Unlock()

	if prev != nil && prev.pc != nil && prev.pc != pub.pc {
		_ = prev.pc.Close()
	}
	closePeerConnections(oldViewers)
}

func (h *Hub) clearPublisher(camID string, pub *publisherState) {
	h.mu.Lock()
	room := h.rooms[camID]
	if room == nil || room.publisher != pub {
		h.mu.Unlock()
		return
	}
	room.publisher = nil
	oldViewers := detachAllViewersLocked(room)
	delete(h.rooms, camID)
	h.mu.Unlock()

	if pub.pc != nil {
		_ = pub.pc.Close()
	}
	closePeerConnections(oldViewers)
}

func (h *Hub) clearPublisherByPC(camID string, pc *webrtc.PeerConnection) {
	h.mu.Lock()
	room := h.rooms[camID]
	if room == nil || room.publisher == nil || room.publisher.pc != pc {
		h.mu.Unlock()
		return
	}
	pub := room.publisher
	room.publisher = nil
	oldViewers := detachAllViewersLocked(room)
	delete(h.rooms, camID)
	h.mu.Unlock()

	_ = pub.pc.Close()
	closePeerConnections(oldViewers)
}

func (h *Hub) removeViewer(camID, viewerID string, pc *webrtc.PeerConnection) {
	h.mu.Lock()
	if room := h.rooms[camID]; room != nil {
		if cur, ok := room.viewers[viewerID]; ok && cur == pc {
			delete(room.viewers, viewerID)
		}
		if room.publisher == nil && len(room.viewers) == 0 {
			delete(h.rooms, camID)
		}
	}
	h.mu.Unlock()
	_ = pc.Close()
}

func detachAllViewersLocked(room *cameraRoom) []*webrtc.PeerConnection {
	if len(room.viewers) == 0 {
		return nil
	}
	out := make([]*webrtc.PeerConnection, 0, len(room.viewers))
	for id, v := range room.viewers {
		out = append(out, v)
		delete(room.viewers, id)
	}
	return out
}

func (h *Hub) dispatchTap(camID string, codec webrtc.RTPCodecCapability, pkt *rtp.Packet) {
	h.mu.RLock()
	taps := snapshotTaps(h.taps)
	h.mu.RUnlock()

	for _, tap := range taps {
		tap.OnVideoRTP(camID, codec, pkt.Clone())
	}
}

func (h *Hub) dispatchAudioTap(camID string, codec webrtc.RTPCodecCapability, pkt *rtp.Packet) {
	h.mu.RLock()
	taps := snapshotTaps(h.audioTaps)
	h.mu.RUnlock()

	for _, tap := range taps {
		tap.OnAudioRTP(camID, codec, pkt.Clone())
	}
}

func snapshotTaps[T any](m map[string]T) []T {
	out := make([]T, 0, len(m))
	for _, tap := range m {
		out = append(out, tap)
	}
	return out
}

func checkOffer(offer webrtc.SessionDescription) error {
	if offer.Type != webrtc.SDPTypeOffer || strings.TrimSpace(offer.SDP) == "" {
		return errors.New("valid SDP offer is required")
	}
	return nil
}

func offerHasMedia(offer webrtc.SessionDescription, media string) bool {
	parsed, err := offer.Unmarshal()
	if err != nil {
		return false
	}
	for _, m := range parsed.MediaDescriptions {
		if m.MediaName.Media == media {
			return true
		}
	}
	return false
}

func forwardKeyframeRequests(sender *webrtc.RTPSender, request func()) {
	for {
		pkts, _, err := sender.ReadRTCP()
		if err != nil {
			return
		}
		for _, pkt := range pkts {
			switch pkt.(type) {
			case *rtcp.PictureLossIndication, *rtcp.FullIntraRequest:
				request()
			}
		}
	}
}

func drainRTCP(sender *webrtc.RTPSender) {
	for {
		if _, _, err := sender.ReadRTCP(); err != nil {
			return
		}
	}
}

func completeAnswer(ctx context.Context, pc *webrtc.PeerConnection, offer webrtc.SessionDescription) (webrtc.SessionDescription, error) {
	if err := pc.SetRemoteDescription(offer); err != nil {
		return webrtc.SessionDescription{}, err
	}
	answer, err := pc.CreateAnswer(nil)
	if err != nil {
		return webrtc.SessionDescription{}, err
	}
	gatherDone := webrtc.GatheringCompletePromise(pc)
	if err := pc.SetLocalDescription(answer); err != nil {
		return webrtc.SessionDescription{}, err
	}
	select {
	case <-gatherDone:
	case <-ctx.Done():
		return webrtc.SessionDescription{}, ctx.Err()
	}
	local := pc.LocalDescription()
	if local == nil {
		return webrtc.SessionDescription{}, errors.New("missing local description")
	}
	return *local, nil
}

func closePeerConnections(pcs []*webrtc.PeerConnection) {
	for _, pc := range pcs {
		if pc != nil {
			_ = pc.Close()
		}
	}
}
