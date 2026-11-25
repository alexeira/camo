package relay

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"io"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/pion/webrtc/v4"
)

const callTrackWait = 500 * time.Millisecond

// CallListener is notified, outside any hub lock, when a call to target starts or ends.
type CallListener func(target string, active, hasVideo, hasAudio bool)

type CallStatus struct {
	Target    string     `json:"target"`
	Active    bool       `json:"active"`
	HasVideo  bool       `json:"hasVideo"`
	HasAudio  bool       `json:"hasAudio"`
	Receivers int        `json:"receivers"`
	StartedAt *time.Time `json:"startedAt,omitempty"`
}

type callTrack struct {
	local *webrtc.TrackLocalStaticRTP
	ssrc  webrtc.SSRC
}

type callSession struct {
	target    string
	pc        *webrtc.PeerConnection
	wantVideo bool
	wantAudio bool
	startedAt time.Time
	activated atomic.Bool
	packets   atomic.Uint64
	pli       keyframeRequester
	stopWatch chan struct{}
	ready     chan struct{}

	mu        sync.Mutex
	tracks    map[webrtc.RTPCodecType]*callTrack
	receivers map[string]*webrtc.PeerConnection
	closed    bool
}

func newCallSession(target string, pc *webrtc.PeerConnection, wantVideo, wantAudio bool) *callSession {
	return &callSession{
		target:    target,
		pc:        pc,
		wantVideo: wantVideo,
		wantAudio: wantAudio,
		stopWatch: make(chan struct{}),
		ready:     make(chan struct{}),
		tracks:    make(map[webrtc.RTPCodecType]*callTrack),
		receivers: make(map[string]*webrtc.PeerConnection),
	}
}

func (s *callSession) wants(kind webrtc.RTPCodecType) bool {
	switch kind {
	case webrtc.RTPCodecTypeVideo:
		return s.wantVideo
	case webrtc.RTPCodecTypeAudio:
		return s.wantAudio
	}
	return false
}

func (s *callSession) wantedCount() int {
	n := 0
	for _, kind := range []webrtc.RTPCodecType{webrtc.RTPCodecTypeVideo, webrtc.RTPCodecTypeAudio} {
		if s.wants(kind) {
			n++
		}
	}
	return n
}

func (s *callSession) attach(kind webrtc.RTPCodecType, local *webrtc.TrackLocalStaticRTP, ssrc webrtc.SSRC) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed || !s.wants(kind) || s.tracks[kind] != nil {
		return false
	}
	s.tracks[kind] = &callTrack{local: local, ssrc: ssrc}
	if len(s.tracks) == s.wantedCount() {
		close(s.ready)
	}
	return true
}

func (s *callSession) track(kind webrtc.RTPCodecType) *callTrack {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.tracks[kind]
}

func (s *callSession) waitReady(ctx context.Context) {
	timer := time.NewTimer(callTrackWait)
	defer timer.Stop()
	select {
	case <-s.ready:
	case <-timer.C:
	case <-ctx.Done():
	}
}

func (s *callSession) pump(remote *webrtc.TrackRemote, local *webrtc.TrackLocalStaticRTP) {
	for {
		pkt, _, err := remote.ReadRTP()
		if err != nil {
			return
		}
		s.packets.Add(1)
		if err := local.WriteRTP(pkt); err != nil && !errors.Is(err, io.ErrClosedPipe) {
			return
		}
	}
}

func (s *callSession) requestKeyframe() {
	if video := s.track(webrtc.RTPCodecTypeVideo); video != nil {
		s.pli.request(s.pc, video.ssrc)
	}
}

func (s *callSession) addReceiver(id string, pc *webrtc.PeerConnection) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return false
	}
	s.receivers[id] = pc
	return true
}

func (s *callSession) removeReceiver(id string, pc *webrtc.PeerConnection) {
	s.mu.Lock()
	if s.receivers[id] == pc {
		delete(s.receivers, id)
	}
	s.mu.Unlock()
	_ = pc.Close()
}

func (s *callSession) attachReceiverTracks(pc *webrtc.PeerConnection, offer webrtc.SessionDescription) error {
	attached := 0
	for _, kind := range []webrtc.RTPCodecType{webrtc.RTPCodecTypeVideo, webrtc.RTPCodecTypeAudio} {
		track := s.track(kind)
		if track == nil || !offerHasMedia(offer, kind.String()) {
			continue
		}
		sender, err := pc.AddTrack(track.local)
		if err != nil {
			return err
		}
		attached++
		if kind == webrtc.RTPCodecTypeVideo {
			go forwardKeyframeRequests(sender, s.requestKeyframe)
		} else {
			go drainRTCP(sender)
		}
	}
	if attached == 0 {
		return errors.New("offer has no media matching the call")
	}
	return nil
}

func (s *callSession) close() {
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return
	}
	s.closed = true
	pcs := make([]*webrtc.PeerConnection, 0, len(s.receivers)+1)
	for id, pc := range s.receivers {
		pcs = append(pcs, pc)
		delete(s.receivers, id)
	}
	s.mu.Unlock()

	close(s.stopWatch)
	closePeerConnections(append(pcs, s.pc))
}

func (s *callSession) status() CallStatus {
	s.mu.Lock()
	receivers := len(s.receivers)
	s.mu.Unlock()
	started := s.startedAt
	return CallStatus{
		Target:    s.target,
		Active:    true,
		HasVideo:  s.wantVideo,
		HasAudio:  s.wantAudio,
		Receivers: receivers,
		StartedAt: &started,
	}
}

func (h *Hub) SetVideoCallTarget(target string) {
	if strings.TrimSpace(target) != "" {
		target = NormalizeCameraID(target)
	}
	h.mu.Lock()
	h.videoCallTarget = target
	h.mu.Unlock()
}

func (h *Hub) SetCallListener(fn CallListener) {
	h.mu.Lock()
	h.callListener = fn
	h.mu.Unlock()
}

func (h *Hub) notifyCall(target string, active, hasVideo, hasAudio bool) {
	h.mu.RLock()
	fn := h.callListener
	h.mu.RUnlock()
	if fn != nil {
		fn(target, active, hasVideo, hasAudio)
	}
}

func (h *Hub) HandleCallPublish(ctx context.Context, target string, offer webrtc.SessionDescription) (webrtc.SessionDescription, error) {
	if err := checkOffer(offer); err != nil {
		return webrtc.SessionDescription{}, err
	}
	wantVideo := offerHasMedia(offer, "video")
	wantAudio := offerHasMedia(offer, "audio")
	if !wantVideo && !wantAudio {
		return webrtc.SessionDescription{}, errors.New("offer has no audio or video media")
	}

	pc, err := h.api.NewPeerConnection(webrtc.Configuration{ICEServers: h.iceServers})
	if err != nil {
		return webrtc.SessionDescription{}, err
	}
	session := newCallSession(NormalizeCameraID(target), pc, wantVideo, wantAudio)
	go watchStall(fmt.Sprintf("call %q", session.target), session.packets.Load, pc, session.stopWatch)

	pc.OnTrack(func(remote *webrtc.TrackRemote, _ *webrtc.RTPReceiver) {
		h.runCallTrack(session, remote)
	})
	pc.OnConnectionStateChange(func(state webrtc.PeerConnectionState) {
		if state == webrtc.PeerConnectionStateFailed || state == webrtc.PeerConnectionStateClosed {
			h.endCall(session)
		}
	})

	answer, err := completeAnswer(ctx, pc, offer)
	if err != nil {
		h.endCall(session)
		return webrtc.SessionDescription{}, err
	}
	return answer, nil
}

func (h *Hub) runCallTrack(s *callSession, remote *webrtc.TrackRemote) {
	kind := remote.Kind()
	local, err := webrtc.NewTrackLocalStaticRTP(remote.Codec().RTPCodecCapability, kind.String(), "camo-call-"+s.target)
	if err != nil || !s.attach(kind, local, remote.SSRC()) {
		return
	}
	h.activateCall(s)
	s.pump(remote, local)
	h.endCall(s)
}

func (h *Hub) activateCall(s *callSession) {
	if !s.activated.CompareAndSwap(false, true) {
		return
	}
	s.startedAt = time.Now().UTC()
	h.mu.Lock()
	prev := h.calls[s.target]
	h.calls[s.target] = s
	h.mu.Unlock()

	if prev != nil {
		prev.close()
		h.notifyCall(s.target, false, false, false)
	}
	h.notifyCall(s.target, true, s.wantVideo, s.wantAudio)
}

func (h *Hub) endCall(s *callSession) {
	h.mu.Lock()
	current := h.calls[s.target] == s
	if current {
		delete(h.calls, s.target)
	}
	h.mu.Unlock()

	s.close()
	if current {
		h.notifyCall(s.target, false, false, false)
	}
}

func (h *Hub) activeCall(target string) *callSession {
	h.mu.RLock()
	defer h.mu.RUnlock()
	return h.calls[target]
}

func (h *Hub) HandleCallView(ctx context.Context, target string, offer webrtc.SessionDescription) (webrtc.SessionDescription, error) {
	if err := checkOffer(offer); err != nil {
		return webrtc.SessionDescription{}, err
	}
	session := h.activeCall(NormalizeCameraID(target))
	if session == nil {
		return webrtc.SessionDescription{}, ErrOffline
	}
	session.waitReady(ctx)

	pc, err := h.api.NewPeerConnection(webrtc.Configuration{ICEServers: h.iceServers})
	if err != nil {
		return webrtc.SessionDescription{}, err
	}
	if err := session.attachReceiverTracks(pc, offer); err != nil {
		_ = pc.Close()
		return webrtc.SessionDescription{}, err
	}

	receiverID := fmt.Sprintf("receiver-%d", h.viewerSeq.Add(1))
	if !session.addReceiver(receiverID, pc) {
		_ = pc.Close()
		return webrtc.SessionDescription{}, ErrOffline
	}
	pc.OnConnectionStateChange(func(state webrtc.PeerConnectionState) {
		switch state {
		case webrtc.PeerConnectionStateConnected:
			session.requestKeyframe()
		case webrtc.PeerConnectionStateFailed, webrtc.PeerConnectionStateClosed:
			session.removeReceiver(receiverID, pc)
		}
	})

	answer, err := completeAnswer(ctx, pc, offer)
	if err != nil {
		session.removeReceiver(receiverID, pc)
		return webrtc.SessionDescription{}, err
	}
	return answer, nil
}

// StopCall ends the active call to target and reports whether there was one.
func (h *Hub) StopCall(target string) bool {
	session := h.activeCall(NormalizeCameraID(target))
	if session == nil {
		return false
	}
	h.endCall(session)
	return true
}

func (h *Hub) CallStatuses() []CallStatus {
	h.mu.RLock()
	sessions := make([]*callSession, 0, len(h.calls))
	for _, s := range h.calls {
		sessions = append(sessions, s)
	}
	h.mu.RUnlock()

	out := make([]CallStatus, 0, len(sessions))
	for _, s := range sessions {
		out = append(out, s.status())
	}
	slices.SortFunc(out, func(a, b CallStatus) int {
		return cmp.Compare(a.Target, b.Target)
	})
	return out
}

func (h *Hub) detachCallsLocked() []*callSession {
	out := make([]*callSession, 0, len(h.calls))
	for target, s := range h.calls {
		out = append(out, s)
		delete(h.calls, target)
	}
	return out
}

func (h *Hub) finishCalls(sessions []*callSession) {
	for _, s := range sessions {
		s.close()
		h.notifyCall(s.target, false, false, false)
	}
}
