package relay_test

import (
	"bytes"
	"context"
	"errors"
	"sync"
	"testing"
	"time"

	"camo/server/internal/relay"
	"github.com/pion/webrtc/v4"
)

var audioOnly = []webrtc.RTPCodecType{webrtc.RTPCodecTypeAudio}

type callEvent struct {
	target   string
	active   bool
	hasVideo bool
	hasAudio bool
}

type callSpy struct {
	mu     sync.Mutex
	events []callEvent
}

func (c *callSpy) onCall(target string, active, hasVideo, hasAudio bool) {
	c.mu.Lock()
	c.events = append(c.events, callEvent{target, active, hasVideo, hasAudio})
	c.mu.Unlock()
}

func (c *callSpy) snapshot() []callEvent {
	c.mu.Lock()
	defer c.mu.Unlock()
	return append([]callEvent(nil), c.events...)
}

func (c *callSpy) waitFor(t *testing.T, want ...callEvent) {
	t.Helper()
	waitUntil(t, 5*time.Second, "call events", func() bool {
		got := c.snapshot()
		if len(got) != len(want) {
			return false
		}
		for i := range want {
			if got[i] != want[i] {
				return false
			}
		}
		return true
	})
}

func newCallHub(t *testing.T) (*relay.Hub, *callSpy) {
	t.Helper()
	hub := newTestHub(t)
	spy := &callSpy{}
	hub.SetCallListener(spy.onCall)
	return hub, spy
}

func waitCallActive(t *testing.T, hub *relay.Hub, target string) relay.CallStatus {
	t.Helper()
	var found relay.CallStatus
	waitUntil(t, 5*time.Second, "call "+target+" active", func() bool {
		for _, c := range hub.CallStatuses() {
			if c.Target == target && c.Active {
				found = c
				return true
			}
		}
		return false
	})
	return found
}

func TestHubCallVideoAudioAllOrders(t *testing.T) {
	for _, pubOrder := range [][]webrtc.RTPCodecType{videoThenAudio, audioThenVideo} {
		for _, viewOrder := range [][]webrtc.RTPCodecType{videoThenAudio, audioThenVideo} {
			t.Run("pub="+orderName(pubOrder)+"/view="+orderName(viewOrder), func(t *testing.T) {
				hub, spy := newCallHub(t)
				hub.SetVideoCallTarget("Pieza")
				src, err := hub.OpenLocalSource("pieza", vp8Codec)
				if err != nil {
					t.Fatalf("OpenLocalSource: %v", err)
				}
				defer func() { _ = src.Close() }()

				ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
				defer cancel()

				stop := startPublisherVia(t, ctx, hub.HandleCallPublish, "pieza", pubOrder)
				defer stop()

				call := waitCallActive(t, hub, "pieza")
				if !call.HasVideo || !call.HasAudio || call.StartedAt == nil {
					t.Fatalf("unexpected call status: %+v", call)
				}
				recv := connectViewerVia(t, ctx, hub.HandleCallView, "pieza", viewOrder)
				waitUntil(t, 5*time.Second, "receiver video and audio", func() bool {
					v, a := recv.snapshot()
					return bytes.Equal(v, testVideoPayload) && bytes.Equal(a, testAudioPayload)
				})

				st := hub.Status()
				if len(st.Calls) != 1 || st.Calls[0].Receivers != 1 {
					t.Fatalf("Status().Calls = %+v", st.Calls)
				}
				if !cameraStatus(t, hub, "pieza").CanCallVideo {
					t.Fatal("pieza should report canCallVideo")
				}

				stop()
				spy.waitFor(t,
					callEvent{"pieza", true, true, true},
					callEvent{"pieza", false, false, false},
				)
				waitUntil(t, 5*time.Second, "call cleared", func() bool { return len(hub.CallStatuses()) == 0 })
			})
		}
	}
}

func TestHubCanCallVideoOnlyForConfiguredTarget(t *testing.T) {
	hub, err := relay.NewHub(relay.Config{VideoCallTarget: "Pieza"})
	if err != nil {
		t.Fatalf("NewHub: %v", err)
	}
	t.Cleanup(func() { _ = hub.Close() })
	for _, id := range []string{"pieza", "comedor"} {
		src, err := hub.OpenLocalSource(id, vp8Codec)
		if err != nil {
			t.Fatalf("OpenLocalSource(%s): %v", id, err)
		}
		defer func() { _ = src.Close() }()
	}
	if !cameraStatus(t, hub, "pieza").CanCallVideo || cameraStatus(t, hub, "comedor").CanCallVideo {
		t.Fatalf("unexpected canCallVideo: %+v", hub.Status().Cameras)
	}
}

func TestHubCallAudioOnly(t *testing.T) {
	hub, spy := newCallHub(t)
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()

	stop := startPublisherVia(t, ctx, hub.HandleCallPublish, "comedor", audioOnly)
	defer stop()

	call := waitCallActive(t, hub, "comedor")
	if call.HasVideo || !call.HasAudio {
		t.Fatalf("unexpected call status: %+v", call)
	}
	recv := connectViewerVia(t, ctx, hub.HandleCallView, "comedor", audioOnly)
	waitUntil(t, 5*time.Second, "receiver audio", func() bool {
		_, a := recv.snapshot()
		return bytes.Equal(a, testAudioPayload)
	})
	if v, _ := recv.snapshot(); len(v) != 0 {
		t.Fatalf("audio-only call delivered video: %x", v)
	}
	spy.waitFor(t, callEvent{"comedor", true, false, true})
}

func TestHubStopCall(t *testing.T) {
	hub, spy := newCallHub(t)
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()

	stop := startPublisherVia(t, ctx, hub.HandleCallPublish, "pieza", videoThenAudio)
	defer stop()
	waitCallActive(t, hub, "pieza")
	recv := connectViewerVia(t, ctx, hub.HandleCallView, "pieza", videoThenAudio)
	waitUntil(t, 5*time.Second, "receiver media", func() bool {
		v, a := recv.snapshot()
		return len(v) > 0 && len(a) > 0
	})

	if !hub.StopCall("Pieza") {
		t.Fatal("StopCall returned false for an active call")
	}
	if got := hub.CallStatuses(); len(got) != 0 {
		t.Fatalf("calls after StopCall: %+v", got)
	}
	spy.waitFor(t,
		callEvent{"pieza", true, true, true},
		callEvent{"pieza", false, false, false},
	)
	waitUntil(t, 5*time.Second, "receiver dropped", func() bool {
		switch recv.pc.ConnectionState() {
		case webrtc.PeerConnectionStateClosed, webrtc.PeerConnectionStateFailed, webrtc.PeerConnectionStateDisconnected:
			return true
		}
		return false
	})

	if hub.StopCall("pieza") {
		t.Fatal("second StopCall should report no active call")
	}
	_, err := hub.HandleCallView(ctx, "pieza", offerFrom(t, newRecvOnlyPC(t, videoThenAudio)))
	if !errors.Is(err, relay.ErrOffline) {
		t.Fatalf("expected ErrOffline after StopCall, got %v", err)
	}
}

func TestHubCallReplacedByNewPublisher(t *testing.T) {
	hub, spy := newCallHub(t)
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()

	stopFirst := startPublisherVia(t, ctx, hub.HandleCallPublish, "pieza", audioOnly)
	defer stopFirst()
	spy.waitFor(t, callEvent{"pieza", true, false, true})

	stopSecond := startPublisherVia(t, ctx, hub.HandleCallPublish, "pieza", videoThenAudio)
	defer stopSecond()
	spy.waitFor(t,
		callEvent{"pieza", true, false, true},
		callEvent{"pieza", false, false, false},
		callEvent{"pieza", true, true, true},
	)
	if got := hub.CallStatuses(); len(got) != 1 || !got[0].HasVideo {
		t.Fatalf("expected the replacing call to be active: %+v", got)
	}
}

func TestHubCallRejectsInvalidOffers(t *testing.T) {
	hub := newTestHub(t)
	for name, offer := range map[string]webrtc.SessionDescription{
		"answer type": {Type: webrtc.SDPTypeAnswer, SDP: "v=0\r\n"},
		"empty sdp":   {Type: webrtc.SDPTypeOffer},
		"no media":    {Type: webrtc.SDPTypeOffer, SDP: "v=0\r\n"},
	} {
		if _, err := hub.HandleCallPublish(context.Background(), "pieza", offer); err == nil {
			t.Fatalf("%s: expected error", name)
		}
	}
	if _, err := hub.HandleCallView(context.Background(), "pieza", webrtc.SessionDescription{Type: webrtc.SDPTypeOffer, SDP: "v=0\r\n"}); !errors.Is(err, relay.ErrOffline) {
		t.Fatalf("expected ErrOffline without an active call, got %v", err)
	}
}

func newRecvOnlyPC(t *testing.T, order []webrtc.RTPCodecType) *webrtc.PeerConnection {
	t.Helper()
	pc, err := webrtc.NewPeerConnection(webrtc.Configuration{})
	if err != nil {
		t.Fatalf("new pc: %v", err)
	}
	t.Cleanup(func() { _ = pc.Close() })
	for _, kind := range order {
		if _, err := pc.AddTransceiverFromKind(kind, webrtc.RTPTransceiverInit{Direction: webrtc.RTPTransceiverDirectionRecvonly}); err != nil {
			t.Fatalf("AddTransceiverFromKind: %v", err)
		}
	}
	return pc
}
