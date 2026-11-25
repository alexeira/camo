package relay

import (
	"github.com/pion/rtp"
	"github.com/pion/webrtc/v4"
)

// PacketTap observes incoming video RTP packets alongside live viewers
// without blocking real-time forwarding (extension point for Phase 2).
type PacketTap interface {
	OnVideoRTP(cameraID string, codec webrtc.RTPCodecCapability, pkt *rtp.Packet)
}

// AudioPacketTap observes incoming audio RTP packets alongside live viewers
// without blocking real-time forwarding.
type AudioPacketTap interface {
	OnAudioRTP(cameraID string, codec webrtc.RTPCodecCapability, pkt *rtp.Packet)
}
