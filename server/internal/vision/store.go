package vision

import (
	"math"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"camo/server/internal/relay"
)

const (
	defaultDetectionTTL = 4 * time.Second
	maxBoxesPerCamera   = 32
	maxTrackIDLen       = 64
	defaultLabel        = "gato"
)

type Box struct {
	Label      string  `json:"label"`
	Confidence float64 `json:"confidence"`
	X1         float64 `json:"x1"`
	Y1         float64 `json:"y1"`
	X2         float64 `json:"x2"`
	Y2         float64 `json:"y2"`
	Color      string  `json:"color,omitempty"`
	TrackID    string  `json:"trackId,omitempty"`
}

type CameraDetections struct {
	CameraID  string    `json:"cameraId"`
	UpdatedAt time.Time `json:"updatedAt"`
	Boxes     []Box     `json:"boxes"`
}

type DetectionStore struct {
	ttl time.Duration
	now func() time.Time

	mu      sync.RWMutex
	entries map[string]CameraDetections
}

func NewDetectionStore(ttl time.Duration) *DetectionStore {
	if ttl <= 0 {
		ttl = defaultDetectionTTL
	}
	return &DetectionStore{
		ttl:     ttl,
		now:     time.Now,
		entries: make(map[string]CameraDetections),
	}
}

func (s *DetectionStore) Update(cameraID string, boxes []Box) {
	id := relay.NormalizeCameraID(cameraID)
	clean := sanitizeBoxes(boxes)

	s.mu.Lock()
	defer s.mu.Unlock()
	now := s.now()
	for k, e := range s.entries {
		if s.expired(e, now) {
			delete(s.entries, k)
		}
	}
	s.entries[id] = CameraDetections{CameraID: id, UpdatedAt: now, Boxes: clean}
}

func (s *DetectionStore) Get(cameraID string) (CameraDetections, bool) {
	id := relay.NormalizeCameraID(cameraID)
	s.mu.RLock()
	defer s.mu.RUnlock()
	e, ok := s.entries[id]
	if !ok || s.expired(e, s.now()) {
		return CameraDetections{}, false
	}
	return cloneDetections(e), true
}

func (s *DetectionStore) All() map[string]CameraDetections {
	s.mu.RLock()
	defer s.mu.RUnlock()
	now := s.now()
	out := make(map[string]CameraDetections, len(s.entries))
	for id, e := range s.entries {
		if !s.expired(e, now) {
			out[id] = cloneDetections(e)
		}
	}
	return out
}

func (s *DetectionStore) expired(e CameraDetections, now time.Time) bool {
	return now.Sub(e.UpdatedAt) > s.ttl
}

func cloneDetections(e CameraDetections) CameraDetections {
	e.Boxes = append([]Box{}, e.Boxes...)
	return e
}

func sanitizeBoxes(boxes []Box) []Box {
	out := make([]Box, 0, min(len(boxes), maxBoxesPerCamera))
	for _, b := range boxes {
		if len(out) == maxBoxesPerCamera {
			break
		}
		b.X1, b.Y1, b.X2, b.Y2 = clamp01(b.X1), clamp01(b.Y1), clamp01(b.X2), clamp01(b.Y2)
		if b.X2 <= b.X1 || b.Y2 <= b.Y1 {
			continue
		}
		b.Label = strings.TrimSpace(b.Label)
		if b.Label == "" {
			b.Label = defaultLabel
		}
		b.Color = strings.TrimSpace(b.Color)
		b.TrackID = truncateRunes(strings.TrimSpace(b.TrackID), maxTrackIDLen)
		out = append(out, b)
	}
	return out
}

func clamp01(v float64) float64 {
	if math.IsNaN(v) {
		return 0
	}
	return math.Min(1, math.Max(0, v))
}

func truncateRunes(s string, n int) string {
	if utf8.RuneCountInString(s) <= n {
		return s
	}
	return string([]rune(s)[:n])
}
