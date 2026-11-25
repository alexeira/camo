package vision

import (
	"math"
	"strings"
	"testing"
	"time"
)

func newTestStore(ttl time.Duration) (*DetectionStore, *time.Time) {
	now := time.Unix(1_000, 0)
	s := NewDetectionStore(ttl)
	s.now = func() time.Time { return now }
	return s, &now
}

func TestDetectionStoreTTLAndSanitize(t *testing.T) {
	t.Run("default ttl", func(t *testing.T) {
		if got := NewDetectionStore(0).ttl; got != 4*time.Second {
			t.Fatalf("default ttl = %v, want 4s", got)
		}
	})

	t.Run("clamps, drops degenerate boxes and fills labels", func(t *testing.T) {
		s, _ := newTestStore(4 * time.Second)
		s.Update(" Pieza ", []Box{
			{Label: "Gato", Confidence: 0.9, X1: -0.5, Y1: 0.1, X2: 1.5, Y2: 0.9, Color: " #fff "},
			{Label: "  ", X1: 0.1, Y1: 0.1, X2: 0.2, Y2: 0.2},
			{Label: "inverted", X1: 0.5, Y1: 0.1, X2: 0.4, Y2: 0.2},
			{Label: "flat", X1: 0.1, Y1: 0.3, X2: 0.2, Y2: 0.3},
			{Label: "outside", X1: 1.2, Y1: 0.1, X2: 1.5, Y2: 0.2},
			{Label: "nan", X1: math.NaN(), Y1: 0.1, X2: 0.5, Y2: 0.2},
		})
		got, ok := s.Get("pieza")
		if !ok || got.CameraID != "pieza" {
			t.Fatalf("Get(pieza) = %+v, %v", got, ok)
		}
		want := []Box{
			{Label: "Gato", Confidence: 0.9, X1: 0, Y1: 0.1, X2: 1, Y2: 0.9, Color: "#fff"},
			{Label: "gato", X1: 0.1, Y1: 0.1, X2: 0.2, Y2: 0.2},
			{Label: "nan", X1: 0, Y1: 0.1, X2: 0.5, Y2: 0.2},
		}
		if len(got.Boxes) != len(want) {
			t.Fatalf("boxes = %+v, want %+v", got.Boxes, want)
		}
		for i := range want {
			if got.Boxes[i] != want[i] {
				t.Fatalf("box %d = %+v, want %+v", i, got.Boxes[i], want[i])
			}
		}
	})

	t.Run("trims and truncates track ids", func(t *testing.T) {
		s, _ := newTestStore(0)
		long := strings.Repeat("a", 100)
		s.Update("living", []Box{
			{X1: 0.1, Y1: 0.1, X2: 0.2, Y2: 0.2, TrackID: "  living-7 "},
			{X1: 0.1, Y1: 0.1, X2: 0.2, Y2: 0.2, TrackID: long},
			{X1: 0.1, Y1: 0.1, X2: 0.2, Y2: 0.2, TrackID: "   "},
		})
		got, _ := s.Get("living")
		if got.Boxes[0].TrackID != "living-7" {
			t.Fatalf("trimmed track id = %q", got.Boxes[0].TrackID)
		}
		if got.Boxes[1].TrackID != long[:64] {
			t.Fatalf("truncated track id has %d chars, want 64", len(got.Boxes[1].TrackID))
		}
		if got.Boxes[2].TrackID != "" {
			t.Fatalf("blank track id = %q, want empty", got.Boxes[2].TrackID)
		}
	})

	t.Run("caps boxes at 32", func(t *testing.T) {
		s, _ := newTestStore(0)
		boxes := make([]Box, 40)
		for i := range boxes {
			boxes[i] = Box{X1: 0.1, Y1: 0.1, X2: 0.2, Y2: 0.2}
		}
		s.Update("living", boxes)
		got, _ := s.Get("living")
		if len(got.Boxes) != 32 {
			t.Fatalf("len(boxes) = %d, want 32", len(got.Boxes))
		}
	})

	t.Run("copies slices on the way in and out", func(t *testing.T) {
		s, _ := newTestStore(0)
		in := []Box{{Label: "a", X1: 0.1, Y1: 0.1, X2: 0.2, Y2: 0.2}}
		s.Update("living", in)
		in[0].Label = "mutated-in"
		got, _ := s.Get("living")
		got.Boxes[0].Label = "mutated-out"
		again, _ := s.Get("living")
		if again.Boxes[0].Label != "a" {
			t.Fatalf("store aliased caller slices: %+v", again.Boxes)
		}
	})

	t.Run("empty update stores an empty, non-nil list", func(t *testing.T) {
		s, _ := newTestStore(0)
		s.Update("living", nil)
		got, ok := s.Get("living")
		if !ok || got.Boxes == nil || len(got.Boxes) != 0 {
			t.Fatalf("Get = %+v, %v", got, ok)
		}
	})

	t.Run("entries expire strictly after the ttl", func(t *testing.T) {
		s, now := newTestStore(4 * time.Second)
		s.Update("living", []Box{{X1: 0.1, Y1: 0.1, X2: 0.2, Y2: 0.2}})
		*now = now.Add(4 * time.Second)
		if _, ok := s.Get("living"); !ok {
			t.Fatal("entry expired at exactly ttl")
		}
		if len(s.All()) != 1 {
			t.Fatal("All dropped an entry at exactly ttl")
		}
		*now = now.Add(time.Nanosecond)
		if _, ok := s.Get("living"); ok {
			t.Fatal("Get returned an expired entry")
		}
		if all := s.All(); len(all) != 0 {
			t.Fatalf("All returned expired entries: %+v", all)
		}
	})

	t.Run("update prunes expired cameras", func(t *testing.T) {
		s, now := newTestStore(time.Second)
		s.Update("old", nil)
		*now = now.Add(2 * time.Second)
		s.Update("new", nil)
		if _, stored := s.entries["old"]; stored {
			t.Fatal("expired entry was not pruned")
		}
	})
}
