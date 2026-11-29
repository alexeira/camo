package vision

import (
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"sort"
	"strings"
	"sync"

	"camo/server/internal/relay"
)

const (
	maxZonesPerCamera = 16
	maxZoneNameRunes  = 48
	maxZoneActionRune = 120
	maxZoneColorRunes = 32
)

type Zone struct {
	ID         string  `json:"id"`
	CameraID   string  `json:"cameraId"`
	Name       string  `json:"name"`
	Action     string  `json:"action"`
	ExitAction string  `json:"exitAction,omitempty"`
	X1         float64 `json:"x1"`
	Y1         float64 `json:"y1"`
	X2         float64 `json:"x2"`
	Y2         float64 `json:"y2"`
	Color      string  `json:"color,omitempty"`
}

type ZoneStore struct {
	filePath string

	mu    sync.RWMutex
	zones map[string][]Zone
}

func NewZoneStore(filePath string) (*ZoneStore, error) {
	s := &ZoneStore{filePath: filePath, zones: make(map[string][]Zone)}
	if filePath == "" {
		return s, nil
	}
	data, err := os.ReadFile(filePath)
	if errors.Is(err, os.ErrNotExist) {
		return s, nil
	}
	if err != nil {
		return nil, fmt.Errorf("read zones: %w", err)
	}
	if len(strings.TrimSpace(string(data))) == 0 {
		return s, nil
	}
	var stored []Zone
	if err := json.Unmarshal(data, &stored); err != nil {
		return nil, fmt.Errorf("parse zones: %w", err)
	}
	byCamera := make(map[string][]Zone)
	for _, z := range stored {
		byCamera[relay.NormalizeCameraID(z.CameraID)] = append(byCamera[relay.NormalizeCameraID(z.CameraID)], z)
	}
	for cam, zones := range byCamera {
		s.zones[cam] = sanitizeZones(cam, zones)
	}
	return s, nil
}

func (s *ZoneStore) List(cameraID string) []Zone {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.listLocked(cameraID)
}

func (s *ZoneStore) listLocked(cameraID string) []Zone {
	if cameraID != "" {
		return append([]Zone{}, s.zones[relay.NormalizeCameraID(cameraID)]...)
	}
	out := []Zone{}
	for _, zones := range s.zones {
		out = append(out, zones...)
	}
	sort.Slice(out, func(i, j int) bool {
		a, b := out[i], out[j]
		if a.CameraID != b.CameraID {
			return a.CameraID < b.CameraID
		}
		if a.Name != b.Name {
			return a.Name < b.Name
		}
		return a.ID < b.ID
	})
	return out
}

func (s *ZoneStore) ReplaceCamera(cameraID string, zones []Zone) ([]Zone, error) {
	cam := relay.NormalizeCameraID(cameraID)
	clean := sanitizeZones(cam, zones)

	s.mu.Lock()
	defer s.mu.Unlock()
	previous, hadPrevious := s.zones[cam]
	if len(clean) == 0 {
		delete(s.zones, cam)
	} else {
		s.zones[cam] = clean
	}
	if err := s.persistLocked(); err != nil {
		if hadPrevious {
			s.zones[cam] = previous
		} else {
			delete(s.zones, cam)
		}
		return nil, err
	}
	return append([]Zone{}, clean...), nil
}

func (s *ZoneStore) persistLocked() error {
	if s.filePath == "" {
		return nil
	}
	data, err := json.MarshalIndent(s.listLocked(""), "", "  ")
	if err != nil {
		return fmt.Errorf("encode zones: %w", err)
	}
	return writeFileAtomic(s.filePath, data)
}

func writeFileAtomic(path string, data []byte) error {
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, data, 0o644); err != nil {
		return fmt.Errorf("write %s: %w", tmp, err)
	}
	if err := os.Rename(tmp, path); err != nil {
		_ = os.Remove(tmp)
		return fmt.Errorf("replace %s: %w", path, err)
	}
	return nil
}

func sanitizeZones(cameraID string, zones []Zone) []Zone {
	out := make([]Zone, 0, min(len(zones), maxZonesPerCamera))
	seen := make(map[string]bool)
	for _, z := range zones {
		if len(out) == maxZonesPerCamera {
			break
		}
		z.X1, z.Y1, z.X2, z.Y2 = clamp01(z.X1), clamp01(z.Y1), clamp01(z.X2), clamp01(z.Y2)
		if z.X2 <= z.X1 || z.Y2 <= z.Y1 {
			continue
		}
		z.CameraID = cameraID
		z.Name = truncateRunes(strings.TrimSpace(z.Name), maxZoneNameRunes)
		z.Action = truncateRunes(strings.TrimSpace(z.Action), maxZoneActionRune)
		z.ExitAction = truncateRunes(strings.TrimSpace(z.ExitAction), maxZoneActionRune)
		z.Color = truncateRunes(strings.TrimSpace(z.Color), maxZoneColorRunes)
		z.ID = strings.TrimSpace(z.ID)
		if z.ID == "" || seen[z.ID] {
			z.ID = newID()
		}
		seen[z.ID] = true
		out = append(out, z)
	}
	return out
}

func newID() string {
	var b [8]byte
	_, _ = rand.Read(b[:])
	return hex.EncodeToString(b[:])
}
