package vision

import (
	"bufio"
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	"camo/server/internal/relay"
)

const (
	defaultMaxEvents  = 200
	defaultListLimit  = 50
	maxListLimit      = 200
	compactAfterLines = 2000
	maxEventTextRunes = 200
	maxEventKindRunes = 32
	maxEventZoneRunes = 48
	maxEventLineBytes = 1 << 20
	maxEventURLLen    = 200
	eventMediaPrefix  = "/api/media/"
	defaultEventKind  = "info"
	catGeneric        = "gato"
)

var ErrEmptyEventText = errors.New("event text is required")

type Event struct {
	ID         string    `json:"id"`
	Cat        string    `json:"cat"`
	CameraID   string    `json:"cameraId"`
	Zone       string    `json:"zone,omitempty"`
	Kind       string    `json:"kind"`
	Text       string    `json:"text"`
	Confidence float64   `json:"confidence,omitempty"`
	CreatedAt  time.Time `json:"createdAt"`
	ImageURL   string    `json:"imageUrl,omitempty"`
	CompareURL string    `json:"compareUrl,omitempty"`
}

type LastSeen struct {
	Cat       string    `json:"cat"`
	CameraID  string    `json:"cameraId"`
	Zone      string    `json:"zone,omitempty"`
	Text      string    `json:"text"`
	UpdatedAt time.Time `json:"updatedAt"`
}

type EventStore struct {
	filePath    string
	maxInMemory int
	now         func() time.Time

	mu        sync.RWMutex
	cats      []string
	events    []Event
	lastSeen  map[string]LastSeen
	fileLines int
}

func NewEventStore(filePath string, maxInMemory int) (*EventStore, error) {
	if maxInMemory <= 0 {
		maxInMemory = defaultMaxEvents
	}
	s := &EventStore{
		filePath:    filePath,
		maxInMemory: maxInMemory,
		now:         time.Now,
		lastSeen:    make(map[string]LastSeen),
	}
	if filePath == "" {
		return s, nil
	}
	if err := s.load(); err != nil {
		return nil, err
	}
	return s, nil
}

// SetCats sets the identified cats. Events for any other cat are stored as the
// generic cat.
func (s *EventStore) SetCats(cats *CatRegistry) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.cats = cats.IDs()
}

func (s *EventStore) load() error {
	f, err := os.Open(s.filePath)
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return fmt.Errorf("open events: %w", err)
	}
	defer func() { _ = f.Close() }()

	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 0, 64<<10), maxEventLineBytes)
	for scanner.Scan() {
		line := bytes.TrimSpace(scanner.Bytes())
		if len(line) == 0 {
			continue
		}
		s.fileLines++
		var ev Event
		if json.Unmarshal(line, &ev) != nil || strings.TrimSpace(ev.Text) == "" {
			continue
		}
		s.appendMemory(ev)
	}
	if err := scanner.Err(); err != nil {
		return fmt.Errorf("read events: %w", err)
	}
	return nil
}

func (s *EventStore) appendMemory(ev Event) {
	s.events = append(s.events, ev)
	if over := len(s.events) - s.maxInMemory; over > 0 {
		s.events = append([]Event{}, s.events[over:]...)
	}
	s.lastSeen[ev.Cat] = LastSeen{
		Cat:       ev.Cat,
		CameraID:  ev.CameraID,
		Zone:      ev.Zone,
		Text:      ev.Text,
		UpdatedAt: ev.CreatedAt,
	}
}

func (s *EventStore) Add(ev Event) (Event, error) {
	ev.Text = truncateRunes(strings.TrimSpace(ev.Text), maxEventTextRunes)
	if ev.Text == "" {
		return Event{}, ErrEmptyEventText
	}
	ev.Cat = s.normalizeCat(ev.Cat)
	ev.CameraID = relay.NormalizeCameraID(ev.CameraID)
	ev.Zone = truncateRunes(strings.TrimSpace(ev.Zone), maxEventZoneRunes)
	ev.Kind = truncateRunes(strings.TrimSpace(ev.Kind), maxEventKindRunes)
	if ev.Kind == "" {
		ev.Kind = defaultEventKind
	}
	ev.Confidence = clamp01(ev.Confidence)
	ev.ImageURL = sanitizeMediaURL(ev.ImageURL)
	ev.CompareURL = sanitizeMediaURL(ev.CompareURL)

	s.mu.Lock()
	defer s.mu.Unlock()
	if strings.TrimSpace(ev.ID) == "" {
		ev.ID = newID()
	}
	if ev.CreatedAt.IsZero() {
		ev.CreatedAt = s.now().UTC()
	}
	s.appendMemory(ev)
	if s.filePath == "" {
		return ev, nil
	}
	if err := s.persistLocked(ev); err != nil {
		return ev, err
	}
	return ev, nil
}

func (s *EventStore) persistLocked(ev Event) error {
	if err := os.MkdirAll(filepath.Dir(s.filePath), 0o755); err != nil {
		return fmt.Errorf("create events dir: %w", err)
	}
	line, err := json.Marshal(ev)
	if err != nil {
		return fmt.Errorf("encode event: %w", err)
	}
	f, err := os.OpenFile(s.filePath, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644)
	if err != nil {
		return fmt.Errorf("open events: %w", err)
	}
	_, werr := f.Write(append(line, '\n'))
	if cerr := f.Close(); werr == nil {
		werr = cerr
	}
	if werr != nil {
		return fmt.Errorf("append event: %w", werr)
	}
	s.fileLines++
	if s.fileLines > compactAfterLines {
		return s.compactLocked()
	}
	return nil
}

func (s *EventStore) compactLocked() error {
	var buf bytes.Buffer
	for _, ev := range s.events {
		line, err := json.Marshal(ev)
		if err != nil {
			return fmt.Errorf("encode event: %w", err)
		}
		buf.Write(line)
		buf.WriteByte('\n')
	}
	if err := writeFileAtomic(s.filePath, buf.Bytes()); err != nil {
		return err
	}
	s.fileLines = len(s.events)
	return nil
}

func (s *EventStore) List(cat string, limit int) ([]Event, map[string]LastSeen) {
	if limit <= 0 {
		limit = defaultListLimit
	}
	limit = min(limit, maxListLimit)
	cat = strings.ToLower(strings.TrimSpace(cat))

	s.mu.RLock()
	defer s.mu.RUnlock()
	out := make([]Event, 0, min(limit, len(s.events)))
	for i := len(s.events) - 1; i >= 0 && len(out) < limit; i-- {
		if cat == "" || s.events[i].Cat == cat {
			out = append(out, s.events[i])
		}
	}
	seen := make(map[string]LastSeen, len(s.cats))
	for _, name := range s.cats {
		if ls, ok := s.lastSeen[name]; ok {
			seen[name] = ls
		}
	}
	return out, seen
}

func (s *EventStore) normalizeCat(raw string) string {
	c := strings.ToLower(strings.TrimSpace(raw))
	s.mu.RLock()
	defer s.mu.RUnlock()
	if slices.Contains(s.cats, c) {
		return c
	}
	return catGeneric
}

func sanitizeMediaURL(raw string) string {
	u := strings.TrimSpace(raw)
	if len(u) > maxEventURLLen || !strings.HasPrefix(u, eventMediaPrefix) || len(u) == len(eventMediaPrefix) {
		return ""
	}
	if strings.Contains(u, "..") || !validMediaName(u[len(eventMediaPrefix):]) {
		return ""
	}
	return u
}
