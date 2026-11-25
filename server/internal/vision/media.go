package vision

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"sync"
	"time"
)

const (
	maxMediaBytes     = 5 << 20
	maxMediaPrefixLen = 32
	defaultMediaKind  = "img"
	mediaExt          = ".webp"
)

var (
	ErrInvalidMedia     = errors.New("invalid webp image")
	ErrInvalidMediaName = errors.New("invalid media name")

	mediaNamePattern = regexp.MustCompile(`^[a-zA-Z0-9._-]+\.webp$`)
)

type MediaStore struct {
	dir      string
	maxAge   time.Duration
	maxBytes int64
	now      func() time.Time

	mu sync.Mutex
}

func NewMediaStore(dir string, maxAge time.Duration, maxBytes int64) *MediaStore {
	return &MediaStore{dir: dir, maxAge: maxAge, maxBytes: maxBytes, now: time.Now}
}

func (m *MediaStore) Save(prefix string, data []byte) (string, error) {
	if !isWebP(data) {
		return "", ErrInvalidMedia
	}
	name := fmt.Sprintf("%d_%s_%s%s", m.now().UnixMilli(), sanitizeMediaPrefix(prefix), newID(), mediaExt)

	m.mu.Lock()
	defer m.mu.Unlock()
	if err := os.MkdirAll(m.dir, 0o755); err != nil {
		return "", fmt.Errorf("create media dir: %w", err)
	}
	if err := writeFileAtomic(filepath.Join(m.dir, name), data); err != nil {
		return "", err
	}
	m.pruneLocked(name)
	return name, nil
}

func (m *MediaStore) ReadFile(name string) ([]byte, error) {
	if !validMediaName(name) {
		return nil, ErrInvalidMediaName
	}
	return os.ReadFile(filepath.Join(m.dir, name))
}

func validMediaName(name string) bool {
	return len(name) <= 128 && !strings.Contains(name, "..") && mediaNamePattern.MatchString(name)
}

func isWebP(data []byte) bool {
	return len(data) > 12 && len(data) <= maxMediaBytes &&
		string(data[:4]) == "RIFF" && string(data[8:12]) == "WEBP"
}

func sanitizeMediaPrefix(raw string) string {
	var b strings.Builder
	for _, r := range strings.ToLower(raw) {
		if b.Len() == maxMediaPrefixLen {
			break
		}
		if (r >= 'a' && r <= 'z') || (r >= '0' && r <= '9') || r == '_' || r == '-' {
			b.WriteRune(r)
		}
	}
	if b.Len() == 0 {
		return defaultMediaKind
	}
	return b.String()
}

type mediaFile struct {
	name    string
	size    int64
	modTime time.Time
}

func (m *MediaStore) pruneLocked(keep string) {
	entries, err := os.ReadDir(m.dir)
	if err != nil {
		return
	}
	files := make([]mediaFile, 0, len(entries))
	var total int64
	cutoff := m.now().Add(-m.maxAge)
	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(e.Name(), mediaExt) {
			continue
		}
		info, err := e.Info()
		if err != nil {
			continue
		}
		if m.maxAge > 0 && e.Name() != keep && info.ModTime().Before(cutoff) {
			_ = os.Remove(filepath.Join(m.dir, e.Name()))
			continue
		}
		files = append(files, mediaFile{e.Name(), info.Size(), info.ModTime()})
		total += info.Size()
	}
	if m.maxBytes <= 0 || total <= m.maxBytes {
		return
	}
	sort.Slice(files, func(i, j int) bool {
		if !files[i].modTime.Equal(files[j].modTime) {
			return files[i].modTime.Before(files[j].modTime)
		}
		return files[i].name < files[j].name
	})
	for _, f := range files {
		if total <= m.maxBytes {
			break
		}
		if f.name == keep && f.size <= m.maxBytes {
			continue
		}
		if os.Remove(filepath.Join(m.dir, f.name)) == nil {
			total -= f.size
		}
	}
}
