package vision

import (
	"bytes"
	"errors"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
	"time"
)

func webpBytes(payload int) []byte {
	b := append([]byte("RIFF\x00\x00\x00\x00WEBPVP8 "), bytes.Repeat([]byte{1}, payload)...)
	return b
}

func TestMediaStoreSaveAndRead(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "media")
	m := NewMediaStore(dir, time.Hour, 1<<20)
	data := webpBytes(64)
	name, err := m.Save("Comedor Silla!", data)
	if err != nil {
		t.Fatal(err)
	}
	if !regexp.MustCompile(`^\d+_comedorsilla_[0-9a-f]{16}\.webp$`).MatchString(name) {
		t.Fatalf("unexpected name %q", name)
	}
	got, err := m.ReadFile(name)
	if err != nil || !bytes.Equal(got, data) {
		t.Fatalf("read: %v", err)
	}
	other, err := m.Save("", data)
	if err != nil || !strings.Contains(other, "_img_") {
		t.Fatalf("fallback prefix: %q %v", other, err)
	}
	long, _ := m.Save(strings.Repeat("a", 80), data)
	if parts := strings.Split(long, "_"); len(parts[1]) != maxMediaPrefixLen {
		t.Fatalf("prefix not truncated: %q", long)
	}
}

func TestMediaStoreRejectsInvalid(t *testing.T) {
	m := NewMediaStore(t.TempDir(), 0, 0)
	for name, data := range map[string][]byte{
		"empty":  nil,
		"jpeg":   []byte("\xff\xd8\xff\xe0 not a webp at all"),
		"short":  []byte("RIFF....WEBP"),
		"wrong":  []byte("RIFF\x00\x00\x00\x00WAVEfmt "),
		"toobig": webpBytes(maxMediaBytes),
	} {
		if _, err := m.Save("x", data); !errors.Is(err, ErrInvalidMedia) {
			t.Fatalf("%s: expected ErrInvalidMedia, got %v", name, err)
		}
	}
}

func TestMediaStoreReadFileValidatesName(t *testing.T) {
	dir := t.TempDir()
	m := NewMediaStore(filepath.Join(dir, "media"), 0, 0)
	if err := os.WriteFile(filepath.Join(dir, "secret.webp"), webpBytes(8), 0o644); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"../secret.webp", "a/b.webp", "..%2fsecret.webp", "x..y.webp", "foo.png", "", `a\b.webp`} {
		if _, err := m.ReadFile(name); !errors.Is(err, ErrInvalidMediaName) {
			t.Fatalf("%q: expected ErrInvalidMediaName, got %v", name, err)
		}
	}
	if _, err := m.ReadFile("missing.webp"); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("expected ErrNotExist, got %v", err)
	}
}

func TestMediaStorePrunesByAge(t *testing.T) {
	dir := t.TempDir()
	m := NewMediaStore(dir, time.Hour, 0)
	old := filepath.Join(dir, "old.webp")
	if err := os.WriteFile(old, webpBytes(8), 0o644); err != nil {
		t.Fatal(err)
	}
	past := time.Now().Add(-2 * time.Hour)
	if err := os.Chtimes(old, past, past); err != nil {
		t.Fatal(err)
	}
	name, err := m.Save("a", webpBytes(8))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(old); !os.IsNotExist(err) {
		t.Fatalf("old file survived: %v", err)
	}
	if _, err := m.ReadFile(name); err != nil {
		t.Fatalf("fresh file lost: %v", err)
	}
}

func TestMediaStorePrunesByBytesKeepingNewest(t *testing.T) {
	dir := t.TempDir()
	size := int64(len(webpBytes(100)))
	m := NewMediaStore(dir, 0, size*2)
	base := time.Now().Add(-time.Hour)
	var names []string
	for i := range 3 {
		n := "f" + string(rune('a'+i)) + ".webp"
		p := filepath.Join(dir, n)
		if err := os.WriteFile(p, webpBytes(100), 0o644); err != nil {
			t.Fatal(err)
		}
		ts := base.Add(time.Duration(i) * time.Minute)
		if err := os.Chtimes(p, ts, ts); err != nil {
			t.Fatal(err)
		}
		names = append(names, n)
	}
	fresh, err := m.Save("n", webpBytes(100))
	if err != nil {
		t.Fatal(err)
	}
	entries, _ := os.ReadDir(dir)
	if len(entries) != 2 {
		t.Fatalf("expected 2 files, got %d", len(entries))
	}
	if _, err := m.ReadFile(fresh); err != nil {
		t.Fatalf("newest lost: %v", err)
	}
	if _, err := m.ReadFile(names[2]); err != nil {
		t.Fatalf("second newest lost: %v", err)
	}
	if _, err := m.ReadFile(names[0]); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("oldest survived: %v", err)
	}
}
