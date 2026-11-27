package vision

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func testCats(t *testing.T) *CatRegistry {
	t.Helper()
	r, err := NewCatRegistry([]Cat{
		{ID: "luna", Name: "Luna", Profile: ProfileOrange},
		{ID: "milo", Name: "Milo", Profile: ProfileGrey},
	})
	if err != nil {
		t.Fatal(err)
	}
	return r
}

func newTestEventStore(t *testing.T, path string, max int) (*EventStore, *time.Time) {
	t.Helper()
	s, err := NewEventStore(path, max)
	if err != nil {
		t.Fatal(err)
	}
	s.SetCats(testCats(t))
	clock := time.Date(2026, 11, 25, 12, 0, 0, 0, time.UTC)
	s.now = func() time.Time {
		clock = clock.Add(time.Second)
		return clock
	}
	return s, &clock
}

func TestEventStoreAddNormalizes(t *testing.T) {
	s, _ := newTestEventStore(t, "", 0)
	ev, err := s.Add(Event{Cat: " LUNA ", CameraID: "Pieza Uno", Text: "  Fue a comer. ", Zone: "Comida", Confidence: 4})
	if err != nil {
		t.Fatal(err)
	}
	if ev.Cat != "luna" || ev.CameraID != "pieza-uno" || ev.Text != "Fue a comer." || ev.ID == "" || ev.Kind != "info" || ev.Confidence != 1 {
		t.Fatalf("unexpected event: %+v", ev)
	}
	if ev.CreatedAt.IsZero() || ev.CreatedAt.Location() != time.UTC {
		t.Fatalf("CreatedAt not set to UTC: %v", ev.CreatedAt)
	}
	other, err := s.Add(Event{Cat: "perro", Text: "algo"})
	if err != nil || other.Cat != "gato" || other.CameraID != "default" {
		t.Fatalf("generic cat: %+v %v", other, err)
	}
	if _, err := s.Add(Event{Text: "   "}); !errors.Is(err, ErrEmptyEventText) {
		t.Fatalf("expected ErrEmptyEventText, got %v", err)
	}
}

func TestEventStoreListNewestFirstFilterLimit(t *testing.T) {
	s, _ := newTestEventStore(t, "", 3)
	for i, cat := range []string{"luna", "milo", "luna", "milo", "luna"} {
		if _, err := s.Add(Event{Cat: cat, CameraID: "pieza", Text: fmt.Sprintf("e%d", i)}); err != nil {
			t.Fatal(err)
		}
	}
	all, seen := s.List("", 0)
	var texts []string
	for _, e := range all {
		texts = append(texts, e.Text)
	}
	if strings.Join(texts, ",") != "e4,e3,e2" {
		t.Fatalf("expected newest first capped at memory limit, got %v", texts)
	}
	if seen["luna"].Text != "e4" || seen["milo"].Text != "e3" {
		t.Fatalf("lastSeen: %+v", seen)
	}
	luna, _ := s.List("LUNA", 1)
	if len(luna) != 1 || luna[0].Text != "e4" {
		t.Fatalf("filtered: %+v", luna)
	}
	empty, _ := s.List("gato", 10)
	if empty == nil || len(empty) != 0 {
		t.Fatalf("expected empty non-nil slice, got %#v", empty)
	}
}

func TestEventStoreListCapsLimit(t *testing.T) {
	s, _ := newTestEventStore(t, "", 500)
	for i := range 250 {
		_, _ = s.Add(Event{Cat: "luna", Text: fmt.Sprint("e", i)})
	}
	got, _ := s.List("", 9999)
	if len(got) != 200 {
		t.Fatalf("limit cap: got %d", len(got))
	}
}

func TestEventStorePersistsAndReloadsIgnoringCorruptLines(t *testing.T) {
	path := filepath.Join(t.TempDir(), "events.jsonl")
	s, _ := newTestEventStore(t, path, 2)
	for _, text := range []string{"uno", "dos", "tres"} {
		if _, err := s.Add(Event{Cat: "milo", CameraID: "pieza", Text: text}); err != nil {
			t.Fatal(err)
		}
	}
	f, err := os.OpenFile(path, os.O_APPEND|os.O_WRONLY, 0o644)
	if err != nil {
		t.Fatal(err)
	}
	_, _ = f.WriteString("{corrupta\n\n")
	_ = f.Close()

	reloaded, err := NewEventStore(path, 2)
	if err != nil {
		t.Fatal(err)
	}
	reloaded.SetCats(testCats(t))
	got, seen := reloaded.List("", 10)
	if len(got) != 2 || got[0].Text != "tres" || got[1].Text != "dos" {
		t.Fatalf("reloaded: %+v", got)
	}
	if seen["milo"].Text != "tres" {
		t.Fatalf("lastSeen after reload: %+v", seen)
	}
}

func TestEventStoreCompactsLargeFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "events.jsonl")
	s, _ := newTestEventStore(t, path, 5)
	for i := range compactAfterLines + 1 {
		if _, err := s.Add(Event{Cat: "luna", Text: fmt.Sprint("e", i)}); err != nil {
			t.Fatal(err)
		}
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if lines := strings.Count(string(data), "\n"); lines != 5 {
		t.Fatalf("expected compacted file with 5 lines, got %d", lines)
	}
	if _, err := os.Stat(path + ".tmp"); !os.IsNotExist(err) {
		t.Fatalf("tmp left behind: %v", err)
	}
	reloaded, _ := NewEventStore(path, 5)
	got, _ := reloaded.List("", 10)
	if len(got) != 5 || got[0].Text != fmt.Sprint("e", compactAfterLines) {
		t.Fatalf("after compaction: %+v", got)
	}
}

func TestEventStoreSanitizesMediaURLsAndPersists(t *testing.T) {
	path := filepath.Join(t.TempDir(), "events.jsonl")
	s, _ := newTestEventStore(t, path, 0)
	ok, err := s.Add(Event{Text: "foto", ImageURL: " /api/media/1_a_ab.webp ", CompareURL: "/api/media/2_b_cd.webp"})
	if err != nil || ok.ImageURL != "/api/media/1_a_ab.webp" || ok.CompareURL != "/api/media/2_b_cd.webp" {
		t.Fatalf("valid urls: %+v %v", ok, err)
	}
	for _, bad := range []string{
		"https://evil.example/x.webp", "//evil.example/x.webp", "javascript:alert(1)",
		"/api/media/../secret.webp", "/api/media/a/b.webp", "/api/media/", "/api/media/x.png",
		"/api/media/" + strings.Repeat("a", 200) + ".webp", "/other/x.webp",
	} {
		ev, err := s.Add(Event{Text: "x", ImageURL: bad, CompareURL: bad})
		if err != nil || ev.ImageURL != "" || ev.CompareURL != "" {
			t.Fatalf("%q not discarded: %+v %v", bad, ev, err)
		}
	}
	reloaded, err := NewEventStore(path, 0)
	if err != nil {
		t.Fatal(err)
	}
	got, _ := reloaded.List("", 100)
	last := got[len(got)-1]
	if last.ImageURL != "/api/media/1_a_ab.webp" || last.CompareURL != "/api/media/2_b_cd.webp" {
		t.Fatalf("not persisted: %+v", last)
	}
}

func TestEventStoreWithoutCatsStoresGenericCat(t *testing.T) {
	s, err := NewEventStore("", 0)
	if err != nil {
		t.Fatal(err)
	}
	ev, err := s.Add(Event{Cat: "luna", Text: "x"})
	if err != nil || ev.Cat != catGeneric {
		t.Fatalf("event: %+v %v", ev, err)
	}
	if _, seen := s.List("", 10); len(seen) != 0 {
		t.Fatalf("lastSeen without cats: %+v", seen)
	}
}
