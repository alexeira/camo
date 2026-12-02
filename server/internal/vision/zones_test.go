package vision

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestZoneStoreReplaceCameraSanitizes(t *testing.T) {
	s, err := NewZoneStore("")
	if err != nil {
		t.Fatal(err)
	}
	long := strings.Repeat("ñ", 200)
	in := []Zone{
		{Name: " Comida ", Action: " Fue a comer. ", ExitAction: " Se bajó del refri. ", X1: -0.5, Y1: 0.1, X2: 2, Y2: 0.9},
		{Name: "degenerada", X1: 0.5, Y1: 0.1, X2: 0.5, Y2: 0.9},
		{ID: "z2", Name: long, Action: long, ExitAction: long, X1: 0.1, Y1: 0.1, X2: 0.2, Y2: 0.2},
	}
	got, err := s.ReplaceCamera("Pieza Uno", in)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 {
		t.Fatalf("expected 2 zones, got %+v", got)
	}
	first := got[0]
	if first.CameraID != "pieza-uno" || first.Name != "Comida" || first.Action != "Fue a comer." || first.ID == "" {
		t.Fatalf("unexpected first zone: %+v", first)
	}
	if first.ExitAction != "Se bajó del refri." {
		t.Fatalf("exit action not trimmed: %+v", first)
	}
	if first.X1 != 0 || first.X2 != 1 {
		t.Fatalf("coords not clamped: %+v", first)
	}
	if n := len([]rune(got[1].Name)); n != 48 {
		t.Fatalf("name runes = %d", n)
	}
	if n := len([]rune(got[1].Action)); n != 120 {
		t.Fatalf("action runes = %d", n)
	}
	if n := len([]rune(got[1].ExitAction)); n != 120 {
		t.Fatalf("exit action runes = %d", n)
	}
	if got[1].ID != "z2" {
		t.Fatalf("kept ID lost: %+v", got[1])
	}
}

func TestZoneStoreLimitsPerCamera(t *testing.T) {
	s, _ := NewZoneStore("")
	var in []Zone
	for range 30 {
		in = append(in, Zone{Name: "z", X1: 0, Y1: 0, X2: 1, Y2: 1})
	}
	got, err := s.ReplaceCamera("pieza", in)
	if err != nil || len(got) != 16 {
		t.Fatalf("got %d zones, err %v", len(got), err)
	}
	ids := map[string]bool{}
	for _, z := range got {
		ids[z.ID] = true
	}
	if len(ids) != 16 {
		t.Fatalf("expected unique IDs, got %d", len(ids))
	}
}

func TestZoneStoreListOrderAndFilter(t *testing.T) {
	s, _ := NewZoneStore("")
	box := func(name string) Zone { return Zone{Name: name, X1: 0, Y1: 0, X2: 1, Y2: 1} }
	_, _ = s.ReplaceCamera("pieza", []Zone{box("b"), box("a")})
	_, _ = s.ReplaceCamera("comedor", []Zone{box("z")})

	all := s.List("")
	var names []string
	for _, z := range all {
		names = append(names, z.CameraID+"/"+z.Name)
	}
	if strings.Join(names, ",") != "comedor/z,pieza/a,pieza/b" {
		t.Fatalf("unexpected order: %v", names)
	}
	if got := s.List("PIEZA"); len(got) != 2 {
		t.Fatalf("filter: %+v", got)
	}
	if got := s.List("nada"); got == nil || len(got) != 0 {
		t.Fatalf("expected empty non-nil slice, got %#v", got)
	}
	if _, err := s.ReplaceCamera("pieza", nil); err != nil {
		t.Fatal(err)
	}
	if got := s.List("pieza"); len(got) != 0 {
		t.Fatalf("expected cleared camera, got %+v", got)
	}
}

func TestZoneStorePersistsAtomically(t *testing.T) {
	path := filepath.Join(t.TempDir(), "zones.json")
	s, err := NewZoneStore(path)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := s.ReplaceCamera("pieza", []Zone{{Name: "Cama", Action: "Se subió a la cama.", X1: 0.1, Y1: 0.1, X2: 0.5, Y2: 0.5}}); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(path + ".tmp"); !os.IsNotExist(err) {
		t.Fatalf("tmp file left behind: %v", err)
	}
	reloaded, err := NewZoneStore(path)
	if err != nil {
		t.Fatal(err)
	}
	got := reloaded.List("pieza")
	if len(got) != 1 || got[0].Name != "Cama" || got[0].Action != "Se subió a la cama." {
		t.Fatalf("reloaded zones: %+v", got)
	}
}

func TestZoneStorePersistsExitAction(t *testing.T) {
	path := filepath.Join(t.TempDir(), "zones.json")
	s, err := NewZoneStore(path)
	if err != nil {
		t.Fatal(err)
	}
	in := []Zone{{
		Name:       "Refri",
		Action:     "Se subió al refri.",
		ExitAction: " Se bajó del refri. ",
		X1:         0.1, Y1: 0.1, X2: 0.5, Y2: 0.5,
	}}
	if _, err := s.ReplaceCamera("pieza", in); err != nil {
		t.Fatal(err)
	}
	reloaded, err := NewZoneStore(path)
	if err != nil {
		t.Fatal(err)
	}
	got := reloaded.List("pieza")
	if len(got) != 1 || got[0].ExitAction != "Se bajó del refri." {
		t.Fatalf("reloaded zones: %+v", got)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(data), `"exitAction": "Se bajó del refri."`) {
		t.Fatalf("exitAction missing from stored JSON: %s", data)
	}
}

func TestZoneStoreMissingAndCorruptFile(t *testing.T) {
	dir := t.TempDir()
	if s, err := NewZoneStore(filepath.Join(dir, "missing.json")); err != nil || len(s.List("")) != 0 {
		t.Fatalf("missing file: %v", err)
	}
	bad := filepath.Join(dir, "bad.json")
	if err := os.WriteFile(bad, []byte("{nope"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := NewZoneStore(bad); err == nil {
		t.Fatal("expected error for corrupt file")
	}
}

func TestZoneStoreReplaceCameraPersistFailureKeepsPrevious(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "sub", "zones.json")
	s, err := NewZoneStore(path)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := s.ReplaceCamera("pieza", []Zone{{Name: "x", X1: 0, Y1: 0, X2: 1, Y2: 1}}); err == nil {
		t.Fatal("expected error when parent directory is missing")
	}
	if got := s.List("pieza"); len(got) != 0 {
		t.Fatalf("failed write must not change state: %+v", got)
	}
}
